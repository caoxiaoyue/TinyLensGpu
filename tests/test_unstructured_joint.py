"""Independent dense joint reference with moving SIS nodes and two foregrounds."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import convolve2d

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import GaussianEllipse, PhysicalModel, SIS
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig

ANCHORS = np.array([[0.75, 0], [0, 1.1], [-0.25, 0], [-0.8, -0.6], [0.4, -0.9]])
DATA = np.arange(16).reshape(4, 4) / 10
NOISE = 0.2 + DATA / 10
PSF = np.array([[0, 1, 0], [2, 5, 0], [0, 1, 1]]) / 10
MASK = DATA == 0.5
SUPPORT_MASK = MASK | (DATA < 0.4)
PRECISION = 0.37
PROFILES = [(0.2, 0.1), (0.35, -0.2)]


def fit(
    *,
    backend=PixelizedImageProbModel,
    data=DATA,
    dynamic=False,
    joint=True,
    order=0,
    precision=PRECISION,
    flux=1.0,
    arc_mask=SUPPORT_MASK,
    fixed_source_grid=None,
    **options
):
    mass = SIS(0.42, 0.0, 0.0)
    if dynamic:
        mass.theta_E.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(ANCHORS),
        unstructured_config=UnstructuredConfig(mls_order=order, reg_bandwidth_scale=3),
        regularization_type="zero-order",
        log_lambda_reg=np.log(2.5),
    )
    if dynamic:
        source.log_lambda_reg.to_dynamic()
    light = (
        [GaussianEllipse(flux, sigma, 0.0, 0.0, x, 0.0) for sigma, x in PROFILES]
        if joint
        else []
    )
    return backend(
        data,
        NOISE,
        PSF,
        0.4,
        PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=light),
        mask=MASK,
        nsub=2,
        image_plane_anchors=ANCHORS if fixed_source_grid is None else None,
        fixed_source_grid=fixed_source_grid,
        arc_mask=arc_mask,
        lens_light_regularization=precision,
        **options,
    )


def explicit_design(radius, log_strength, *, joint=True, order=0):
    def trace(xy):
        return xy - radius * xy / np.linalg.norm(xy, axis=-1, keepdims=True)

    def kernel(delta, h):
        r = np.linalg.norm(delta, axis=-1) / h
        return np.maximum(1 - r, 0) ** 4 * (1 + 4 * r)

    nodes = trace(ANCHORS)
    h = 3 * np.linalg.norm(nodes - nodes.mean(axis=0)) / len(nodes)
    density = kernel(nodes[:, None] - nodes, h).sum(axis=1)
    areas = np.pi * h**2 / (7 * density)
    y, x = (np.indices((8, 8)) - 3.5) / 5
    rays = trace(np.stack([x, y], axis=-1))
    weights = kernel(rays[..., None, :] - nodes, 3 * np.sqrt(areas.mean()))
    source = weights / weights.sum(axis=-1, keepdims=True)
    if order:
        offsets = (nodes - rays[..., None, :]) / (3 * np.sqrt(areas.mean()))
        plane = np.concatenate([np.ones_like(source[..., None]), offsets], axis=-1)
        rhs = plane.swapaxes(-1, -2) * source[..., None, :]
        normal = rhs @ plane + np.diag([0, 1e-7, 1e-7])
        source = np.linalg.solve(normal, rhs)[..., 0, :]
    columns = list(np.moveaxis(source, -1, 0))
    prior = list(np.exp(log_strength) * areas / areas.sum())
    if joint:
        for sigma, center in PROFILES:
            r2 = (x - center) ** 2 + y**2
            columns.append(np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2))
            prior.append(PRECISION)

    native = np.array(columns).reshape(len(columns), 4, 2, 4, 2).mean(axis=(2, 4))
    native[: len(nodes), SUPPORT_MASK] = 0
    design = np.stack([convolve2d(c, PSF, "same")[~MASK] for c in native], axis=1)
    return design, np.array(prior), nodes, areas


def explicit_system(radius, log_strength=np.log(2.5), *, joint=True, mode="source_only"):
    design, prior, nodes, _ = explicit_design(radius, log_strength, joint=joint)
    F = design / NOISE[~MASK, None]
    d = DATA[~MASK] / NOISE[~MASK]
    curvature = F.T @ F + np.diag(prior)
    solution = np.linalg.solve(curvature, F.T @ d)
    image = np.zeros_like(DATA)
    image[~MASK] = design @ solution
    k = len(nodes) if mode == "source_only" else len(prior)
    objective = np.sum((F @ solution - d) ** 2) + prior[:k] @ (solution[:k]**2)
    logdet = np.linalg.slogdet(curvature[:k, :k])[1] - np.log(prior[:k]).sum()
    evidence = -0.5 * (objective + logdet + np.log(2 * np.pi * NOISE[~MASK] ** 2).sum())
    return solution, image, evidence, curvature[: len(nodes), len(nodes) :]


def test_joint_cholesky_matches_explicit_masked_system():
    with jax.experimental.enable_x64():
        model = fit()
        result = model.evaluate()
        solution, image, evidence, cross = explicit_system(0.42)
        design, _ = model.sim_obj.design_matrix()
        F = np.asarray(design) / NOISE[~MASK, None]
        n = len(ANCHORS)
        assert np.all(cross > 0)
        for actual, expected in [
            (F[:, :n].T @ F[:, n:], cross),
            (result.source_pixels, solution[:n]),
            (result.lens_amplitudes, solution[n:]),
            (result.model_image, image),
            (result.log_evidence, evidence),
        ]:
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mode", ["source_only", "joint"])
def test_joint_evidence_gradient_includes_moving_prior_and_curvature(mode):
    with jax.experimental.enable_x64():
        model = fit(dynamic=True, evidence_mode=mode)
        theta = np.array([0.42, np.log(2.5)])
        value, gradient = jax.jit(jax.value_and_grad(model))(jnp.asarray(theta))
        np.testing.assert_allclose(value, explicit_system(*theta, mode=mode)[2], rtol=1e-10)
        for h in (1e-5, 5e-6):
            for component, step in zip(gradient, h * np.eye(2)):
                plus = explicit_system(*(theta + step), mode=mode)[2]
                minus = explicit_system(*(theta - step), mode=mode)[2]
                np.testing.assert_allclose(
                    component, (plus - minus) / (2 * h), rtol=1e-5, atol=1e-8
                )


def test_foreground_columns_ignore_source_support_and_source_only_fit_is_unchanged():
    with jax.experimental.enable_x64():
        joint, _ = fit().sim_obj.design_matrix()
        unmasked, _ = fit(arc_mask=None).sim_obj.design_matrix()
        n = len(ANCHORS)
        np.testing.assert_array_equal(joint[:, n:], unmasked[:, n:])
        assert not np.allclose(joint[:, :n], unmasked[:, :n])

        model = fit(joint=False)
        source_design, _ = model.sim_obj.design_matrix()
        np.testing.assert_allclose(joint[:, :n], source_design, atol=1e-12)
        result = model.evaluate()
        solution, image, evidence, _ = explicit_system(0.42, joint=False)
        assert result.lens_amplitudes is None
        np.testing.assert_allclose(result.source_pixels, solution, rtol=1e-10)
        np.testing.assert_allclose(result.model_image, image, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(result.log_evidence, evidence, rtol=1e-10)


@pytest.mark.parametrize("precision", [0, -1, np.inf, np.nan])
def test_joint_rejects_invalid_precision(precision):
    with pytest.raises(ValueError, match="lens_light_regularization"):
        fit(precision=precision)


@pytest.mark.parametrize("flux", [None, 2.0])
def test_joint_rejects_dynamic_or_scaled_basis(flux):
    with pytest.raises(ValueError, match="unit-amplitude"):
        fit(flux=flux)


@pytest.mark.parametrize("solver_type", ["cholesky", "nnls"])
def test_frozen_joint_replay(solver_type):
    with jax.experimental.enable_x64():
        result = fit(solver_type=solver_type).evaluate()
        frozen = fit(fixed_source_grid=result.source_grid, solver_type=solver_type).evaluate()
        np.testing.assert_allclose(frozen.lens_amplitudes, result.lens_amplitudes)
        np.testing.assert_allclose(frozen.log_evidence, result.log_evidence)
