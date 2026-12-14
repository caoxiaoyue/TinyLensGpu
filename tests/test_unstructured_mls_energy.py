"""Physical gradient energy on scattered source nodes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def explicit_prior(nodes, areas, scale, damping, strengths=None, *, equal=False):
    """Exhaustive local plane fits with an unpenalized intercept."""
    h = scale * np.linalg.norm(nodes - nodes.mean(axis=0)) / len(nodes)
    if strengths is None:
        strengths = np.ones(len(nodes))
    precision = np.diag(damping * strengths * areas / areas.sum())
    for point, area in zip(nodes, areas):
        delta = (nodes - point) / h
        r = np.linalg.norm(delta, axis=1)
        w = np.maximum(1 - r, 0) ** 4 * (4 * r + 1)
        design = np.column_stack((np.ones_like(w), delta))
        rhs = design.T * (w / w.sum())
        fit = np.linalg.solve(rhs @ design + np.diag([0, 1e-7, 1e-7]), rhs)
        gradients = fit[1:] / h
        participation = (w > 0) if equal else np.linalg.norm(gradients, axis=0)**2
        if participation.sum():
            strength = np.exp(np.average(np.log(strengths), weights=participation))
            precision += strength * area * gradients.T @ gradients
    return precision


def test_sparse_action_and_normalization_under_dilation():
    from TinyLensGpu.utils.inversion.mls_energy import mls_precision

    cloud = np.array([[0, 0], [0, 0], [0.3, 0.1], [0.1, 0.4], [0.4, 0.5]])
    nodes = np.vstack((cloud, cloud + [4, 0]))
    values = np.random.default_rng(31).normal(size=len(nodes))
    with jax.experimental.enable_x64():
        config = UnstructuredConfig(
            first_order_method="mls",
            reg_bandwidth_scale=1.5,
            max_reg_neighbors=5,
            max_neighbors=1,
            chunk_size=3,
        )
        areas = np.asarray(
            UnstructuredGrid(jnp.asarray(nodes)).with_areas(config).areas
        )
        expected = explicit_prior(nodes, areas, 1.5, 1e-3)
        for k in (1.0, 0.003, 71.0):
            grid = UnstructuredGrid(jnp.asarray(k * nodes)).with_areas(config)
            prior = mls_precision(grid, config)
            action = prior.apply(values)
            np.testing.assert_allclose(action, expected @ values, rtol=1e-9, atol=1e-9)
            assert values @ action == pytest.approx(
                values @ expected @ values, rel=1e-8
            )
            matrix = prior.matrix()
            np.testing.assert_allclose(matrix, expected, rtol=1e-9, atol=1e-9)
            assert np.linalg.eigvalsh(matrix)[0] > 0
            assert np.linalg.slogdet(matrix)[1] == pytest.approx(
                np.linalg.slogdet(expected)[1], abs=1e-8
            )


def test_sis_dense_evidence_and_mass_and_strength_derivatives():
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, SIS
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    anchors = np.array([[0.75, 0], [0, 1.1], [-0.25, 0], [-0.8, -0.6], [0.4, -0.9]])
    rays = (np.indices((4, 4))[::-1].reshape(2, -1).T - 1.5) * 0.4
    data = np.arange(16) / 10

    def reference(b, log_strength):
        def trace(points):
            return points - b * points / np.linalg.norm(points, axis=1, keepdims=True)

        nodes = trace(anchors)
        h = 8 * np.linalg.norm(nodes - nodes.mean(axis=0)) / len(nodes)

        def kernel(points, radius):
            r = np.linalg.norm(points[:, None] - nodes, axis=-1) / radius
            return np.maximum(1 - r, 0) ** 4 * (4 * r + 1)

        areas = np.pi * h**2 / (7 * kernel(nodes, h).sum(axis=1))
        prior = np.exp(log_strength) * explicit_prior(nodes, areas, 8, 0.007)
        weights = kernel(trace(rays), 3 * np.sqrt(areas.mean()))
        design = weights / weights.sum(axis=1, keepdims=True) / 0.2
        curvature = design.T @ design + prior
        pixels = np.linalg.solve(curvature, design.T @ (data / 0.2))
        penalty = pixels @ prior @ pixels
        objective = np.linalg.norm(design @ pixels - data / 0.2) ** 2 + penalty
        logdet = np.linalg.slogdet(prior)[1]
        evidence = -0.5 * (
            objective
            + np.linalg.slogdet(curvature)[1]
            - logdet
            + len(data) * np.log(2 * np.pi * 0.2**2)
        )
        return pixels, evidence, penalty, logdet

    with jax.experimental.enable_x64():
        mass = SIS(0.5, 0.0, 0.0)
        mass.theta_E.to_dynamic()
        source = PixelizedSourceModel(
            source_grid_type="unstructured",
            n_nodes=len(anchors),
            unstructured_config=UnstructuredConfig(
                first_order_method="mls", first_order_damping=0.007, mls_order=0
            ),
            regularization_type="first-order",
            log_lambda_reg=np.log(2.5),
        )
        source.log_lambda_reg.to_dynamic()
        model = PixelizedImageProbModel(
            data.reshape(4, 4),
            np.full((4, 4), 0.2),
            np.ones((1, 1)),
            0.4,
            PhysicalModel(lens_mass=[mass], source_light=[source]),
            image_plane_anchors=anchors,
            nsub=1,
        )
        compiled = jax.jit(jax.value_and_grad(model))
        for b in (0.42, 0.5):
            theta = np.array([b, np.log(2.5)])
            result, terms = model.evaluate_with_evidence_terms(jnp.asarray(theta))
            value, grad = compiled(theta)
            pixels, evidence, penalty, logdet = reference(*theta)
            assert terms.evidence_valid
            np.testing.assert_allclose(
                result.source_pixels, pixels, rtol=1e-9, atol=1e-9
            )
            np.testing.assert_allclose(
                [value, terms.source_regularization_energy, terms.scaled_prior_logdet],
                [evidence, penalty, logdet],
                rtol=1e-9,
                atol=1e-9,
            )
            for step in (1e-5, 5e-6):
                fd = [
                    (reference(*(theta + d))[1] - reference(*(theta - d))[1])
                    / (2 * step)
                    for d in step * np.eye(2)
                ]
                np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("damping", [0, -1, np.inf, np.nan, True])
def test_first_order_requires_positive_finite_damping(damping):
    with pytest.raises(ValueError, match="first_order_damping"):
        UnstructuredConfig(first_order_method="mls", first_order_damping=damping)


def test_invalid_first_order_method():
    with pytest.raises(ValueError, match="first_order_method"):
        UnstructuredConfig(first_order_method="unknown")


def test_collinear_cloud_has_only_damping_for_constant_brightness_in_fp32():
    from TinyLensGpu.utils.inversion.mls_energy import mls_precision

    nodes = jnp.asarray([[0, 0], [1, 1.3], [3, 3.9], [5, 6.5]], dtype=jnp.float32)
    config = UnstructuredConfig(first_order_method="mls")
    grid = UnstructuredGrid(nodes).with_areas(config)
    prior = mls_precision(grid, config)
    constant = jnp.ones(len(nodes), dtype=nodes.dtype)
    np.testing.assert_allclose(prior.apply(constant), prior.damping, atol=1e-6)


def test_completely_coincident_nodes_with_supplied_areas_keep_only_damping():
    from TinyLensGpu.utils.inversion.mls_energy import mls_precision

    with jax.experimental.enable_x64():
        grid = UnstructuredGrid(jnp.zeros((3, 2)), jnp.array([1.0, 2.0, 1.0]))
        config = UnstructuredConfig(first_order_method="mls")
        prior = mls_precision(grid, config)
        np.testing.assert_allclose(prior.matrix(), np.diag([0.00025, 0.0005, 0.00025]))
