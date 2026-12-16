"""Luminosity priors on scattered source nodes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.utils.inversion.graph_energy import graph_precision
from TinyLensGpu.utils.inversion.mls_energy import mls_precision
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid

from tests.test_unstructured_graph import explicit_precision
from tests.test_unstructured_mls_energy import explicit_prior


@pytest.mark.parametrize("build", [graph_precision, mls_precision])
def test_pair_uses_geometric_strength_and_local_damping(build):
    with jax.experimental.enable_x64():
        grid = UnstructuredGrid(jnp.array([[0.0, 0], [1.0, 0]]), jnp.array([1.0, 3.0]))
        config = UnstructuredConfig(first_order_damping=0.04)
        # Strengths 4 and 25 give an edge strength of 10.
        plain = build(grid, config).matrix()
        expected = 10 * (plain - np.diag([0.01, 0.03])) + np.diag([0.04, 0.75])
        weighted = build(grid, config, scale=jnp.array([2.0, 5.0]))
        np.testing.assert_allclose(weighted.matrix(), expected, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(
            weighted.apply(jnp.array([2.0, 1.0])),
            expected @ np.array([2.0, 1.0]),
            atol=1e-9,
        )


IMAGE = np.arange(16, dtype=float).reshape(4, 4) / 10


def fit(
    method,
    placement="uniform",
    reference=IMAGE,
    seed=None,
    mass=None,
    fixed=None,
    operator_options=None,
    **options
):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=9,
        unstructured_config=UnstructuredConfig(
            weighting=placement,
            power=2,
            first_order_method=method,
            bandwidth_scale=5,
            seed=41,
        ),
        regularization_type="first-order" if method else "zero-order",
        **({"log_lambda_reg": np.log(2.5)} | options),
    )
    cls = PixelizedImageProbModel
    if operator_options is not None:
        from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
            PixelizedImageProbModelOperator,
        )
        cls = PixelizedImageProbModelOperator
    return cls(
        IMAGE,
        np.full_like(IMAGE, 0.2),
        np.ones((1, 1)),
        0.4,
        PhysicalModel(
            lens_mass=[mass if mass is not None else Shear(0.0, 0.0)],
            source_light=[source],
        ),
        adapt_image=reference,
        source_seed_image=seed,
        nsub=1,
        fixed_source_grid=fixed,
        **(operator_options or {}),
    )


@pytest.mark.parametrize("method", [None, "graph", "mls"])
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_placement_and_native_projection_are_independent(method, weighting):
    with jax.experimental.enable_x64():
        for placement in ("uniform", "brightness"):
            plain = fit(method, placement, reference=None, seed=IMAGE).evaluate()
            for separate in (False, True):
                reference = IMAGE[::-1] if separate else IMAGE
                args = (method, placement, reference, IMAGE if separate else None)
                rho = ParamU(
                    "adaptive_reg_rho",
                    0.0,
                    prior_settings=[0.0, 5.0],
                    limits=[0.0, 5.0],
                )
                rho.to_dynamic()
                model = fit(
                    *args, adaptive_reg_rho=rho, adaptive_reg_weighting_scheme=weighting
                )
                off = model.evaluate(jnp.array([0.0]))
                np.testing.assert_allclose(
                    off.log_evidence, plain.log_evidence, atol=1e-9
                )
                np.testing.assert_allclose(
                    off.source_pixels, plain.source_pixels, atol=1e-10
                )
                result, diag = model.evaluate_with_diagnostics(jnp.array([2.0]))
                assert diag.valid
                np.testing.assert_array_equal(
                    result.source_grid.nodes, plain.source_grid.nodes
                )
                assert not np.allclose(result.source_pixels, plain.source_pixels)
                # Delta PSF and one ray per pixel isolate signed MLS projection.
                design = np.asarray(model.sim_obj.design_matrix()[0])
                power = design**2
                u = np.minimum(reference.ravel() / np.percentile(reference, 99.5), 1)
                projected = (power.T @ u) / (power.sum(axis=0) + 1e-4)
                scale = np.exp(1 - np.arcsinh(projected / 0.08) / np.arcsinh(12.5))
                np.testing.assert_allclose(diag.regularization_scale, scale, atol=1e-10)
                grid = result.source_grid
                config = model.source_model.unstructured_config
                strengths = scale**2 if weighting == "derivative" else None
                nodes, areas = map(np.asarray, grid)
                if method == "graph":
                    prior = explicit_precision(grid, config, strengths)
                elif method == "mls":
                    prior = explicit_prior(
                        nodes,
                        areas,
                        config.reg_bandwidth_scale,
                        config.first_order_damping,
                        strengths,
                    )
                else:
                    prior = np.diag(areas / areas.sum() * scale**2)
                if weighting == "node" and method:
                    prior *= np.outer(scale, scale)
                prior *= 2.5
                curvature = design.T @ design / 0.04 + prior
                pixels = np.linalg.solve(curvature, design.T @ IMAGE.ravel() / 0.04)
                np.testing.assert_allclose(
                    result.source_pixels, pixels, atol=1e-9, rtol=1e-9
                )
                correction = 2 * np.log(scale).sum()
                for matrix, reported in [
                    (prior, diag.scaled_prior_logdet),
                    (curvature, diag.scaled_curvature_logdet),
                ]:
                    assert reported == pytest.approx(
                        np.linalg.slogdet(matrix)[1] - correction, abs=1e-8
                    )
                print(
                    method,
                    weighting,
                    placement,
                    separate,
                    off.log_evidence,
                    result.log_evidence,
                )


def test_independent_projection_resolution_and_pow1():
    with jax.experimental.enable_x64():
        nodes = (np.indices((3, 3)).reshape(2, -1).T - 1) * 0.5
        model = fit(
            "graph",
            fixed=UnstructuredGrid(nodes),
            adaptive_reg_projection_n=4,
            adaptive_reg_rho=2.0,
            adaptive_reg_envelope="pow1",
        )
        result, diag = model.evaluate_with_diagnostics()
        # Nodes lie within the fitted ray extent. The projection raster
        # matches the detector, so bilinear sampling recovers the ramp.
        from scipy.ndimage import map_coordinates

        coords = np.asarray(result.source_grid.nodes).T[::-1] / 0.4 + 1.5
        u = np.minimum(IMAGE / np.percentile(IMAGE, 99.5), 1)
        brightness = map_coordinates(u, coords, order=1)
        expected = 1 / (brightness + (1 - brightness) * np.exp(-1))
        np.testing.assert_allclose(diag.regularization_scale, expected, atol=1e-10)


@pytest.mark.parametrize("method", ["graph", "mls"])
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_moving_grid_evidence_derivatives_and_strength_prior(method, weighting):
    from TinyLensGpu.PhysicalModel import Shear

    with jax.experimental.enable_x64():
        mass = Shear(0.13, 0.05)
        mass.gamma1.to_dynamic()
        bounds = [-3.0, 7.0]
        strength = ParamU(
            "log_lambda_reg", np.log(2.5), prior_settings=bounds, limits=bounds
        )
        rho = ParamU(
            "adaptive_reg_rho", 2.0, prior_settings=[0.0, 5.0], limits=[0.0, 5.0]
        )
        strength.to_dynamic()
        rho.to_dynamic()
        model = fit(
            method,
            "brightness",
            mass=mass,
            adaptive_reg_weighting_scheme=weighting,
            log_lambda_reg=strength,
            adaptive_reg_rho=rho,
        )
        assert model.source_model.log_lambda_reg is strength
        np.testing.assert_array_equal(strength.prior_settings, bounds)
        theta = jnp.asarray(model.get_values("flat"))
        evaluate = jax.jit(jax.value_and_grad(model))
        value, grad = evaluate(theta)
        assert value > -1e10 and np.all(np.abs(grad) > 1e-6)
        for h in (1e-5, 5e-6):
            fd = np.array(
                [
                    (evaluate(theta + d)[0] - evaluate(theta - d)[0]) / (2 * h)
                    for d in h * np.eye(3)
                ]
            )
            print(
                method, weighting, theta, value, grad, h, np.max(np.abs(grad / fd - 1))
            )
            np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("method", ["mls", "graph"])
def test_changing_support_action_and_normalization(method):

    # The final node crosses the origin's support at x=1.
    nodes = np.array([[0.0, 0], [0.3, 0.2], [0.4, -0.3], [0.7, 0.4], [1.0, 0]])
    bandwidth = len(nodes) / np.linalg.norm(nodes - nodes.mean(axis=0))
    config = UnstructuredConfig(
        first_order_method=method, reg_bandwidth_scale=bandwidth
    )
    areas = np.array([1.0, 2.0, 1.0, 1.0, 2.0]) / 10
    strengths = np.array([1.0, 4.0, 2.0, 3.0, 100.0])
    values = np.array([1.0, -1.0, 0.0, 0.4, 2.0])
    with jax.experimental.enable_x64():
        build = graph_precision if method == "graph" else mls_precision

        @jax.jit
        def prior_at(x):
            grid = UnstructuredGrid(
                jnp.asarray(nodes).at[-1, 0].set(x), jnp.asarray(areas)
            )
            return build(grid, config, scale=jnp.sqrt(strengths))

        def reference(x, equal=False):
            points = nodes.copy()
            points[-1, 0] = x
            if method == "graph":
                return explicit_precision((points, areas), config, strengths)
            return explicit_prior(
                points, areas, bandwidth, 1e-3, strengths, equal=equal
            )

        for h in (1e-3, 1e-5, 1e-7):
            matrices = []
            for x in (1 - h, 1 + h):
                prior = prior_at(x)
                expected = reference(x)
                np.testing.assert_allclose(
                    prior.apply(jnp.asarray(values)),
                    expected @ values,
                    atol=1e-9,
                    rtol=1e-9,
                )
                matrices.append(np.asarray(prior.matrix()))
                np.testing.assert_allclose(
                    prior.diagonal, np.diag(expected), atol=1e-9, rtol=1e-9
                )
                np.testing.assert_allclose(matrices[-1], expected, atol=1e-9, rtol=1e-9)
                assert np.linalg.slogdet(matrices[-1])[1] == pytest.approx(
                    np.linalg.slogdet(expected)[1], abs=1e-8
                )
            delta = np.linalg.norm(matrices[1] - matrices[0])
            control = np.linalg.norm(reference(1 + h, True) - reference(1 - h, True))
            print(method, h, delta, control)
            assert delta < 1000 * h
        if method == "mls":
            assert control > 0.1

        def normalized_energy(x):
            prior = prior_at(x)
            return (
                values @ prior.apply(jnp.asarray(values))
                - jnp.linalg.slogdet(prior.matrix())[1]
            )

        def oracle(x):
            matrix = reference(x)
            return values @ matrix @ values - np.linalg.slogdet(matrix)[1]

        grad = jax.jit(jax.grad(normalized_energy))(1.0)
        for h in (1e-5, 5e-6):
            fd = (oracle(1 + h) - oracle(1 - h)) / (2 * h)
            np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-8)


def test_placement_reference_does_not_enable_or_replace_luminosity_reference():
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=9,
        adaptive_reg_rho=2.0,
        unstructured_config=UnstructuredConfig(first_order_method="graph"),
        log_lambda_reg=0.0,
    )
    np.testing.assert_allclose(
        source.log_lambda_reg.prior_settings, np.log([1e-3, 1e5])
    )
    with pytest.raises(ValueError, match="requires adapt_image"):
        fit("graph", "brightness", reference=None, seed=IMAGE, adaptive_reg_rho=2.0)
