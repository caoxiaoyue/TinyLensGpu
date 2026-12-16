"""Paired operator and Cholesky checks for scattered luminosity priors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.Inference.build_likelihood import make_likelihood

from .test_unstructured_luminosity import IMAGE, fit


def dynamic_rho():
    rho = ParamU("adaptive_reg_rho", 1.2, prior_settings=[0.0, 5.0], limits=[0.0, 5.0])
    rho.to_dynamic()
    return rho


def weighted(method, weighting, *, dense=False, projection=None, **kwargs):
    return fit(
        method,
        placement="brightness",
        seed=IMAGE,
        reference=IMAGE[::-1],
        adaptive_reg_rho=dynamic_rho(),
        adaptive_reg_weighting_scheme=weighting,
        adaptive_reg_projection_n=projection,
        operator_options=None if dense else kwargs,
    )


@pytest.mark.parametrize("method", ["graph", "mls"])
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_weighted_fit_matches_cholesky(method, weighting):
    with jax.experimental.enable_x64():
        theta = jnp.array([1.2])
        dense = weighted(method, weighting, dense=True)
        operator = weighted(method, weighting, slq_seed=9)
        exact, ref = dense.evaluate_with_diagnostics(theta)
        result, diag = operator.evaluate_with_diagnostics(theta)
        assert diag.valid and diag.evidence_valid
        np.testing.assert_allclose(result.source_grid.nodes, exact.source_grid.nodes)
        np.testing.assert_allclose(diag.regularization_scale, ref.regularization_scale)
        np.testing.assert_allclose(result.source_pixels, exact.source_pixels, atol=1e-7)
        np.testing.assert_allclose(result.model_image, exact.model_image, atol=1e-7)
        np.testing.assert_allclose(
            diag.scaled_prior_logdet, ref.scaled_prior_logdet, atol=1e-6
        )
        np.testing.assert_allclose(
            diag.scaled_curvature_logdet, ref.scaled_curvature_logdet, atol=1e-6
        )
        np.testing.assert_allclose(result.log_evidence, exact.log_evidence, atol=1e-6)

        scale = ref.regularization_scale
        physical, diagonal = operator.source_curvature(theta)
        scaled, scaled_diagonal = operator.source_curvature(theta, z_space=True)
        probe = jnp.linspace(-1, 1, len(scale))
        np.testing.assert_allclose(scaled_diagonal, diagonal / scale**2, rtol=1e-9)
        np.testing.assert_allclose(
            scaled.matvec(probe),
            physical.matvec(probe / scale) / scale,
            rtol=1e-9,
            atol=1e-10,
        )


@pytest.mark.parametrize("method", ["graph", "mls"])
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_fixed_probe_rho_derivative_and_dense_agreement(method, weighting):
    with jax.experimental.enable_x64():
        theta = jnp.array([1.2])

        def measure(model):
            fn = jax.jit(jax.value_and_grad(make_likelihood(model)))
            score, grad = fn(theta)
            assert score > -1e10 and jnp.isfinite(grad).all()
            delta = fn(theta + 0.2)[0] - score
            for h in (1e-5, 5e-6):
                fd = (fn(theta + h)[0] - fn(theta - h)[0]) / (2 * h)
                np.testing.assert_allclose(grad[0], fd, rtol=1e-4, atol=1e-7)
            return np.array([score, delta, grad[0]])

        args = {"method": method, "weighting": weighting, "projection": 4}
        exact = measure(weighted(**args, dense=True))
        for count, depth in [(4, 6), (16, 9)]:
            model = weighted(
                **args, slq_probe_count=count, slq_lanczos_steps=depth, slq_seed=9
            )
            errors = np.abs(measure(model) - exact)
            print(method, weighting, count, "dense", exact, "errors", errors)
            if count == 16:  # Complete Walsh block and full Lanczos depth.
                np.testing.assert_allclose(errors, 0, atol=1e-6)


@pytest.mark.parametrize("method,weighting", [("graph", "node"), ("mls", "derivative")])
def test_large_weighted_likelihood_uses_local_storage(method, weighting):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
    from TinyLensGpu.utils.lensing import UnstructuredConfig

    with jax.experimental.enable_x64():
        side = 100
        count = side**2
        image = np.linspace(0, 1, count).reshape(side, side)
        anchors = np.indices(image.shape).reshape(2, -1).T - (side - 1) / 2
        source = PixelizedSourceModel(
            source_grid_type="unstructured",
            n_nodes=count,
            unstructured_config=UnstructuredConfig(
                first_order_method=method,
                max_neighbors=32,
                max_reg_neighbors=32,
                chunk_size=128,
                reg_bandwidth_scale=3,
            ),
            adaptive_reg_weighting_scheme=weighting,
            adaptive_reg_rho=dynamic_rho(),
            log_lambda_reg=np.log(0.1),
        )
        model = PixelizedImageProbModelOperator(
            image,
            np.ones_like(image),
            np.ones((1, 1)),
            1.0,
            PhysicalModel(lens_mass=[Shear(0.01, 0.0)], source_light=[source]),
            image_plane_anchors=anchors,
            adapt_image=image[::-1],
            slq_probe_count=2,
            slq_lanczos_steps=4,
        )
        theta = jnp.array([1.2])
        lowered = jax.jit(jax.value_and_grad(model)).lower(theta)
        assert f"tensor<{count}x{count}x" not in lowered.as_text()
        compiled = lowered.compile()
        stats = compiled.memory_analysis()
        if stats is not None:
            print(method, "temporary bytes", stats.temp_size_in_bytes)
            assert stats.temp_size_in_bytes < 8 * count**2
        score, grad = compiled(theta)
        assert score > -1e10 and jnp.isfinite(grad).all() and grad[0] != 0


@pytest.mark.parametrize(
    "method,weighting", [(None, "node"), ("graph", "derivative"), ("mls", "node")]
)
def test_zero_rho_recovers_unweighted_uniform_placement(method, weighting):
    with jax.experimental.enable_x64():
        model = fit(
            method,
            adaptive_reg_rho=dynamic_rho(),
            adaptive_reg_weighting_scheme=weighting,
            operator_options={"preconditioner_type": "block", "block_size": 4},
        )
        plain = fit(method, reference=None, operator_options={}).evaluate()
        evaluate = jax.jit(model.evaluate)
        off = evaluate(jnp.array([0.0]))
        on = evaluate(jnp.array([1.2]))
        assert plain.solver_info.converged and on.solver_info.converged
        np.testing.assert_allclose(off.source_pixels, plain.source_pixels, atol=1e-7)
        np.testing.assert_allclose(off.log_evidence, plain.log_evidence, atol=1e-6)
        np.testing.assert_allclose(on.source_grid.nodes, plain.source_grid.nodes)
        assert not np.allclose(on.source_pixels, plain.source_pixels)
        dense = fit(method, adaptive_reg_rho=1.2, adaptive_reg_weighting_scheme=weighting)
        np.testing.assert_allclose(
            on.log_evidence, dense.evaluate().log_evidence, atol=1e-6
        )
        invalid = evaluate(jnp.array([-0.1]))
        assert not invalid.solver_info.converged and invalid.log_evidence == -1e10
