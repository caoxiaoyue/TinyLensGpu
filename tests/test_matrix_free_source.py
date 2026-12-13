"""Matrix-free source precision and PCG versus physical dense systems."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.inversion.metric_energy import SourceRegularization
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from tests.test_dense_source_evidence import DATA, MASK, NOISE, model, precision


@pytest.mark.parametrize("order", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("weight", ["node", "derivative"])
def test_compact_precision(order, weight):
    with jax.experimental.enable_x64():
        prior = SourceRegularization(
            5,
            order,
            regularization_geometry="metric_energy",
            adaptive_reg_weighting=weight,
            source_bbox=None,
            source_axes=([0, 0.1, 0.2, 0.45, 1], [0, 0.25, 0.32, 0.5, 0.7]),
            scale=jnp.linspace(0.2, 1.2, 25),
            strength=2.7,
        )
        dense = prior.matrix()
        bands = prior.bands(dtype=jnp.float64)
        np.testing.assert_allclose(bands.diagonal, jnp.diag(dense))
        np.testing.assert_allclose(
            jax.vmap(bands.matvec)(jnp.eye(25)), dense, atol=1e-11
        )


def operator_model(*args, **kwargs):
    return model(
        *args,
        backend=PixelizedImageProbModelOperator,
        solver_type="pcg",
        preconditioner_type="jacobi",
        **kwargs
    )


@pytest.mark.parametrize("order", [2, 1, 0])
@pytest.mark.parametrize("weight", ["derivative", "node"])
@pytest.mark.parametrize("grid", ["mixture_cdf", "uniform"])
@pytest.mark.parametrize("geometry", ["metric_energy", "pixel"])
@pytest.mark.parametrize("fixed", [False, True])
def test_source_system(order, weight, grid, geometry, fixed):
    with jax.experimental.enable_x64():
        args = grid, geometry, order, weight
        options = {}
        if fixed:
            options["interpolation"] = "cubic_hermite"
            if grid == "mixture_cdf":
                options["fixed_source_grid"] = (
                    model(*args, gamma=0.1).evaluate().source_grid
                )
            else:
                options["fixed_source_bbox"] = np.array(
                    [-0.8, 0.8, -0.8, 0.8], dtype=np.float64
                )
        dense = model(*args, **options)
        theta = jnp.array([0.13])
        result, diag = dense.evaluate_with_diagnostics(theta)
        with ck.ActiveContext(dense):
            dense.fill_params(theta)
            design, _ = dense.sim_obj.design_matrix(source_bbox=result.source_bbox)
        d = np.asarray(diag.regularization_scale).ravel()
        r = precision(result.source_grid, d, geometry, order, weight, 3.7)
        f = np.asarray(design) / NOISE[~MASK, None]
        fit = operator_model(*args, **options)
        for scaled in (True, False):
            operator, diagonal = fit.source_curvature(theta, z_space=scaled)
            prior = operator.data.regularization
            reference = r / np.outer(d, d) if scaled else r
            np.testing.assert_allclose(
                3.7 * prior.prior_diagonal(z_space=scaled), reference.diagonal()
            )
            probe = jnp.linspace(-1.0, 0.5, 16)
            np.testing.assert_allclose(
                3.7 * prior.prior_matvec(probe, z_space=scaled),
                reference @ probe,
                atol=1e-9,
            )
            matrix = f.T @ f + r
            if scaled:
                matrix /= np.outer(d, d)
            np.testing.assert_allclose(diagonal, matrix.diagonal(), rtol=1e-10)
            np.testing.assert_allclose(
                jax.vmap(operator.matvec)(jnp.eye(16)), matrix, atol=1e-9
            )
        fit.pcg_rtol = 1e-11
        solved = fit.reconstruct(theta)
        assert solved.solver_info.converged
        s = np.asarray(solved.source_pixels)
        rhs = f.T @ (DATA[~MASK] / NOISE[~MASK])
        residual = (matrix @ s - rhs) / d
        assert np.linalg.norm(residual) <= 2e-11 * np.linalg.norm(rhs / d)
        np.testing.assert_allclose(s, result.source_pixels, atol=1e-8)
        np.testing.assert_allclose(solved.model_image, result.model_image, atol=1e-9)
        np.testing.assert_allclose(
            s @ r @ s, diag.source_regularization_energy, rtol=1e-8
        )


def test_exhausted_budget_is_visible_and_evidence_is_rejected():
    fit = operator_model("mixture_cdf", "metric_energy", 1, "derivative")
    fit.pcg_max_iter = 1
    theta = jnp.array([0.13])
    result = jax.jit(fit.reconstruct)(theta)
    assert not result.solver_info.converged
    assert result.solver_info.n_iter == 1
    assert result.solver_info.residual_norm > 0
    assert result.log_evidence is None
    np.testing.assert_array_equal(result.model_image, 0)
    np.testing.assert_array_equal(result.source_pixels, 0)
    with pytest.raises(ValueError, match="reconstruction only"):
        fit.evaluate(theta)


@pytest.mark.slow
def test_large_dynamic_solve_has_bounded_storage():
    n = 192
    with jax.experimental.disable_x64():
        fit = operator_model("mixture_cdf", "metric_energy", 1, "derivative", n=n)
        fit.pcg_max_iter = 1600
        theta = jnp.array([0.13])
        compiled = jax.jit(fit.reconstruct).lower(theta).compile()
        stats = compiled.memory_analysis()
        if stats is not None:
            assert stats.temp_size_in_bytes + stats.output_size_in_bytes < 1024 * n**2
        result = compiled(theta)
        assert result.solver_info.converged, result.solver_info
        assert result.source_pixels.shape == (n**2,)
        assert jnp.linalg.norm(result.model_image) > 0


def test_pixel_only_helpers_reject_a_bound_metric_prior():
    from TinyLensGpu.utils.inversion.regularization import (
        FiniteDifferenceRegularization,
        RegData,
    )

    prior = SourceRegularization(
        3,
        "first-order",
        regularization_geometry="metric_energy",
        adaptive_reg_weighting="derivative",
        source_bbox=(-1, 1, -1, 1),
        scale=None,
        strength=1.0,
    )
    data = RegData(scaled_bands=prior.bands(dtype=jnp.float32))
    pixel = FiniteDifferenceRegularization(3, "first-order")
    with pytest.raises(ValueError, match="bound precision"):
        pixel.scaled_off_diagonal_bands(data, 1.0)
    with pytest.raises(ValueError, match="bound precision"):
        pixel.apply_factor_free(jnp.ones((9, 1)), data)
