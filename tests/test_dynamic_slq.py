"""Fixed-probe SLQ on a moving MixCDF source versus dense Cholesky."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_dense_source_evidence import model
from tests.test_matrix_free_source import operator_model
from TinyLensGpu.Inference import ParamU


def observables(fit, theta):
    result, diag = fit.evaluate_with_diagnostics(theta)
    assert diag.valid and diag.evidence_valid
    return np.array(
        [
            diag.scaled_prior_logdet,
            diag.scaled_curvature_logdet,
            result.log_evidence,
        ]
    )


@pytest.mark.parametrize("order", [1, 2, 0])
@pytest.mark.parametrize("weight", ["derivative", "node"])
def test_tiny_score(order, weight):
    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", order, weight
        fit = operator_model(*args, slq_seed=17)
        fit.pcg_rtol = 1e-11
        theta = jnp.array([0.13])
        actual = observables(fit, theta)
        exact = observables(model(*args), theta)
        np.testing.assert_allclose(actual, exact, atol=1e-8, rtol=0)


@pytest.mark.parametrize("order,n", [(1, 8), (2, 7)])
def test_accelerated_prior_and_budget_error(order, n):
    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", order, "derivative"
        theta = jnp.array([0.13])
        exact = observables(model(*args, n=n), theta)
        errors = []
        for stride, steps in [(2, 4), (n, 32)]:
            fit = operator_model(
                *args,
                n=n,
                slq_seed=71,
                slq_probing_stride=stride,
                slq_lanczos_steps=steps
            )
            fit.pcg_rtol = 1e-10
            eager = observables(fit, theta)
            if stride == 2:
                # Full probing can hide a layout change in the signed probes.
                batch = jax.jit(jax.vmap(fit.evaluate))(theta[None, :])
                np.testing.assert_allclose(
                    batch.log_evidence[0], eager[2], atol=1e-8, rtol=0
                )
            errors.append(eager - exact)
            print(order, stride, steps, errors[-1])
            assert abs(errors[-1][0]) < 1e-8
        assert abs(errors[1][2]) < abs(errors[0][2])
        np.testing.assert_allclose(errors[1], 0, atol=1e-7)


@pytest.mark.parametrize("weight,stride,steps", [("derivative", 2, 4), ("node", 4, 16)])
def test_score_gradients(weight, stride, steps):
    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", 1, weight
        n = 7 if weight == "derivative" else 4
        rho = ParamU("adaptive_reg_rho", 2.0, limits=[0.0, 10.0])
        rho.to_dynamic()
        fit = operator_model(
            *args,
            n=n,
            rho=rho,
            slq_seed=17,
            slq_probing_stride=stride,
            slq_lanczos_steps=steps
        )
        fit.source_model.log_lambda_reg.to_dynamic()
        fit.pcg_rtol = 1e-11
        assert [p.name for p in fit.get_dynamic_params()] == [
            "gamma1",
            "log_lambda_reg",
            "adaptive_reg_rho",
        ]
        theta = jnp.array([0.137, 1.2, 2.3])
        score = jax.jit(fit)
        gradient = jax.jit(jax.grad(fit))(theta)
        h = 1e-5
        diff = np.array(
            [(score(theta + d) - score(theta - d)) / (2 * h) for d in h * jnp.eye(3)]
        )
        print(weight, gradient, diff)
        np.testing.assert_allclose(gradient, diff, atol=1e-6, rtol=1e-6)
        for mass, strength, luminosity in [(0.15, 1.2, 2.3), (0.137, 1.2, 4.0)]:
            cold = operator_model(
                *args,
                n=n,
                rho=luminosity,
                strength=np.exp(strength),
                slq_seed=17,
                slq_probing_stride=stride,
                slq_lanczos_steps=steps
            )
            cold.pcg_rtol = 1e-11
            np.testing.assert_allclose(
                score(jnp.array([mass, strength, luminosity])),
                cold(jnp.array([mass])),
                atol=1e-8,
                rtol=0,
            )


@pytest.mark.parametrize("order", [1, 2])
def test_float32_score(order):
    args = "mixture_cdf", "metric_energy", order, "derivative"
    with jax.experimental.enable_x64():
        exact = observables(model(*args), jnp.array([0.13]))
    with jax.experimental.disable_x64():
        fit = operator_model(
            *args, slq_seed=17, slq_probing_stride=4, slq_lanczos_steps=16
        )
        theta = jnp.array([0.13])
        actual = observables(fit, theta)
        print("float32", order, actual - exact)
        np.testing.assert_allclose(actual, exact, rtol=0, atol=2e-3)
        assert jnp.all(jnp.isfinite(jax.jit(jax.grad(fit))(theta)))


def test_zero_order_small_detector_is_exact_above_tiny_grid_limit():
    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", 0, "derivative"
        theta = jnp.array([0.13])
        fit = operator_model(
            *args, n=8, slq_seed=17, slq_probing_stride=2, slq_lanczos_steps=4
        )
        fit.pcg_rtol = 1e-10
        actual = observables(fit, theta)
        exact = observables(model(*args, n=8), theta)
        np.testing.assert_allclose(actual, exact, atol=1e-7, rtol=0)


@pytest.mark.parametrize("weight", ["node", "derivative"])
def test_fixed_mapping_with_changing_luminosity(weight):
    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", 2, weight
        rho = ParamU("adaptive_reg_rho", 2.0, limits=[0.0, 10.0])
        rho.to_dynamic()
        fit = operator_model(*args, gamma=0.13, rho=rho, slq_seed=17)
        fit.pcg_rtol = 1e-11
        priors = []
        for luminosity in (0.0, 3.0, 0.0):
            terms = observables(fit, jnp.array([luminosity]))
            exact = observables(model(*args, rho=luminosity), jnp.array([0.13]))
            np.testing.assert_allclose(terms, exact, atol=1e-8, rtol=0)
            priors.append(terms[0])
        assert np.isclose(priors[0], priors[1]) == (weight == "node")


@pytest.mark.parametrize("preconditioner", ["gmg", "block"])
def test_slq_budget_independent_of_solver_preconditioner(preconditioner):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", 1, "derivative"
        settings = {
            "n": 8,
            "slq_seed": 71,
            "slq_probing_stride": 2,
            "slq_lanczos_steps": 4,
        }
        fit = model(
            *args,
            backend=PixelizedImageProbModelOperator,
            solver_type="pcg",
            preconditioner_type=preconditioner,
            block_size=4,
            **settings
        )
        basic = operator_model(*args, **settings)
        fit.pcg_rtol = basic.pcg_rtol = 1e-10
        theta = jnp.array([0.13])
        np.testing.assert_allclose(
            observables(fit, theta), observables(basic, theta), rtol=0, atol=1e-8
        )
