"""Dense Cholesky qualification on a compact Gaussian behind external shear."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, Shear

pytestmark = pytest.mark.integration


def model(
    *, fixed=False, weighting="derivative", interpolation="bilinear", projection=3
):
    y, x = np.mgrid[0:6, 0:6]
    x, y = (x - 2.5) * 0.2, (2.5 - y) * 0.2
    u, v = 0.9 * x - 0.03 * y, 1.1 * y - 0.03 * x
    data = np.exp(-((u - 0.12) ** 2 + (v + 0.06) ** 2) / (2 * 0.12**2))
    gamma = ParamU("gamma1", 0.1)
    strength = ParamU("log_lambda_reg", 1.0)
    rho = ParamU("adaptive_reg_rho", 2.0, limits=[0.0, 10.0])
    for param in (gamma, strength, rho):
        param.to_dynamic()
    source = PixelizedSourceModel(
        4,
        log_lambda_reg=strength,
        source_grid_type="mixture_cdf",
        regularization_geometry="metric_energy",
        regularization_type="first-order",
        adaptive_reg_weighting_scheme=weighting,
        adaptive_reg_rho=rho,
        adaptive_reg_projection_n=projection,
        interpolation=interpolation,
    )
    grid = model().evaluate(jnp.array([0.1, 1.0, 2.0])).source_grid if fixed else None
    fit = PixelizedImageProbModel(
        image_data=data,
        noise_map=np.full_like(data, 0.04),
        adapt_image=data,
        mask=np.zeros_like(data, dtype=bool),
        dpix=0.2,
        nsub=2,
        psf_kernel=np.array([[0, 1, 0], [1, 6, 1], [0, 1, 0]]) / 10,
        phys_model=PhysicalModel(lens_mass=[Shear(gamma, 0.03)], source_light=[source]),
        solver_type="cholesky",
        fixed_source_grid=grid,
    )
    assert [p.name for p in fit.get_dynamic_params()] == [
        "gamma1",
        "log_lambda_reg",
        "adaptive_reg_rho",
    ]
    return fit


def observables(fit, theta):
    result, terms = fit.evaluate_with_evidence_terms(theta)
    return jnp.append(
        result.model_image.ravel(),
        jnp.array(
            [
                terms.source_regularization_energy,
                terms.scaled_prior_logdet,
                terms.scaled_curvature_logdet,
                result.log_evidence,
            ]
        ),
    )


def host_observables(fit, theta):
    result, diag = fit.evaluate_with_diagnostics(theta)
    assert diag.valid and diag.evidence_valid
    return np.r_[
        result.model_image.ravel(),
        diag.source_regularization_energy,
        diag.scaled_prior_logdet,
        diag.scaled_curvature_logdet,
        result.log_evidence,
    ]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("weighting", ["derivative", "node"])
@pytest.mark.parametrize(
    "interpolation, projection", [("bilinear", 3), ("cubic_hermite", 5)]
)
def test_dense_derivatives(fixed, weighting, interpolation, projection):
    with jax.experimental.enable_x64():
        fit = model(
            fixed=fixed,
            weighting=weighting,
            interpolation=interpolation,
            projection=projection,
        )
        theta = jnp.array([0.137, 1.2, 2.3])
        boundary = theta.at[2].set(0.0)
        jacobian = jax.jacfwd(lambda t: observables(fit, t))
        jac = jacobian(theta)
        # Near eps**(1/3) for a second-order stencil in float64.
        h = 1e-5
        for column, delta in zip(jac.T, h * jnp.eye(3)):
            diff = (
                host_observables(fit, theta + delta)
                - host_observables(fit, theta - delta)
            ) / (2 * h)
            print("central", np.max(abs(column - diff)))
            np.testing.assert_allclose(column, diff, atol=1e-7, rtol=1e-6)

        # Second-order forward difference stays inside the support of rho.
        step = jnp.array([0.0, 0.0, h])
        base, first, second = [
            host_observables(fit, boundary + i * step) for i in range(3)
        ]
        right = (-3 * base + 4 * first - second) / (2 * h)
        jac0 = jacobian(boundary)
        print("right", np.max(abs(jac0[:, 2] - right)))
        np.testing.assert_allclose(jac0[:, 2], right, atol=1e-7, rtol=1e-6)

        scores, gradients = jax.jit(jax.vmap(jax.value_and_grad(fit)))(
            jnp.stack([theta, boundary])
        )
        expected = np.stack([jac[-1], jac0[-1]])
        print("batch gradient", np.max(abs(gradients - expected)))
        np.testing.assert_allclose(
            scores, [host_observables(fit, theta)[-1], base[-1]], atol=1e-9, rtol=1e-10
        )
        np.testing.assert_allclose(gradients, expected, atol=1e-9, rtol=1e-10)


def test_compact_source_precision():
    def measure(x64):
        with jax.experimental.enable_x64(x64):
            fit = model()
            trials = jnp.array([[0.137, 1.2, 2.3], [0.137, np.log(1e5), 2.3]])

            def values(theta):
                obs = observables(fit, theta)
                return obs, obs

            jac, obs = jax.jit(jax.vmap(jax.jacfwd(values, has_aux=True)))(trials)
            assert obs.dtype == (jnp.float64 if x64 else jnp.float32)
            assert jnp.isfinite(obs).all() and jnp.isfinite(jac).all()
            return np.asarray(obs), np.asarray(jac)

    actual, reference = measure(False), measure(True)
    # The final four scalars accumulate over pixels. After clipping the PSF
    # halo the log evidence in the first trial nearly cancels (about -0.53).
    for name, a, b in zip(("values", "jacobian"), actual, reference):
        print(
            name,
            "max absolute and normalized errors",
            np.max(abs(a - b).reshape(2, -1), axis=1),
            np.max((abs(a - b) / (1 + abs(b))).reshape(2, -1), axis=1),
        )
        np.testing.assert_allclose(a[:, :-4], b[:, :-4], atol=5e-6, rtol=5e-6)
        np.testing.assert_allclose(a[:, -4:], b[:, -4:], atol=2e-5, rtol=5e-6)


def test_invalid_proposals_are_rejected():
    fit = model()
    trials = jnp.array(
        [[0.137, 1.2, jnp.nan], [0.137, 1.2, -0.5], [0.137, jnp.inf, 2.0]]
    )

    def evaluate(theta):
        result, terms = fit.evaluate_with_evidence_terms(theta)
        return result.log_evidence, terms.evidence_valid

    (scores, valid), gradients = jax.jit(
        jax.vmap(jax.value_and_grad(evaluate, has_aux=True))
    )(trials)
    assert not valid.any()
    np.testing.assert_array_equal(scores, -1e10)
    assert not jnp.isfinite(gradients).all(axis=1).any()
    _, diagnostics = fit.evaluate_with_diagnostics(trials[1])
    assert not diagnostics.evidence_valid
    assert "adaptive_reg_rho" in diagnostics.evidence_invalid_reason
