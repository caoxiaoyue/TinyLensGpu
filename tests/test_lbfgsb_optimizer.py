"""Bounded single-start optimization with JAX gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.Inference.Optimizer import LBFGSBOptimizer
from TinyLensGpu.ObservationModel.LensImage._inversion_score import penalize_invalid_evidence


@pytest.mark.unit
def test_lbfgsb_respects_model_and_explicit_bounds_with_physical_gradients():
    class BoundedLikelihood:
        def get_dynamic_params(self):
            return (
                ParamU("x", 0.05, limits=(-0.75, 0.15)),
                ParamU("y", -2.8, limits=(-4.1, -2.0)),
            )

        def __call__(self, theta):
            assert theta.dtype == jnp.float64
            return -((theta[0] - 0.7) ** 2 + 2 * (theta[1] + 4) ** 2)

    with jax.experimental.enable_x64():
        optimizer = LBFGSBOptimizer(BoundedLikelihood())
        fit = optimizer.run(
            [0.05, -2.8], bounds=[(None, 0.8), (-3.7, None)], parameter_scale=[0.125, 0.75],
        )

    assert fit["success"], fit["message"]
    np.testing.assert_allclose(fit["x"], [0.15, -3.7], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(fit["jac"], [-1.1, 1.2], rtol=0.0, atol=1e-12)
    assert fit["fun"] == pytest.approx(0.4825, abs=1e-12)
    assert fit["nfev"] > 1
    assert fit["invalid_evaluations"] == 0


@pytest.mark.boundary
def test_lbfgsb_shrinks_a_trial_with_an_invalid_evidence_gradient():
    def loglike(theta):
        x = theta[0]
        return penalize_invalid_evidence(-4 * (x - 0.4) ** 2, x < 0.6, jnp.asarray(-1e10))

    fit = LBFGSBOptimizer(loglike).run([0.0], bounds=[(-0.5, 1.5)])

    assert fit["invalid_evaluations"] > 0
    assert fit["success"], fit["message"]
    np.testing.assert_allclose(fit["x"], [0.4], atol=2e-6, rtol=0.0)


@pytest.mark.boundary
def test_lbfgsb_keeps_valid_point_when_line_search_hits_nonfinite_likelihood():
    def loglike(theta):
        x = theta[0]
        return jnp.where(x < 0.05, -5 * (x - 1) ** 2, jnp.nan)

    optimizer = LBFGSBOptimizer(loglike)
    fit = optimizer.run([0.0], bounds=[(-0.5, 1.5)], options={"maxls": 1})

    assert not fit["success"]
    assert fit["invalid_evaluations"] > 0
    np.testing.assert_array_equal(fit["x"], [0.0])
    assert fit["fun"] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="finite at x0"):
        optimizer.run([0.2])
