"""Bounded local maximization of an array-valued JAX likelihood."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import Bounds, minimize

from TinyLensGpu.Inference.Optimizer.base_optimizer import BaseOptimizer


def _bound_pairs(bounds, ndim):
    if bounds is None:
        return np.broadcast_to([-np.inf, np.inf], (ndim, 2))
    pairs = np.asarray(bounds, dtype=object)
    if pairs.shape != (ndim, 2):
        raise ValueError("bounds must contain a (lower, upper) pair per parameter")
    return np.array([
        (lower if lower is not None else -np.inf, upper if upper is not None else np.inf)
        for lower, upper in pairs
    ], dtype=np.float64)


def _model_limits(model):
    get_params = getattr(model, "get_dynamic_params", None)
    params = get_params() if get_params is not None else getattr(model, "dynamic_params", ())
    pairs = []
    for param in params:
        limits = getattr(param, "limits", None)
        size = max(1, prod(param.shape))
        pairs.extend([limits if limits is not None else (None, None)] * size)
    return pairs or None


class LBFGSBOptimizer(BaseOptimizer):
    """Maximize a scalar JAX log likelihood from one physical parameter vector.

    Pass the model directly so JAX can trace the score and its gradient together.
    Model parameter limits and any explicit bounds apply in physical space.
    Construct a new optimizer when rebuilding the model with different fixed inputs.
    """

    def __init__(self, prob_model, ndim=None):
        super().__init__(prob_model=prob_model, ndim=ndim)
        self._value_and_grad = jax.jit(jax.value_and_grad(prob_model))

    def loglike_jax(self, theta):
        """Evaluate the model at the precision of the supplied parameters."""
        return self.prob_model(jnp.asarray(theta))

    def run(self, x0, bounds=None, *, parameter_scale=None, options=None):
        """Run SciPy L-BFGS-B with the JAX value and gradient.

        ``x0`` is a finite flat vector in the model's dynamic-parameter order.
        ``bounds`` is a sequence of pairs, with ``None`` for an open endpoint.
        Supplied bounds intersect the model's hard limits. ``parameter_scale``
        optionally gives positive per-parameter scales for the search. ``options``
        is passed to SciPy's L-BFGS-B.

        The returned ``x`` and ``jac`` are in physical coordinates, and ``fun``
        and ``jac`` refer to the negative log likelihood. The raw SciPy ``result``
        uses the search coordinates. A failed search returns the best valid
        point it evaluated with ``success=False``. The initial score and gradient
        must be finite. Nonfinite trials are rejected during the search.
        """
        initial = np.asarray(x0)
        if (
            initial.ndim != 1 or initial.size == 0 or initial.dtype.kind not in "fiu"
            or not np.all(np.isfinite(initial))
        ):
            raise ValueError("x0 must be a nonempty, finite real parameter vector")
        ndim = initial.size
        if self.ndim is not None and ndim != self.ndim:
            raise ValueError(f"x0 must contain {self.ndim} parameters")
        dtype = jnp.result_type(initial, jnp.float32)
        initial = initial.astype(np.float64)

        declared = _bound_pairs(_model_limits(self.prob_model), ndim)
        requested = _bound_pairs(bounds, ndim)
        lower = np.maximum(declared[:, 0], requested[:, 0])
        upper = np.minimum(declared[:, 1], requested[:, 1])
        if (
            np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper)
            or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper))
        ):
            raise ValueError("model limits and supplied bounds must define nonempty intervals")
        if np.any(initial < lower) or np.any(initial > upper):
            raise ValueError("x0 must lie within the parameter bounds")

        scale = (
            np.ones(ndim) if parameter_scale is None
            else np.asarray(parameter_scale, dtype=np.float64)
        )
        if scale.shape != initial.shape or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("parameter_scale must contain one finite positive scale per parameter")
        z0 = initial / scale
        search_bounds = Bounds(lower / scale, upper / scale)

        def evaluate(theta):
            value, gradient = self._value_and_grad(jnp.asarray(theta, dtype=dtype))
            return -float(value), -np.asarray(gradient, dtype=np.float64)

        initial_loss, initial_gradient = evaluate(initial)
        initial_jac = initial_gradient * scale
        if not np.isfinite(initial_loss) or not np.all(np.isfinite(initial_jac)):
            raise ValueError("the log likelihood and its gradient must be finite at x0")

        # Keep rejected trials worse than the starting loss and finite so
        # L-BFGS-B can interpolate a smaller line-search step.
        rejected_loss = min(initial_loss + max(1.0, abs(initial_loss)), np.finfo(np.float64).max)
        best_x, best_loss, best_gradient = initial, initial_loss, initial_gradient
        invalid_evaluations = 0
        history = []

        def objective(z):
            nonlocal best_x, best_loss, best_gradient, invalid_evaluations
            if np.array_equal(z, z0):
                return initial_loss, initial_jac
            theta = np.clip(z * scale, lower, upper)
            loss, gradient = evaluate(theta)
            jac = gradient * scale
            if not np.isfinite(loss) or not np.all(np.isfinite(jac)):
                invalid_evaluations += 1
                return rejected_loss, np.zeros_like(z)
            if loss < best_loss:
                best_x, best_loss, best_gradient = theta, loss, gradient
            return loss, jac

        def record_iteration(_):
            history.append(best_loss)

        result = minimize(
            objective, z0, method="L-BFGS-B", jac=True, bounds=search_bounds,
            options=options, callback=record_iteration,
        )
        message = str(result.message)
        success = bool(result.success)
        if success:
            final_x = np.clip(result.x * scale, lower, upper)
            final_loss, final_gradient = evaluate(final_x)
            success = bool(np.isfinite(final_loss) and np.all(np.isfinite(final_gradient * scale)))
            if not success:
                message = "L-BFGS-B returned a point with nonfinite likelihood or gradient"
            elif invalid_evaluations and np.array_equal(final_x, initial):
                success = False
                message = "L-BFGS-B made no progress after invalid likelihood trials"
        if not success:
            final_x, final_loss, final_gradient = best_x, best_loss, best_gradient

        self.ndim = ndim
        self.optimization_result = result
        self.best_params = final_x
        self.best_value = final_loss
        self.iteration = getattr(result, "nit", 0)
        self.best_values_history = history
        return {
            "x": final_x,
            "fun": final_loss,
            "jac": final_gradient,
            "nfev": result.nfev,
            "nit": self.iteration,
            "success": success,
            "message": message,
            "invalid_evaluations": invalid_evaluations,
            "result": result,
        }
