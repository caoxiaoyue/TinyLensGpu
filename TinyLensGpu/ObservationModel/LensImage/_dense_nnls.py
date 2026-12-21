"""Fixed-active-set refinement for dense nonnegative source inversion."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl


class DenseNNLSInfo(NamedTuple):
    """KKT convergence and strict complementarity in solve coordinates."""

    converged: jax.Array
    gradient_valid: jax.Array


def refine_nnls(curvature, rhs, estimate):
    """Solve the free normal equations, differentiating only that system."""
    # A projected diagonal step distinguishes small positive coefficients
    # from interior-point residuals at a binding constraint.
    estimate = jax.lax.stop_gradient(estimate)
    dual = curvature @ estimate - rhs
    free = jnp.diag(curvature) * estimate > dual
    restricted = jnp.where(free[:, None] & free[None, :], curvature, 0)
    restricted += jnp.diag((~free).astype(curvature.dtype))
    solution = jsl.solve(restricted, jnp.where(free, rhs, 0), assume_a="pos")
    # Compare primal and dual margins in unit-column coordinates so that
    # scaling a basis vector does not change the strict complementarity test.
    norms = jnp.sqrt(jnp.diag(curvature))
    primal = solution * norms
    dual = (curvature @ solution - rhs) / norms
    scale = jnp.maximum(jnp.max(jnp.abs(rhs / norms)), jnp.max(jnp.abs(primal)))
    eps = jnp.finfo(solution.dtype).eps
    residual = jnp.where(free, dual, jnp.minimum(dual, 0))
    tolerance = 64 * eps * scale
    converged = (
        jnp.all(jnp.isfinite(estimate))
        & jnp.isfinite(scale)
        & jnp.all(primal >= -tolerance)
        & jnp.all(jnp.abs(residual) <= tolerance)
    )
    solution = jnp.where((primal < 0) & (primal >= -tolerance), 0, solution)
    stable = jnp.all(jnp.where(free, primal, dual) > jnp.sqrt(eps) * scale)
    # A nonfinite estimate can select an empty free set and yield false zeros.
    # Weak complementarity alone invalidates derivatives, not the primal fit.
    solution = jnp.where(converged, solution, jnp.nan)
    return solution, DenseNNLSInfo(converged, converged & stable)
