"""First derivatives for the SPD NNLS primitive. No AD through CUDA or DR."""

import jax
from jax import lax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from .solver import _local, _raw_solve, _residual, _second_output


@jax.custom_jvp
def _first_order(values):
    return values


@_first_order.defjvp
def _unsupported_hessian(primals, tangents):
    raise NotImplementedError("The NNLS solver implements first derivatives only")


def _zero(v):
    dtype = v.dtype if jnp.issubdtype(v.dtype, jnp.inexact) else jax.dtypes.float0
    return jnp.zeros(v.shape, dtype=dtype)


def _factor(h, free, opts):
    scale = jnp.where(free, lax.rsqrt(jnp.diag(h)), 0)
    a = scale[:, None] * h * scale[None, :] + jnp.diag((~free).astype(h.dtype))
    a = (a + a.T) * 0.5
    if opts.backend == "jax":
        return scale, jnp.linalg.cholesky(a)
    return scale, _local("gpu").sweep(a)[0]


def _restricted(h, free, opts, factors=None):
    """SPD principal solve in column-normalized coordinates, with fixed shape.

    Use the existing unpaired FP32 sweep as a preconditioner. Accumulate
    corrections against the *original* unscaled matrix so that forming the
    equilibrated system in float32 does not fix the final attainable accuracy.
    """
    scale, factor = _factor(h, free, opts) if factors is None else factors

    def apply(v):
        if opts.backend == "jax":
            return scale * jsl.cho_solve((factor, True), scale * v)
        return scale * (factor @ (scale * v))

    def solve(_, v):
        y = apply(v)
        y = y + apply(_residual(h, y, v, opts))
        return jnp.where(free, y, v)

    def matvec(v):
        return jnp.where(free, h @ jnp.where(free, v, 0), v)

    def project(v):
        # The solve is symmetric. Transposition must also refine the adjoint
        # residual, and must not attempt to transpose the FFI residual kernel.
        rhs = jnp.where(free, v, 0)
        return lax.custom_linear_solve(matvec, rhs, solve, symmetric=True)

    return project


def _linearization(h, b, x, opts):
    """Refine the active set for a reconstruction derivative only.

    A small bound on the objective error does not bound errors in a support
    indicator. Check the principal solution, not the final DR iterate. This
    also maps disconnected, undriven components to the binding branch.
    """
    initial = jnp.diag(h) * x > -_residual(h, x, b, opts)

    def trial(free):
        factors = _factor(h, free, opts)
        project = _restricted(h, free, opts, factors)
        z = project(b)
        dz = project(_residual(h, z, b, opts))
        z = z + dz
        residual = _residual(h, z, b, opts)
        proposed = jnp.where(free, z > 0, residual > 0)
        return free, proposed, z, factors

    def cond(state):
        i, free, proposed, *_ = state
        return (i < 5) & jnp.any(free != proposed)

    def change(state):
        i, _, proposed, *_ = state
        return i + 1, *trial(proposed)

    _, free, proposed, z, factors = lax.while_loop(
        cond, change, (jnp.int32(0), *trial(initial))
    )
    valid = jnp.all(free == proposed) & jnp.all(jnp.isfinite(z))
    return free, z, factors, valid


def _solution_jvp(h, b, x, dh, db, opts):
    # On the positive set F, H_FF dx_F = (db - sym(dH) x)_F. A zero
    # primal and zero multiplier have no unique classical Jacobian. The
    # strict '>' chooses the binding branch at an exact tie.
    h = 0.5 * (h + h.T)
    free, z, factors, valid = _linearization(h, b, x, opts)
    solve_free = _restricted(h, free, opts, factors)
    guard = jnp.where(valid, jnp.ones((), h.dtype), jnp.nan)
    rhs = guard * (db - dh @ z)
    dx = guard * solve_free(rhs)
    # The returned primal can contain tiny positive values where the
    # principal solution is zero. Use the same corrected set for the dual.
    ddual = guard * jnp.where(free, 0, h @ dx - rhs)
    return dx, ddual


def _chol_jvp(factor, dh):
    # L^-1 dL is the lower triangle of L^-1 dH L^-T with halved diagonal.
    tmp = jsl.solve_triangular(factor, dh, lower=True)
    w = jsl.solve_triangular(factor, tmp.T, lower=True).T
    return factor @ (jnp.tril(w, -1) + jnp.diag(0.5 * jnp.diag(w)))


def _triangular_inverse(factor, tri, opts):
    # A requested pivot upgrade can change the returned L. Never pair that
    # L with an inverse of the old factor. The default path has no re-solve.
    if tri is None or opts.logdet_pivot_max is not None:
        eye = jnp.eye(factor.shape[0], dtype=factor.dtype)
        tri = jsl.solve_triangular(factor, eye, lower=True).T
    return tri


def _covariance(tri, cuda):
    if cuda and tri.shape[0] >= 512:
        return _local("gpu").symmetric_product(tri, upper=True)
    return tri @ tri.T


def solve_jvp(opts, output, primals, tangents):
    h, b = _first_order(primals)
    dh, db = tangents
    result = _raw_solve(h, b, opts, save_inverse=output == "logdet")
    x, factor, info = result[:3]
    other = _second_output(h, b, x, factor, opts, output)
    guard = jnp.where(info.converged, jnp.ones((), h.dtype), jnp.nan)
    # Multipliers on both sides retain the invalid signal under transposition,
    # including fully constrained systems. Diagnostics are not observables.
    dh = (dh + dh.T) * (0.5 * guard)
    dx, ddual = _solution_jvp(h, b, x, dh, guard * db, opts)
    dx = guard * dx
    if output == "logdet":
        tri = _triangular_inverse(factor, result[3], opts)
        dother = 0.5 * jnp.sum(_covariance(tri, opts.backend != "jax") * dh)
    elif output == "dual":
        dother = guard * ddual
    else:
        dother = _chol_jvp(factor, dh)
    return (x, other, info), (dx, dother, jax.tree.map(_zero, info))
