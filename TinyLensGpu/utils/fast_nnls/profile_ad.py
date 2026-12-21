"""Stable first derivative of the fitted likelihood in whitened coordinates."""

from functools import lru_cache, partial
import jax
from jax import lax
import jax.numpy as jnp

from .derivatives import _covariance, _first_order, _restricted, _triangular_inverse
from .solver import _inputs, _local, _raw_solve, _residual


def _direct(a, t, cuda):
    cov = _covariance(t, cuda)
    return a @ cov, cov


@lru_cache(maxsize=16)
def _correction(opts, capacity):
    """Reuse the full covariance when only a few coefficients are binding.

    For C = H^-1 and binding indices J, the embedded free principal inverse
    is C - C[:,J] inv(C[J,J]) C[J,:]. Use a fixed-size, identity-padded J.
    Never truncate the binding set, including in a mixed batch.
    """

    def compact(h, free, rhs, cov):
        idx = jnp.nonzero(~free, size=capacity, fill_value=len(free))[0]
        valid = idx < len(free)
        cols = jnp.take(cov, idx, axis=1, mode="fill", fill_value=0.0)
        block = jnp.take(cols, idx, axis=0, mode="fill", fill_value=0.0)
        block = 0.5 * (block + block.T) + jnp.diag((~valid).astype(cov.dtype))
        inv = _local("gpu").sweep(block)[0]

        def apply(v):
            u = cov @ jnp.where(free, v, 0)
            selected = jnp.take(u, idx, mode="fill", fill_value=0.0)
            return jnp.where(free, u - cols @ (inv @ selected), 0)

        dx = apply(rhs)
        return dx + apply(_residual(h, dx, rhs, opts))

    def full(h, free, rhs, cov):
        return _restricted(h, free, opts)(rhs)

    @jax.custom_batching.custom_vmap
    def dispatch(h, free, rhs, cov):
        return lax.cond(jnp.sum(~free) <= capacity, compact, full, h, free, rhs, cov)

    @dispatch.def_vmap
    def rule(size, flags, *args):
        axes = tuple(0 if f else None for f in flags)
        fits = jnp.all(jnp.sum(~args[1], axis=-1) <= capacity)
        return (
            lax.cond(fits, jax.vmap(compact, axes), jax.vmap(full, axes), *args),
            True,
        )

    return dispatch


def _polish(a, y, r, h, x, opts, cov=None):
    """Correct the source used in the score derivative, in image coordinates.

    A small primal energy gap may still perturb a mass derivative. Work in
    increments from x to avoid cancellation in b - H x. When a step hits a
    bound, solve again on the new set. Simply clipping it breaks stationarity
    of *other* pixels. Never accept a step that increases the quadratic.
    """
    residual = a.T @ (y - a @ x) - r @ x
    d = jnp.sqrt(jnp.diag(h))
    free = d * x > -residual / d
    tol = 4 * jnp.finfo(x.dtype).eps * jnp.maximum(jnp.max(d * x), 1)

    def step(state):
        it, free, best, gain, _ = state
        drop = jnp.where(free, 0, x)
        rhs = residual + h @ drop
        if cov is not None and opts.backend != "jax" and len(x) >= 512:
            capacity = 224 if len(x) < 1800 else 384
            delta = _correction(opts, capacity)(h, free, rhs, cov)
        else:
            delta = _restricted(h, free, opts)(rhs)
        dx = delta - drop
        candidate = x + dx
        dual = h @ dx - residual
        violation = jnp.where(free, -d * candidate, -dual / d)
        changed = violation > tol
        # Compare energies by a small difference, avoiding subtraction of
        # two fitted scores. A failed correction leaves the original x.
        feasible = jnp.maximum(candidate, 0)
        delta = feasible - x
        improvement = delta @ (residual - 0.5 * (h @ delta))
        use = jnp.isfinite(improvement) & (improvement > gain)
        return (
            it + 1,
            free ^ changed,
            jnp.where(use, feasible, best),
            jnp.where(use, improvement, gain),
            jnp.any(changed),
        )

    def cond(state):
        return (state[0] < 4) & state[-1]

    initial = jnp.int32(0), free, x, jnp.zeros((), x.dtype), jnp.asarray(True)
    return lax.while_loop(cond, step, initial)[2]


def _refine(a, r, t, cuda):
    # Whiten H without subtracting nearly equal entries of A.T A. G is
    # close to the identity, even when the original normal matrix is not.
    at = a @ t
    g = at.T @ at + t.T @ (r @ t)
    g = 0.5 * (g + g.T)
    if cuda:
        inv = _local("gpu").sweep(g)[0]
    else:
        inv = jnp.linalg.inv(g)
    right = t @ inv
    cov = t @ right.T
    return at @ right.T, 0.5 * (cov + cov.T)


@lru_cache(maxsize=2)
def _adaptive(cuda):
    """Avoid an eager vmap of both branches. Only AD pays this cost."""

    def one(a, r, t, flag):
        return lax.cond(
            flag, lambda _: _refine(a, r, t, cuda), lambda _: _direct(a, t, cuda), None
        )

    fn = jax.custom_batching.custom_vmap(one)

    @fn.def_vmap
    def batch(size, flags, *args):
        xs = tuple(
            x if f else jnp.broadcast_to(x, (size,) + x.shape)
            for x, f in zip(args, flags)
        )
        result = lax.cond(
            jnp.any(xs[-1]),
            lambda v: lax.map(lambda row: one(*row), v),
            lambda v: jax.vmap(partial(_direct, cuda=cuda))(v[0], v[2]),
            xs,
        )
        return result, (True, True)

    return fn


@partial(jax.custom_jvp, nondiff_argnums=(4, 5))
def _attach(a, y, r, cache, opts, mode):
    """The primal uses the original summation order saved in cache."""
    return cache[0]


@_attach.defjvp
@jax.default_matmul_precision("highest")
def _attach_jvp(opts, mode, primals, tangents):
    a, y, r, cache = _first_order(primals)
    da, dy, dr, _ = tangents
    value, h, z, factor, tri, valid = cache
    h = 0.5 * (h + h.T)
    r = 0.5 * (r + r.T)
    t = _triangular_inverse(factor, tri, opts)
    cuda = opts.backend != "jax"
    if mode == "auto":
        # Diagonal of the inverse of a unit-diagonal Gram matrix. Large
        # values flag a loss of accuracy in A @ inv(H) by cancellation.
        amplification = jnp.diag(h) * jnp.sum(t * t, axis=1)
        flag = (jnp.mean(amplification) > 64) | (jnp.max(amplification) > 1024)
        grad_a, cov = _adaptive(cuda)(a, r, t, flag)
    elif mode == "refined":
        grad_a, cov = _refine(a, r, t, cuda)
    else:
        grad_a, cov = _direct(a, t, cuda)
    if mode != "envelope":
        z = _polish(a, y, r, h, z, opts, cov)
    resid = y - a @ z
    ga = resid[:, None] * z - grad_a
    gr = -0.5 * (cov + z[:, None] * z)
    guard = jnp.where(valid, jnp.ones((), value.dtype), jnp.nan)
    tangent = jnp.sum(ga * da) + jnp.sum(gr * dr) - jnp.dot(resid, dy)
    return value, guard * tangent


def fit_score(h, b, design, data, noise, w, reg, lam, eps, opts, mode="auto"):
    """Use cached normal terms in the primal and the original design in AD.

    h,b are the normal equations of a=design*w/noise, y=data/noise, with
    prior r=block_diag(lam*reg, eps*I). Their derivatives are accounted for
    exactly once through a,y,r. This is an internal adapter, not a generic
    independent-input score function.
    """
    h, b = _inputs(h, b, opts)
    stop = lax.stop_gradient
    z, chol, info, tri = _raw_solve(stop(h), stop(b), opts, save_inverse=True)
    x = z if w is None else w * z
    n = reg.shape[0]
    prediction = design @ x
    ed = 0.5 * jnp.sum(((data - prediction) / noise) ** 2)
    es = 0.5 * jnp.dot(z[:n], reg.astype(z.dtype) @ z[:n])
    energy = lam * es
    r = lam * reg
    if len(z) > n:
        energy += 0.5 * eps * jnp.sum(x[n:] ** 2)
        r = jax.scipy.linalg.block_diag(r, jnp.eye(len(z) - n, dtype=z.dtype) * eps)
    value = -ed - energy - jnp.sum(jnp.log(jnp.diag(chol)))
    valid = (
        info.converged & jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(prediction))
    )
    a = design / noise[:, None]
    if w is not None:
        a = a * w
    cache = (stop(value), stop(h), z, chol, tri, valid)
    score = _attach(a, data / noise, r, cache, opts, mode)
    return score, valid
