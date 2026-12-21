"""Guarded FP32 log determinant for first-order source grids."""

from math import isqrt

import jax
from jax import lax
import jax.numpy as jnp


def _t(x):
    return jnp.swapaxes(x, -2, -1)


def _original(a):
    sign, value = jnp.linalg.slogdet(a)
    return jnp.where(sign > 0.0, value, -jnp.inf)


def _dense_pair(a):
    """Full gradient including nonsymmetric, off-band perturbations."""
    return _original(a), _t(jnp.linalg.inv(a))


def _sweep(a):
    from TinyLensGpu.utils.fast_nnls.gpu import sweep

    return sweep(a)[:2]


@jax.custom_jvp
def _small_spd(a):
    """Inverse and logdet needed by one FP32 Schur complement."""
    inv, roots = _sweep(0.5 * (a + a.T))
    return inv, 2 * jnp.sum(jnp.log(roots))


@_small_spd.defjvp
def _small_spd_jvp(primals, tangents):
    (a,), (da,) = primals, tangents
    inv, value = _small_spd(a)
    return (inv, value), (-inv @ (0.5 * (da + da.T)) @ inv, jnp.sum(inv * da))


@jax.default_matmul_precision("highest")
def _band_value(a):
    """FP32 cyclic reduction of a fixed block-tridiagonal prior.

    AD of the Schur updates needs only the diagonal and first block off-diagonal
    of the inverse. The grid model's tangents share this block sparsity.
    """
    n = isqrt(a.shape[0])
    grid = a.reshape(n, n, n, n)
    i = jnp.arange(n)
    diag = grid[i, :, i, :]
    edge = 0.5 * (grid[i[:-1], :, i[1:], :] + _t(grid[i[1:], :, i[:-1], :]))
    value = 0.0
    while diag.shape[0] > 1:
        count = diag.shape[0]
        right_count = (count - 1) // 2
        inv, ld = jax.vmap(_small_spd)(diag[1::2])
        value += ld.sum()
        left, right = _t(edge[::2]), edge[1::2]
        zero = jnp.zeros_like(left[:1])
        if count % 2 == 0:
            right = jnp.concatenate([right, zero], axis=0)
        rhs = jnp.concatenate([left, right], axis=-1)
        update = _t(rhs) @ (inv @ rhs)
        ll, rr = update[:, :n, :n], update[:right_count, n:, n:]
        if count % 2:
            ll = jnp.concatenate([ll, zero], axis=0)
        diag = diag[::2] - ll - jnp.concatenate([zero, rr], axis=0)
        edge = -update[:right_count, :n, n:]
    return value + _small_spd(diag[0])[1]


def _band_candidate(a, differentiated):
    n = isqrt(a.shape[0])
    i = jnp.arange(n)
    bands = jnp.abs(i[:, None] - i[None, :]) <= 1
    fits = jnp.all(bands[:, None, :, None] | (a.reshape(n, n, n, n) == 0))
    if differentiated:
        value, grad = jax.value_and_grad(_band_value)(a)
        result = (value, grad)
    else:
        value = result = _band_value(a)
    return result, fits & jnp.all(a == a.T) & jnp.isfinite(value)


def _band_dispatch(differentiated):
    fallback = _dense_pair if differentiated else _original

    @jax.custom_batching.custom_vmap
    def run(a):
        result, good = _band_candidate(a, differentiated)
        return lax.cond(good, lambda _: result, fallback, a)

    @run.def_vmap
    def rule(size, flags, a):
        if not flags[0]:
            result = run(a)
            return result, jax.tree.map(lambda _: False, result)
        result, good = jax.vmap(lambda mat: _band_candidate(mat, differentiated))(a)
        out = lax.cond(jnp.all(good), lambda _: result, fallback, a)
        return out, jax.tree.map(lambda _: True, out)

    return run


_band_score = _band_dispatch(False)
_band_pair = _band_dispatch(True)


@jax.custom_jvp
def _first_order_score(a):
    """Restricted to the dense grid model's first-order precision family."""
    return _band_score(a)


@_first_order_score.defjvp
def _first_order_jvp(primals, tangents):
    (a,), (da,) = primals, tangents
    value, gradient = _band_pair(a)
    return value, jnp.sum(gradient * da)


def first_order_prior32(a, *, opts=None):
    """Logdet on square grids with fixed block-tridiagonal structure.

    For the first-order source family only. For independent perturbations of
    all entries, including off-band entries, use the dense determinant.
    """
    n = isqrt(a.shape[0])
    if opts is not None and opts.backend == "jax":
        return _original(a)
    if n < 2 or n * n != a.shape[0] or a.dtype != jnp.float32:
        return _original(a)
    return _first_order_score(a)
