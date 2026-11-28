"""Order-matched block factorizations for 2D Probing-SLQ log-determinants.

Provides Parallel Cyclic Reduction (CR) Cholesky factorizations for first- and
second-order finite-difference preconditioners ``D + lambda * R``, plus
square-root Block-QR (BQR) fallback factorizations for second-order systems.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array, lax

from TinyLensGpu.utils.gmg_preconditioner import (
    _geom_mean2,
    _geom_mean3,
    _make_1d_reg_factor_f64,
)


def _cr_permutation(n_blocks: int, block_dim: int) -> np.ndarray:
    """Static permutation from natural flat order to Cyclic Reduction output order."""
    idx = np.arange(n_blocks * block_dim, dtype=np.int32).reshape(n_blocks, block_dim)
    parts = []
    cur = idx
    while cur.shape[0] > 1:
        parts.append(cur[1::2].ravel())
        cur = cur[0::2]
    parts.append(cur.ravel())
    return np.concatenate(parts, axis=0)


def _unit_uniform_prior_stats(n: int, reg_type: str) -> tuple[float, float]:
    """Log determinant and smallest eigenvalue of the unit-spacing uniform prior."""
    if reg_type == "zero-order":
        return 0.0, 1.0
    L = _make_1d_reg_factor_f64(n, reg_type)
    T = L.T @ L
    eigs = np.linalg.eigvalsh(0.5 * (T + T.T))
    logdet = np.sum(np.log(np.maximum(eigs[:, None] + eigs[None, :], 1e-300)))
    return float(logdet), float(2.0 * eigs[0])


def _matched_pivot_logdet_ratio(
    post_diag: Array,
    prior_diag: Array,
    mask: Array | None = None,
) -> Array:
    """Compute ``2 * sum(log(post_diag / prior_diag))`` without cancellation or overflow."""
    dtype = post_diag.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    if mask is None:
        safe_post = post_diag
        safe_prior = prior_diag
        near = (safe_post <= 2.0 * safe_prior) & (safe_post >= 0.5 * safe_prior)
        rel = jnp.where(near, safe_post - safe_prior, zero) / jnp.where(near, safe_prior, one)
        terms = jnp.where(near, jnp.log1p(rel), jnp.log(safe_post) - jnp.log(safe_prior))
        return 2.0 * jnp.sum(terms)

    safe_post = jnp.where(mask, post_diag, one)
    safe_prior = jnp.where(mask, prior_diag, one)
    near = mask & (safe_post <= 2.0 * safe_prior) & (safe_post >= 0.5 * safe_prior)
    rel = jnp.where(near, safe_post - safe_prior, zero) / jnp.where(near, safe_prior, one)
    log_diff = jnp.where(near, jnp.log1p(rel), jnp.log(safe_post) - jnp.log(safe_prior))
    return 2.0 * jnp.sum(jnp.where(mask, log_diff, zero))


def build_block_tridiag_1st_order(
    d_2d: Array,
    lam: Array,
    span: Array,
    scale_2d: Array | None = None,
) -> tuple[Array, Array]:
    """Build block-tridiagonal ``(A_blocks, B_blocks)`` for 1st-order ``D + lam * R``."""
    n = d_2d.shape[0]
    dtype = d_2d.dtype
    lam_sf = lam * (((n - 1) / span) ** 2)
    if scale_2d is None:
        w_x = jnp.ones((n, n - 1), dtype=dtype)
        w_y = jnp.ones((n - 1, n), dtype=dtype)
    else:
        w_x = _geom_mean2(scale_2d[:, :-1], scale_2d[:, 1:])
        w_y = _geom_mean2(scale_2d[:-1, :], scale_2d[1:, :])

    dx = jnp.pad(w_x, ((0, 0), (0, 1))) + jnp.pad(w_x, ((0, 0), (1, 0)))
    dx = dx.at[:, -1].add(1.0)
    dy = jnp.pad(w_y, ((0, 1), (0, 0))) + jnp.pad(w_y, ((1, 0), (0, 0)))
    dy = dy.at[-1, :].add(1.0)
    diag_rows = d_2d + lam_sf * (dx + dy)
    off_x = -lam_sf * w_x
    b_diag = -lam_sf * w_y

    idx_d = jnp.arange(n)
    idx_o = jnp.arange(n - 1)
    A_blocks = jnp.zeros((n, n, n), dtype=dtype)
    A_blocks = A_blocks.at[:, idx_d, idx_d].set(diag_rows)
    A_blocks = A_blocks.at[:, idx_o, idx_o + 1].set(off_x)
    A_blocks = A_blocks.at[:, idx_o + 1, idx_o].set(off_x)
    B_blocks = jax.vmap(jnp.diag)(b_diag)
    return A_blocks, B_blocks


def build_block_tridiag_2nd_order(
    d_2d: Array,
    lam: Array,
    span: Array,
    scale_2d: Array | None = None,
) -> tuple[Array, Array, int]:
    """Build row-paired block-tridiagonal ``(A_blocks, B_blocks, pad)`` for 2nd-order ``D + lam * R``.

    Grouping consecutive rows ``(2k, 2k + 1)`` turns the block-pentadiagonal
    second-order system into an exact block-tridiagonal matrix with
    ``ceil(n / 2)`` blocks of size ``(2n, 2n)``. Odd ``n`` appends one
    decoupled identity row whose ``log|I| = 0``.
    """
    n = d_2d.shape[0]
    dtype = d_2d.dtype
    lam_sf = lam * (((n - 1) / span) ** 4)
    pad = n % 2
    n_pad = n + pad
    n_pairs = n_pad // 2
    m = 2 * n

    if scale_2d is None:
        w_x2 = jnp.ones((n, n - 2), dtype=dtype)
        w_y2 = jnp.ones((n - 2, n), dtype=dtype)
        w_xn = jnp.ones((n,), dtype=dtype)
        w_yn = jnp.ones((n,), dtype=dtype)
    else:
        w_x2 = _geom_mean3(scale_2d[:, :-2], scale_2d[:, 1:-1], scale_2d[:, 2:])
        w_y2 = _geom_mean3(scale_2d[:-2, :], scale_2d[1:-1, :], scale_2d[2:, :])
        w_xn = _geom_mean2(scale_2d[:, -2], scale_2d[:, -1])
        w_yn = _geom_mean2(scale_2d[-2, :], scale_2d[-1, :])

    v0 = jnp.zeros((n, n), dtype=dtype)
    v1 = jnp.zeros((n - 1, n), dtype=dtype)
    v2 = jnp.zeros((n - 2, n), dtype=dtype)
    v0 = v0.at[:-2].add(w_y2).at[1:-1].add(4.0 * w_y2).at[2:].add(w_y2)
    v1 = v1.at[:-1].add(-2.0 * w_y2).at[1:].add(-2.0 * w_y2)
    v2 = v2 + w_y2
    v0 = v0.at[n - 2].add(w_yn).at[n - 1].add(w_yn + 1.0)
    v1 = v1.at[n - 2].add(-w_yn)
    v0, v1, v2 = lam_sf * v0, lam_sf * v1, lam_sf * v2

    H = jnp.zeros((n, n, n), dtype=dtype)
    ix0 = jnp.arange(n - 2)
    ix1 = jnp.arange(n - 1)
    ixd = jnp.arange(n)
    h0 = jnp.zeros((n, n), dtype=dtype)
    h0 = h0.at[:, :-2].add(w_x2).at[:, 1:-1].add(4.0 * w_x2).at[:, 2:].add(w_x2)
    h0 = h0.at[:, n - 2].add(w_xn).at[:, n - 1].add(w_xn + 1.0)
    h1 = jnp.zeros((n, n - 1), dtype=dtype)
    h1 = h1.at[:, :-1].add(-2.0 * w_x2).at[:, 1:].add(-2.0 * w_x2)
    h1 = h1.at[:, n - 2].add(-w_xn)
    h2 = w_x2
    H = H.at[:, ixd, ixd].set(d_2d + lam_sf * h0 + v0)
    H = H.at[:, ix1, ix1 + 1].set(lam_sf * h1).at[:, ix1 + 1, ix1].set(lam_sf * h1)
    H = H.at[:, ix0, ix0 + 2].set(lam_sf * h2).at[:, ix0 + 2, ix0].set(lam_sf * h2)

    if pad:
        H = jnp.concatenate([H, jnp.eye(n, dtype=dtype)[None, :, :]], axis=0)
        v1 = jnp.concatenate([v1, jnp.zeros((1, n), dtype=dtype)], axis=0)
        v2 = jnp.concatenate([v2, jnp.zeros((1, n), dtype=dtype)], axis=0)

    A_p = jnp.zeros((n_pairs, m, m), dtype=dtype)
    A_p = A_p.at[:, :n, :n].set(H[0::2])
    A_p = A_p.at[:, n:, n:].set(H[1::2])
    A_p = A_p.at[:, n + ixd, ixd].set(v1[0::2])
    A_p = A_p.at[:, ixd, n + ixd].set(v1[0::2])

    B_p = jnp.zeros((n_pairs - 1, m, m), dtype=dtype)
    B_p = B_p.at[:, ixd, ixd].set(v2[0::2][: n_pairs - 1])
    B_p = B_p.at[:, ixd, n + ixd].set(v1[1::2][: n_pairs - 1])
    B_p = B_p.at[:, n + ixd, n + ixd].set(v2[1::2][: n_pairs - 1])
    return A_p, B_p, pad


def _cholesky_with_f32_fallback_impl(
    A_blocks: Array, eye_m: Array,
) -> tuple[Array, Array]:
    """Compute batched Cholesky and per-block discrete fallback jitter tier."""
    dtype = A_blocks.dtype
    L0 = jnp.linalg.cholesky(A_blocks)
    c0 = jnp.zeros(A_blocks.shape[:-2], dtype=dtype)
    if dtype == jnp.float64:
        return L0, c0

    def _stabilize(M: Array) -> tuple[Array, Array]:
        diag = jnp.diagonal(M, axis1=-2, axis2=-1)
        scale = jnp.maximum(
            jnp.mean(jnp.abs(diag), axis=-1), jnp.asarray(1.0, dtype=dtype),
        )
        c1 = jnp.full_like(scale, 1e-5)
        c2 = jnp.full_like(scale, 1e-3)
        c3 = jnp.full_like(scale, 1e-1)
        L1 = jnp.linalg.cholesky(M + (c1 * scale)[:, None, None] * eye_m[None, :, :])
        L2 = jnp.linalg.cholesky(M + (c2 * scale)[:, None, None] * eye_m[None, :, :])
        L3 = jnp.linalg.cholesky(M + (c3 * scale)[:, None, None] * eye_m[None, :, :])
        ok0 = jnp.all(jnp.isfinite(L0), axis=(-2, -1))
        ok1 = jnp.all(jnp.isfinite(L1), axis=(-2, -1))
        ok2 = jnp.all(jnp.isfinite(L2), axis=(-2, -1))
        L = jnp.where(
            ok0[:, None, None],
            L0,
            jnp.where(
                ok1[:, None, None], L1, jnp.where(ok2[:, None, None], L2, L3),
            ),
        )
        coeff = jnp.where(ok0, c0, jnp.where(ok1, c1, jnp.where(ok2, c2, c3)))
        return L, coeff

    return lax.cond(
        jnp.all(jnp.isfinite(L0)),
        lambda _: (L0, c0),
        _stabilize,
        A_blocks,
    )


@jax.custom_vjp
def _cholesky_with_f32_fallback(A_blocks: Array, eye_m: Array) -> Array:
    """Cholesky factor for a batch ``(K, m, m)`` with float32 roundoff fallback.

    Well-conditioned inputs run ``cholesky`` once with zero perturbation. When
    float32 Schur-complement roundoff produces a non-finite factor, a minimal
    per-block discrete jitter tier is selected; reverse-mode differentiation
    freezes only the discrete tier while differentiating the continuous shift
    ``coeff * scale(A)`` through the successful SPD factorization.
    """
    L, _ = _cholesky_with_f32_fallback_impl(A_blocks, eye_m)
    return L


def _cholesky_with_f32_fallback_fwd(A_blocks: Array, eye_m: Array):
    L, coeff = _cholesky_with_f32_fallback_impl(A_blocks, eye_m)
    return L, (A_blocks, lax.stop_gradient(coeff), eye_m)


def _cholesky_with_f32_fallback_bwd(res, g_L):
    A_blocks, coeff, eye_m = res
    dtype = A_blocks.dtype

    def _chol_shifted(M: Array) -> Array:
        diag = jnp.diagonal(M, axis1=-2, axis2=-1)
        scale = jnp.maximum(
            jnp.mean(jnp.abs(diag), axis=-1), jnp.asarray(1.0, dtype=dtype),
        )
        jitter = coeff * scale
        return jnp.linalg.cholesky(M + jitter[:, None, None] * eye_m[None, :, :])

    _, vjp_fn = jax.vjp(_chol_shifted, A_blocks)
    (g_A,) = vjp_fn(g_L)
    return g_A, jnp.zeros_like(eye_m)


_cholesky_with_f32_fallback.defvjp(
    _cholesky_with_f32_fallback_fwd, _cholesky_with_f32_fallback_bwd,
)


@jax.custom_vjp
def _compress_row_sqrt(d_row: Array, lx_row: Array) -> Array:
    """Upper-triangular ``R`` with ``R^T R = diag(max(d_row, 0)) + lx_row^T lx_row``.

    Avoids ``1 / sqrt(0)`` NaN gradients when ``d_row`` contains exact zeros by
    differentiating the smooth Cholesky identity ``R^T R = diag(d) + L^T L``.
    """
    sd = jnp.sqrt(jnp.maximum(d_row, jnp.asarray(0.0, dtype=d_row.dtype)))
    _, R = jnp.linalg.qr(
        jnp.concatenate([jnp.diag(sd), lx_row], axis=0), mode="reduced",
    )
    return R


def _compress_row_sqrt_fwd(d_row: Array, lx_row: Array):
    R = _compress_row_sqrt(d_row, lx_row)
    return R, (R, lx_row)


def _compress_row_sqrt_bwd(res, g_R):
    R, lx_row = res
    M = jnp.matmul(g_R, R.T, precision="highest")
    tri = jnp.triu(M, k=1) + 0.5 * jnp.diag(jnp.diag(M))
    phi = 0.5 * (tri + tri.T)
    Y = jsl.solve_triangular(R, phi, lower=False)
    G_A = jsl.solve_triangular(R, Y.T, lower=False)
    G_A = 0.5 * (G_A + G_A.T)
    g_d = jnp.diag(G_A)
    g_lx = 2.0 * jnp.matmul(lx_row, G_A, precision="highest")
    return g_d, g_lx


_compress_row_sqrt.defvjp(_compress_row_sqrt_fwd, _compress_row_sqrt_bwd)


def _factor_2nd_order_bqr(d_hat: Array, scale_2d: Array | None):
    """Block-upper-bidiagonal square root of the dimensionless prior plus data diagonal."""
    n = d_hat.shape[0]
    dtype = d_hat.dtype
    m = 2 * n

    if scale_2d is None:
        wx2 = jnp.ones((n, n - 2), dtype=dtype)
        wxn = jnp.ones((n,), dtype=dtype)
        wy2 = jnp.ones((n - 2, n), dtype=dtype)
        wyn = jnp.ones((n,), dtype=dtype)
    else:
        wx2 = jnp.sqrt(_geom_mean3(scale_2d[:, :-2], scale_2d[:, 1:-1], scale_2d[:, 2:]))
        wxn = jnp.sqrt(_geom_mean2(scale_2d[:, -2], scale_2d[:, -1]))
        wy2 = jnp.sqrt(_geom_mean3(scale_2d[:-2, :], scale_2d[1:-1, :], scale_2d[2:, :]))
        wyn = jnp.sqrt(_geom_mean2(scale_2d[-2, :], scale_2d[-1, :]))

    ix0 = jnp.arange(n - 2)
    Lx = jnp.zeros((n, n, n), dtype=dtype)
    Lx = Lx.at[:, ix0, ix0].set(wx2)
    Lx = Lx.at[:, ix0, ix0 + 1].set(-2.0 * wx2)
    Lx = Lx.at[:, ix0, ix0 + 2].set(wx2)
    Lx = Lx.at[:, n - 2, n - 2].set(-wxn).at[:, n - 2, n - 1].set(wxn)
    Lx = Lx.at[:, n - 1, n - 1].set(1.0)
    Lx_hat = jax.vmap(_compress_row_sqrt)(d_hat, Lx)

    c0 = jnp.zeros((n, n), dtype=dtype)
    c1 = jnp.zeros((n, n), dtype=dtype)
    c2 = jnp.zeros((n, n), dtype=dtype)
    c0 = c0.at[: n - 2].set(wy2).at[n - 2].set(-wyn).at[n - 1].set(1.0)
    c1 = c1.at[: n - 2].set(-2.0 * wy2).at[n - 2].set(wyn)
    c2 = c2.at[: n - 2].set(wy2)

    n_even_pairs = n // 2
    ixd = jnp.arange(n)
    H = jnp.zeros((n_even_pairs, m, m), dtype=dtype)
    H = H.at[:, :n, :n].set(Lx_hat[0 : 2 * n_even_pairs : 2])
    H = H.at[:, n:, n:].set(Lx_hat[1 : 2 * n_even_pairs : 2])

    C = jnp.zeros((n_even_pairs, m, m), dtype=dtype)
    D = jnp.zeros((n_even_pairs, m, m), dtype=dtype)
    C = C.at[:, ixd, ixd].set(c0[0 : 2 * n_even_pairs : 2])
    C = C.at[:, ixd, n + ixd].set(c1[0 : 2 * n_even_pairs : 2])
    D = D.at[:, ixd, ixd].set(c2[0 : 2 * n_even_pairs : 2])
    C = C.at[:, n + ixd, n + ixd].set(c0[1 : 2 * n_even_pairs : 2])
    D = D.at[:, n + ixd, ixd].set(c1[1 : 2 * n_even_pairs : 2])
    D = D.at[:, n + ixd, n + ixd].set(c2[1 : 2 * n_even_pairs : 2])

    zero_m = jnp.zeros((m, m), dtype=dtype)

    def step(R_carry, inp):
        Hk, Ck, Dk = inp
        M = jnp.concatenate(
            [
                jnp.concatenate([R_carry, zero_m], axis=1),
                jnp.concatenate([Hk, zero_m], axis=1),
                jnp.concatenate([Ck, Dk], axis=1),
            ],
            axis=0,
        )
        _, R = jnp.linalg.qr(M, mode="reduced")
        return R[m:, m:], (R[:m, :m], R[:m, m:])

    R_carry, (R_diag_mid, R_off) = lax.scan(step, zero_m, (H[:-1], C[:-1], D[:-1]))
    if n % 2 == 0:
        M_last = jnp.concatenate([R_carry, H[-1], C[-1]], axis=0)
        _, R_fin = jnp.linalg.qr(M_last, mode="reduced")
        R_diag = jnp.concatenate([R_diag_mid, R_fin[None, :, :]], axis=0)
        tail = None
    else:
        # A slim forward block avoids rank-deficient padding in the last QR.
        zero_mn = jnp.zeros((m, n), dtype=dtype)
        D_pen = jnp.zeros((m, n), dtype=dtype)
        D_pen = D_pen.at[ixd, ixd].set(c2[n - 3])
        D_pen = D_pen.at[n + ixd, ixd].set(c1[n - 2])
        M_pen = jnp.concatenate(
            [
                jnp.concatenate([R_carry, zero_mn], axis=1),
                jnp.concatenate([H[-1], zero_mn], axis=1),
                jnp.concatenate([C[-1], D_pen], axis=1),
            ],
            axis=0,
        )
        _, R_pen = jnp.linalg.qr(M_pen, mode="reduced")
        R_diag = jnp.concatenate([R_diag_mid, R_pen[:m, :m][None, :, :]], axis=0)
        R_off_tail = R_pen[:m, m:]
        R_last_n = R_pen[m:, m:]
        M_last = jnp.concatenate([R_last_n, Lx_hat[-1], jnp.diag(c0[-1])], axis=0)
        _, R_fin = jnp.linalg.qr(M_last, mode="reduced")
        tail = (R_fin, R_off_tail)
    return R_diag, R_off, tail


def _bqr_diagonal(factor) -> Array:
    blocks, _, tail = factor
    diagonal = jnp.diagonal(blocks, axis1=-2, axis2=-1).ravel()
    if tail is not None:
        diagonal = jnp.concatenate([diagonal, jnp.diag(tail[0])])
    return jnp.abs(diagonal)


def _bqr_inverse(factor, inv_fac):
    blocks, off, tail = factor

    def invert(block):
        identity = jnp.eye(block.shape[0], dtype=block.dtype)
        return jsl.solve_triangular(block, identity, lower=False)

    diagonal_inv = jax.vmap(invert)(blocks)
    if tail is not None:
        tail = (invert(tail[0]), tail[1])
    return diagonal_inv, off, tail, inv_fac


def apply_bqr_rtinv(factors, v_flat: Array) -> Array:
    """Solve ``R_P^T y = v`` (i.e. ``L_P^{-1} v``) from Square-Root Block-QR."""
    R_diag_inv, R_off, tail, inv_fac = factors
    n_pairs, m, _ = R_diag_inv.shape
    pair_size = n_pairs * m
    V_pairs = v_flat[:pair_size].reshape(n_pairs, m) * inv_fac
    y0 = jnp.matmul(R_diag_inv[0].T, V_pairs[0], precision="highest")

    def fwd(y_prev, inp):
        Ri, Ro, vk = inp
        rhs = vk - jnp.matmul(Ro.T, y_prev, precision="highest")
        yk = jnp.matmul(Ri.T, rhs, precision="highest")
        return yk, yk

    _, ys = lax.scan(fwd, y0, (R_diag_inv[1:], R_off, V_pairs[1:]))
    Y_pairs = jnp.concatenate([y0[None, :], ys], axis=0)
    if tail is None:
        return Y_pairs.ravel()
    R_fin_inv, R_off_tail = tail
    v_tail = v_flat[pair_size:] * inv_fac
    rhs_tail = v_tail - jnp.matmul(R_off_tail.T, Y_pairs[-1], precision="highest")
    y_tail = jnp.matmul(R_fin_inv.T, rhs_tail, precision="highest")
    return jnp.concatenate([Y_pairs.ravel(), y_tail], axis=0)


def apply_bqr_rinv(factors, y_flat: Array) -> Array:
    """Solve ``R_P x = y`` (i.e. ``L_P^{-T} y``) from Square-Root Block-QR."""
    R_diag_inv, R_off, tail, inv_fac = factors
    n_pairs, m, _ = R_diag_inv.shape
    pair_size = n_pairs * m
    Y_pairs = y_flat[:pair_size].reshape(n_pairs, m) * inv_fac
    if tail is None:
        rhs_last = Y_pairs[-1]
        x_tail = None
    else:
        R_fin_inv, R_off_tail = tail
        y_tail = y_flat[pair_size:] * inv_fac
        x_tail = jnp.matmul(R_fin_inv, y_tail, precision="highest")
        rhs_last = Y_pairs[-1] - jnp.matmul(R_off_tail, x_tail, precision="highest")

    x_last = jnp.matmul(R_diag_inv[-1], rhs_last, precision="highest")

    def bwd(x_next, inp):
        Ri, Ro, yk = inp
        rhs = yk - jnp.matmul(Ro, x_next, precision="highest")
        xk = jnp.matmul(Ri, rhs, precision="highest")
        return xk, xk

    _, xs = lax.scan(bwd, x_last, (R_diag_inv[:-1], R_off, Y_pairs[:-1]), reverse=True)
    X_pairs = jnp.concatenate([xs, x_last[None, :]], axis=0)
    if x_tail is None:
        return X_pairs.ravel()
    return jnp.concatenate([X_pairs.ravel(), x_tail], axis=0)


def _factor_cr(A_blocks: Array, B_blocks: Array, *, allow_jitter: bool = True):
    """Return the cyclic reduction factors and pivots in elimination order."""
    dtype = A_blocks.dtype
    m = A_blocks.shape[1]
    eye_m = jnp.eye(m, dtype=dtype)

    diag_mean = jnp.mean(jnp.diagonal(A_blocks, axis1=-2, axis2=-1))
    scale = jnp.where(
        jnp.isfinite(diag_mean) & (diag_mean > 0.0),
        jnp.maximum(diag_mean, jnp.asarray(1e-30, dtype=dtype)),
        jnp.asarray(1.0, dtype=dtype),
    )
    inv_scale = 1.0 / scale
    A = A_blocks * inv_scale
    B = B_blocks * inv_scale

    levels = []
    diagonals = []

    while A.shape[0] > 1:
        N = A.shape[0]
        n_odd = N // 2
        n_even = (N + 1) // 2
        A_odd = A[1::2]
        A_even = A[0::2]

        if allow_jitter and dtype != jnp.float64:
            L_odd = _cholesky_with_f32_fallback(A_odd, eye_m)
        else:
            L_odd = jnp.linalg.cholesky(A_odd)
        L_odd_inv = jax.vmap(lambda L: jsl.solve_triangular(L, eye_m, lower=True))(L_odd)
        diagonals.append(jnp.diagonal(L_odd, axis1=-2, axis2=-1).ravel())

        B_left = B[0::2]
        W_left = jnp.einsum("bij,bjk->bik", L_odd_inv, B_left, precision="highest")
        A_even_new = A_even.at[:n_odd].add(
            -jnp.einsum("bji,bjk->bik", W_left, W_left, precision="highest")
        )

        n_right = n_even - 1
        if n_right > 0:
            B_right = B[1::2]
            W_right = jnp.einsum(
                "bij,bkj->bik", B_right, L_odd_inv[:n_right], precision="highest"
            )
            A_even_new = A_even_new.at[1:].add(
                -jnp.einsum("bij,bkj->bik", W_right, W_right, precision="highest")
            )
            B_new = -jnp.einsum(
                "bij,bjk->bik", W_right, W_left[:n_right], precision="highest"
            )
        else:
            W_right = None
            B_new = jnp.zeros((0, m, m), dtype=dtype)

        A_even_new = 0.5 * (A_even_new + jnp.swapaxes(A_even_new, -1, -2))
        levels.append((L_odd_inv, W_left, W_right))
        A, B = A_even_new, B_new

    L_last = (
        _cholesky_with_f32_fallback(A, eye_m) if allow_jitter and dtype != jnp.float64
        else jnp.linalg.cholesky(A)
    )[0]
    L_last_inv = jsl.solve_triangular(L_last, eye_m, lower=True)
    diagonals.append(jnp.diag(L_last))

    # Undo global scalar normalization: P = scale * P_hat.
    sqrt_scale = jnp.sqrt(scale)
    inv_sqrt_scale = lax.rsqrt(scale)
    scaled_levels = tuple(
        (
            L_odd_inv * inv_sqrt_scale,
            W_left * sqrt_scale,
            None if W_right is None else W_right * sqrt_scale,
        )
        for L_odd_inv, W_left, W_right in levels
    )
    L_last_inv = L_last_inv * inv_sqrt_scale
    return scaled_levels, L_last_inv, sqrt_scale * jnp.concatenate(diagonals)


def _factor_first_order_cr(d_hat: Array, scale_2d: Array | None):
    one = jnp.ones((), dtype=d_hat.dtype)
    unit_span = jnp.asarray(d_hat.shape[0] - 1, dtype=d_hat.dtype)
    return _factor_cr(*build_block_tridiag_1st_order(d_hat, one, unit_span, scale_2d))


def _try_second_order_cr(d_hat: Array, scale_2d: Array | None):
    one = jnp.ones((), dtype=d_hat.dtype)
    span = jnp.asarray(d_hat.shape[0] - 1, dtype=d_hat.dtype)
    a, b, _ = build_block_tridiag_2nd_order(d_hat, one, span, scale_2d)
    return _factor_cr(a, b, allow_jitter=False)


def _second_order_unit_diag(d_hat: Array, scale_2d: Array | None) -> Array:
    """Row-paired diagonal blocks ``(n_pairs, 2n)`` of unit-spacing 2nd-order ``D + R``."""
    n = d_hat.shape[0]
    dtype = d_hat.dtype
    if scale_2d is None:
        w_x2 = jnp.ones((n, n - 2), dtype=dtype)
        w_y2 = jnp.ones((n - 2, n), dtype=dtype)
        w_xn = jnp.ones((n,), dtype=dtype)
        w_yn = jnp.ones((n,), dtype=dtype)
    else:
        w_x2 = _geom_mean3(scale_2d[:, :-2], scale_2d[:, 1:-1], scale_2d[:, 2:])
        w_y2 = _geom_mean3(scale_2d[:-2, :], scale_2d[1:-1, :], scale_2d[2:, :])
        w_xn = _geom_mean2(scale_2d[:, -2], scale_2d[:, -1])
        w_yn = _geom_mean2(scale_2d[-2, :], scale_2d[-1, :])

    v0 = jnp.zeros((n, n), dtype=dtype)
    v0 = v0.at[:-2].add(w_y2).at[1:-1].add(4.0 * w_y2).at[2:].add(w_y2)
    v0 = v0.at[n - 2].add(w_yn).at[n - 1].add(w_yn + 1.0)

    h0 = jnp.zeros((n, n), dtype=dtype)
    h0 = h0.at[:, :-2].add(w_x2).at[:, 1:-1].add(4.0 * w_x2).at[:, 2:].add(w_x2)
    h0 = h0.at[:, n - 2].add(w_xn).at[:, n - 1].add(w_xn + 1.0)

    diag_2d = jnp.maximum(d_hat + h0 + v0, jnp.asarray(0.0, dtype=dtype))
    if n % 2:
        diag_2d = jnp.concatenate([diag_2d, jnp.ones((1, n), dtype=dtype)], axis=0)
    return diag_2d.reshape((n + 1) // 2, 2 * n)


def _cr_conditioning_err_estimate(levels, last_inv: Array, diag_blocks: Array) -> Array:
    """Diagonally equilibrated backward-error estimate ``eps * (tr(P^{-1} D) - N)`` for CR."""
    dtype = last_inv.dtype
    d_cur = diag_blocks
    cond_trace = jnp.asarray(0.0, dtype=dtype)
    for L_odd_inv, _, _ in levels:
        d_odd = d_cur[1::2]
        d_cur = d_cur[0::2]
        cond_trace = cond_trace + jnp.sum((L_odd_inv * L_odd_inv) * d_odd[:, None, :])
    cond_trace = cond_trace + jnp.sum((last_inv * last_inv) * d_cur[0][None, :])
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    n_total = jnp.asarray(diag_blocks.size, dtype=dtype)
    return eps * jnp.maximum(cond_trace - n_total, jnp.asarray(0.0, dtype=dtype))


def _cr_factor_zeros(n: int, dtype):
    """Zero-filled CR factor pytree matching ``_try_second_order_cr`` for grid ``n``."""
    n_pairs = (n + 1) // 2
    m = 2 * n
    levels = []
    cur = n_pairs
    while cur > 1:
        n_odd = cur // 2
        n_even = (cur + 1) // 2
        n_right = n_even - 1
        L_odd_inv = jnp.zeros((n_odd, m, m), dtype=dtype)
        W_left = jnp.zeros((n_odd, m, m), dtype=dtype)
        W_right = jnp.zeros((n_right, m, m), dtype=dtype) if n_right > 0 else None
        levels.append((L_odd_inv, W_left, W_right))
        cur = n_even
    L_last_inv = jnp.zeros((m, m), dtype=dtype)
    diagonal = jnp.zeros((n_pairs * m,), dtype=dtype)
    return tuple(levels), L_last_inv, diagonal


def apply_cr_linv(levels, L_last_inv: Array, v_flat: Array) -> Array:
    """Apply ``L_P^{-1}`` in Cyclic Reduction permuted output order."""
    m = L_last_inv.shape[0]
    v = v_flat.reshape(-1, m)
    ys = []
    for L_odd_inv, W_left, W_right in levels:
        v_odd = v[1::2]
        v_even = v[0::2]
        n_odd = v_odd.shape[0]
        y_odd = jnp.einsum("bij,bj->bi", L_odd_inv, v_odd, precision="highest")
        ys.append(y_odd)
        v_even = v_even.at[:n_odd].add(
            -jnp.einsum("bji,bj->bi", W_left, y_odd, precision="highest")
        )
        if W_right is not None:
            n_right = W_right.shape[0]
            v_even = v_even.at[1:].add(
                -jnp.einsum("bij,bj->bi", W_right, y_odd[:n_right], precision="highest")
            )
        v = v_even
    y_last = L_last_inv @ v[0]
    return jnp.concatenate([y.ravel() for y in ys] + [y_last.ravel()], axis=0)


def apply_cr_linvT(levels, L_last_inv: Array, y_perm_flat: Array) -> Array:
    """Apply ``L_P^{-T}`` from Cyclic Reduction permuted order back to natural order."""
    m = L_last_inv.shape[0]
    offsets = []
    pos = 0
    for L_odd_inv, _, _ in levels:
        n_odd = L_odd_inv.shape[0]
        sz = n_odd * m
        offsets.append((pos, pos + sz, n_odd))
        pos += sz
    y_last = y_perm_flat[pos:].reshape(m)
    x = (L_last_inv.T @ y_last)[None, :]

    for (L_odd_inv, W_left, W_right), (s0, s1, n_odd) in zip(
        reversed(levels), reversed(offsets)
    ):
        y_odd = y_perm_flat[s0:s1].reshape(n_odd, m)
        rhs_odd = y_odd - jnp.einsum(
            "bij,bj->bi", W_left, x[:n_odd], precision="highest"
        )
        if W_right is not None:
            n_right = W_right.shape[0]
            rhs_odd = rhs_odd.at[:n_right].add(
                -jnp.einsum("bji,bj->bi", W_right, x[1:], precision="highest")
            )
        x_odd = jnp.einsum("bji,bj->bi", L_odd_inv, rhs_odd, precision="highest")
        n_total = x.shape[0] + n_odd
        x_full = jnp.zeros((n_total, m), dtype=y_perm_flat.dtype)
        x_full = x_full.at[0::2].set(x)
        x_full = x_full.at[1::2].set(x_odd)
        x = x_full
    return x.ravel()
