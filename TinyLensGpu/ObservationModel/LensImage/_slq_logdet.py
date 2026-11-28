"""2D Signed-Probing SLQ source log-determinant with order-matched factoring.

Computes the operator source log-determinant ratio ``log|A_s| - log|lambda R|``
using the exact identity::

    log|A_s| - log|lambda R| = (log|P| - log|lambda R|) + tr(log(L_P^{-1} A_s L_P^{-T}))

where ``P = D_lfull + lambda * R`` dominates ``A_s`` in Loewner order via the
Cauchy-Schwarz lumped data diagonal ``D_lfull``.

- For tiny grids (``n <= 6``), the exact ratio is computed with the matrix
  determinant lemma: a QR factor of the rectangular prior square root whitens
  the noise-weighted design, and the log-determinant is the sum of
  ``log1p`` of squared singular values, so no Gram matrix is formed and no
  tiny prior curvature is lost to roundoff.
- For ``zero-order``, ``P`` is diagonal and the residual trace-log is computed
  via unsquared Golub-Kahan bidiagonalization on
  ``G = [Sigma^{-1/2} S P^{-1/2}; (lambda R)^{1/2} P^{-1/2}]`` so small
  nullspace eigenvalues (down to ``lambda / D_lfull << eps_f32``) stay well
  above Float32 machine precision.
- For ``first-order`` and ``second-order``, odd-even Parallel Cyclic
  Reduction factors ``P`` in ``O(log n)`` elimination levels. Second order
  pairs adjacent rows and uses square-root Block-QR if Cholesky fails or
  matched pivots are needed to resolve a prior-dominated ratio.
- The higher-order correction uses unsquared Golub-Kahan on the augmented
  ``G = [Sigma^{-1/2} S F_P^{-1}; (lambda R)^{1/2} F_P^{-1}]`` or
  ``log(I - K)`` Lanczos when the residual ``K`` is small.
- The residual ``tr(log(L_P^{-1} A_s L_P^{-T}))`` is estimated with 2D
  signed-sublattice graph-colored probing vectors and Lanczos / Golub-Kahan
  quadrature (fixed-seed Common Random Numbers so the score is smooth and
  deterministic).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array, lax
from jax.custom_batching import custom_vmap

from TinyLensGpu.utils.gmg_preconditioner import (
    _geom_mean2,
    _geom_mean3,
    _make_1d_reg_factor_f64,
)

_EXACT_SMALL_GRID_MAX_N = 6
_EXACT_ZERO_ORDER_MAX_DIM = _EXACT_SMALL_GRID_MAX_N**2
_GK_BREAKDOWN_TOL = 1e-12
_GK_RELATIVE_TOL_FACTOR = 4.0


def _batched_cond(pred, on_true, on_false, operand):
    """Vectorize a homogeneous chunk and dispatch mixed proposals separately."""
    @custom_vmap
    def select(flag, value):
        return lax.cond(flag, on_true, on_false, value)

    @select.def_vmap
    def select_batch(size, in_batched, flags, values):
        flags_batched, values_batched = in_batched
        axes = jax.tree.map(lambda batched: 0 if batched else None, values_batched)
        yes = jax.vmap(on_true, in_axes=(axes,), axis_size=size)
        no = jax.vmap(on_false, in_axes=(axes,), axis_size=size)

        def mixed(chunk):
            chunk = jax.tree.map(
                lambda x, batched: x if batched else jnp.broadcast_to(x, (size, *x.shape)),
                chunk, values_batched,
            )
            return lax.map(lambda pair: lax.cond(pair[0], on_true, on_false, pair[1]), (flags, chunk))

        if flags_batched:
            result = lax.cond(
                jnp.all(flags), yes,
                lambda chunk: lax.cond(jnp.any(flags), mixed, no, chunk),
                values,
            )
        else:
            result = lax.cond(flags, yes, no, values)
        return result, jax.tree.map(lambda _: True, result)

    return select(pred, operand)


def _proposal_cond(pred, on_true, on_false, operand):
    """Preserve per-proposal dispatch for scores and their reverse-mode derivatives."""
    @jax.custom_vjp
    def select(flag, value):
        return _batched_cond(flag, on_true, on_false, value)

    def forward(flag, value):
        return _batched_cond(flag, on_true, on_false, value), (flag, value)

    def backward(saved, cotangent):
        flag, value = saved

        def transpose(fn):
            def apply(args):
                x, g = args
                return jax.vjp(fn, x)[1](g)[0]
            return apply

        return None, _batched_cond(flag, transpose(on_true), transpose(on_false), (value, cotangent))

    select.defvjp(forward, backward)
    return select(pred, operand)


def make_2d_probing_vectors(
    n_grid: int,
    stride: int,
    *,
    signed: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Build 2D periodic graph-colored probing vectors of shape ``(m, n_grid^2)``.

    Each non-empty sublattice phase ``(r, c) in [0, stride)^2`` yields one
    vector nonzero only at ``(y % stride == r) & (x % stride == c)``. With
    ``signed=True``, active entries carry independent Rademacher ``+-1`` signs
    so ``sum_k z_k z_k^T`` has exact ones on the diagonal, exact zeros within
    Chebyshev distance ``< stride``, and unbiased expectation ``I`` beyond.
    """
    n_grid = int(n_grid)
    stride = int(stride)
    rng = np.random.default_rng(int(seed))
    signs = (
        rng.choice([-1.0, 1.0], size=(n_grid, n_grid)).astype(np.float64)
        if signed
        else np.ones((n_grid, n_grid), dtype=np.float64)
    )
    yy, xx = np.meshgrid(np.arange(n_grid), np.arange(n_grid), indexing="ij")
    probes = []
    for r in range(stride):
        for c in range(stride):
            mask = ((yy % stride) == r) & ((xx % stride) == c)
            if np.any(mask):
                probes.append(np.where(mask, signs, 0.0).ravel())
    return np.stack(probes, axis=0)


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


def logdet_2nd_order_sqrt_bqr(scale_2d: Array, span: Array) -> Array:
    """Square-root Block-QR ``log|R(scale)|`` for second-order regularization."""
    n = scale_2d.shape[0]
    sf_log = 4.0 * jnp.log((n - 1) / jnp.asarray(span, dtype=scale_2d.dtype))
    diagonal = _prior_bqr_diagonal(jnp.zeros_like(scale_2d), scale_2d)
    return 2.0 * jnp.sum(jnp.log(diagonal)) + (n * n) * sf_log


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


@jax.jit
def _prior_bqr_diagonal(zero_data: Array, scale_2d: Array | None) -> Array:
    # Use the same factorization for the prior and preconditioner so when
    # data perturbations round away their individual diagonals still agree.
    return _bqr_diagonal(_factor_2nd_order_bqr(zero_data, scale_2d))


def _bqr_inverse(factor, inv_fac):
    blocks, off, tail = factor

    def invert(block):
        identity = jnp.eye(block.shape[0], dtype=block.dtype)
        return jsl.solve_triangular(block, identity, lower=False)

    diagonal_inv = jax.vmap(invert)(blocks)
    if tail is not None:
        tail = (invert(tail[0]), tail[1])
    return diagonal_inv, off, tail, inv_fac


def factor_2nd_order_sqrt_bqr(
    d_2d: Array,
    lam: Array,
    span: Array,
    scale_2d: Array | None = None,
):
    """Square-root Block-QR factorization and absolute logdet of ``D + lam * R``."""
    n = d_2d.shape[0]
    dtype = d_2d.dtype
    sqrt_lam = jnp.sqrt(jnp.maximum(jnp.asarray(lam, dtype=dtype), 1e-30))
    fac = sqrt_lam * ((n - 1) / jnp.asarray(span, dtype=dtype)) ** 2
    inv_fac = 1.0 / jnp.maximum(fac, 1e-30)
    factor = _factor_2nd_order_bqr(jnp.maximum(d_2d, 0.0) * (inv_fac * inv_fac), scale_2d)
    logdet = 2.0 * (jnp.sum(jnp.log(_bqr_diagonal(factor))) + (n * n) * jnp.log(fac))
    return _bqr_inverse(factor, inv_fac), logdet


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


def factor_btd_cyclic_reduction(
    A_blocks: Array, B_blocks: Array,
) -> tuple[tuple[tuple[Array, Array, Array | None], ...], Array, Array]:
    """Exact Parallel Cyclic Reduction Cholesky of a block-tridiagonal SPD matrix.

    Normalizes blocks by their mean diagonal before elimination so extreme
    physical grid scalings (e.g., ``((n - 1) / span)^4`` in float32) do not
    amplify Schur-complement roundoff.

    Parameters
    ----------
    A_blocks : Array, shape ``(N, m, m)``
        Symmetric diagonal blocks.
    B_blocks : Array, shape ``(N - 1, m, m)``
        Sub-diagonal blocks ``(i + 1, i)``.

    Returns
    -------
    tuple
        ``(levels, L_last_inv, logdet)`` where ``levels`` holds the
        ``ceil(log2(N))`` elimination factors and ``logdet`` is exact ``log|P|``.
    """
    levels, last_inverse, diagonal = _factor_cr(A_blocks, B_blocks)
    return levels, last_inverse, 2.0 * jnp.sum(jnp.log(diagonal))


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
        _cholesky_with_f32_fallback(A, eye_m) if allow_jitter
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


@jax.custom_vjp
def _checked_second_order_cr(d_hat, scale_2d):
    factors = _try_second_order_cr(d_hat, scale_2d)
    diagonals = factors[-1]
    ok = jnp.all(jnp.isfinite(diagonals) & (diagonals > 0))
    # The unused factor must not inject NaNs into the QR path's pullback.
    safe = jax.tree.map(lambda x: jnp.where(ok, x, jnp.zeros_like(x)), factors)
    return ok, safe


def _checked_second_order_cr_fwd(d_hat, scale_2d):
    result = _checked_second_order_cr(d_hat, scale_2d)
    return result, (d_hat, scale_2d, result[0])


def _checked_second_order_cr_bwd(saved, cotangents):
    d_hat, scale_2d, ok = saved

    def valid(inputs):
        d, scale, g = inputs
        return jax.vjp(_try_second_order_cr, d, scale)[1](g)

    return _batched_cond(
        ok, valid, lambda xs: jax.tree.map(jnp.zeros_like, xs[:2]),
        (d_hat, scale_2d, cotangents[1]),
    )


_checked_second_order_cr.defvjp(_checked_second_order_cr_fwd, _checked_second_order_cr_bwd)


@jax.jit
def _prior_cr_diagonal(zero_data: Array, scale_2d: Array | None) -> Array:
    return _factor_first_order_cr(zero_data, scale_2d)[2]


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


@jax.custom_vjp
def _e1_log_e1(T: Array) -> Array:
    """Compute ``e_1^T log(T) e_1`` for symmetric ``T`` with singularity-free VJP.

    Standard ``eigh`` reverse-mode differentiation divides by ``lambda_i - lambda_j``
    and yields NaN when un-reorthogonalized Lanczos produces ghost/repeated
    eigenvalues. Using the Daleckii-Krein divided-difference Fréchet derivative
    keeps ``e_1^T log(T) e_1`` smoothly differentiable everywhere.
    """
    evals, evecs = jnp.linalg.eigh(T)
    floor = jnp.asarray(1e-12, dtype=T.dtype)
    evals_safe = jnp.maximum(evals, floor)
    u = evecs[0, :]
    return jnp.sum((u * u) * jnp.log(evals_safe))


def _e1_log_e1_fwd(T: Array):
    evals, evecs = jnp.linalg.eigh(T)
    floor = jnp.asarray(1e-12, dtype=T.dtype)
    evals_safe = jnp.maximum(evals, floor)
    u = evecs[0, :]
    val = jnp.sum((u * u) * jnp.log(evals_safe))
    return val, (evals, evals_safe, evecs)


def _e1_log_e1_bwd(res, g):
    evals, evals_safe, evecs = res
    dtype = evals_safe.dtype
    floor = jnp.asarray(1e-12, dtype=dtype)
    tol = jnp.sqrt(jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype))
    # Daleckii-Krein divided differences of f(x) = log(max(x, floor)):
    # - Both <= floor: f is locally constant -> 0.
    # - Both > floor and nearly equal: smooth midpoint limit 2 / (li + lj).
    # - Distinct or straddling floor: use log1p((li - lj) / lj) / (ei - ej)
    #   with raw eigenvalue differences in the denominator to avoid both
    #   straddling bias and catastrophic cancellation when li ~ lj.
    ei = evals[:, None]
    ej = evals[None, :]
    li = evals_safe[:, None]
    lj = evals_safe[None, :]
    diff = ei - ej
    scale = jnp.maximum(jnp.maximum(jnp.abs(ei), jnp.abs(ej)), floor)
    both_below = (ei <= floor) & (ej <= floor)
    both_above = (ei > floor) & (ej > floor)
    same_side_close = both_above & (jnp.abs(diff) <= tol * scale)
    safe_diff = jnp.where(both_below | same_side_close, jnp.asarray(1.0, dtype=dtype), diff)
    near_ratio = (li >= 0.5 * lj) & (li <= 2.0 * lj)
    safe_rel = jnp.where(near_ratio, (li - lj) / lj, jnp.asarray(0.0, dtype=dtype))
    log_diff = jnp.where(near_ratio, jnp.log1p(safe_rel), jnp.log(li) - jnp.log(lj))
    ratio = log_diff / safe_diff
    div_diff = jnp.where(
        both_below,
        jnp.asarray(0.0, dtype=dtype),
        jnp.where(same_side_close, 2.0 / (li + lj), ratio),
    )
    u = evecs[0, :]
    W = (u[:, None] * u[None, :]) * div_diff
    grad_T = evecs @ W @ evecs.T
    grad_T = 0.5 * (grad_T + grad_T.T)
    return (g * grad_T,)


_e1_log_e1.defvjp(_e1_log_e1_fwd, _e1_log_e1_bwd)


@jax.custom_vjp
def _e1_log_one_minus(T: Array) -> Array:
    """First-vector quadrature of ``log(I - T)`` for a small residual operator."""
    return _e1_log_one_minus_fwd(T)[0]


def _e1_log_one_minus_fwd(T: Array):
    eigenvalues, vectors = jnp.linalg.eigh(T)
    weights = vectors[0, :] ** 2
    return jnp.sum(weights * jnp.log1p(-eigenvalues)), (eigenvalues, vectors)


def _e1_log_one_minus_bwd(res, g):
    eigenvalues, vectors = res
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    different = gaps != 0
    remaining = 1.0 - eigenvalues
    # Divided differences of log(1 - x), with its derivative at repeated roots.
    slopes = jnp.where(
        different, jnp.log1p(-gaps / remaining[None, :]) / jnp.where(different, gaps, 1.0),
        -1.0 / remaining[:, None],
    )
    first = vectors[0, :]
    weighted = slopes * (first[:, None] * first[None, :])
    gradient = vectors @ weighted @ vectors.T
    return (g * 0.5 * (gradient + gradient.T),)


_e1_log_one_minus.defvjp(_e1_log_one_minus_fwd, _e1_log_one_minus_bwd)


def probing_slq_trace_log(
    matvec_fn,
    probes: Array,
    lanczos_steps: int,
    *,
    sum_mode: bool = True,
    log_complement: bool = False,
) -> Array:
    """Batched reorthogonalized Lanczos Gauss quadrature for ``tr(log(M))``.

    Full Gram-Schmidt reorthogonalization prevents ghost eigenvalues and
    floating-point recurrence chaos in reverse-mode AD, while the
    Daleckii-Krein custom VJP keeps ``e_1^T log(T) e_1`` smooth everywhere.
    ``log_complement`` instead estimates ``tr(log(I - M))`` for a small residual.
    """
    k = int(lanczos_steps)
    n_vec = probes.shape[-1]
    dtype = probes.dtype
    eps_beta = jnp.asarray(1e-12, dtype=dtype)
    step_ids = jnp.arange(k, dtype=jnp.int32)

    def one_probe(z: Array) -> Array:
        # Guard sqrt(0) before norm to keep reverse-mode AD finite on zero vectors.
        z_sq = jnp.dot(z, z)
        z_nonzero = z_sq > jnp.asarray(0.0, dtype=dtype)
        nrm_safe = jnp.sqrt(jnp.where(z_nonzero, z_sq, jnp.asarray(1.0, dtype=dtype)))
        nrm = jnp.where(z_nonzero, nrm_safe, jnp.asarray(0.0, dtype=dtype))
        q0 = jnp.where(z_nonzero, z / nrm_safe, jnp.zeros_like(z))

        def step(carry, idx):
            q_prev, q_cur, beta_prev, active, Q = carry
            Q_new = Q.at[idx].set(q_cur)
            w = matvec_fn(q_cur) - beta_prev * q_prev
            alpha_raw = jnp.dot(q_cur, w)
            w = w - alpha_raw * q_cur
            # Full reorthogonalization against all basis vectors in Q_new
            w = w - jnp.matmul(
                Q_new.T, jnp.matmul(Q_new, w, precision="highest"), precision="highest",
            )
            # Double-where guard prevents 0/0 NaN gradients at exact convergence.
            w_sq = jnp.dot(w, w)
            has_next = active & (w_sq > eps_beta * eps_beta)
            safe_beta = jnp.sqrt(
                jnp.where(has_next, w_sq, jnp.asarray(1.0, dtype=dtype))
            )
            q_next = jnp.where(has_next, w / safe_beta, jnp.zeros_like(q_cur))
            inactive_alpha = jnp.zeros((), dtype=dtype) if log_complement else 10.0 + idx.astype(dtype)
            alpha_out = jnp.where(active, alpha_raw, inactive_alpha)
            beta_out = jnp.where(has_next, safe_beta, jnp.asarray(0.0, dtype=dtype))
            return (q_cur, q_next, beta_out, has_next, Q_new), (alpha_out, beta_out)

        init_carry = (
            jnp.zeros_like(q0),
            q0,
            jnp.asarray(0.0, dtype=dtype),
            z_nonzero,
            jnp.zeros((k, n_vec), dtype=dtype),
        )
        _, (alphas, betas) = lax.scan(step, init_carry, step_ids)
        T = jnp.diag(alphas)
        if k > 1:
            off = betas[:-1]
            T = T + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
        log_value = _e1_log_one_minus(T) if log_complement else _e1_log_e1(T)
        return (nrm**2) * log_value

    ests = jax.vmap(one_probe)(probes)
    return jnp.sum(ests) if sum_mode else jnp.mean(ests)


def _log_svd_quadrature(s: Array, v0: Array) -> Array:
    zero = s == 0
    weights = v0 * v0
    value = 2.0 * jnp.sum(weights * jnp.log(jnp.where(zero, 1.0, s)))
    # A true zero in the probe's spectral measure has no finite logarithm.
    # Allow the evidence validity check to reject it instead of clipping it.
    return jnp.where(jnp.any(zero & (weights > 0)), -jnp.inf, value)


@jax.custom_vjp
def _e1_log_svd(B: Array) -> Array:
    """Compute ``e_1^T log(B^T B) e_1`` using the unsquared singular values."""
    _, s, vt = jnp.linalg.svd(B, full_matrices=False)
    return _log_svd_quadrature(s, vt[:, 0])


def _e1_log_svd_fwd(B: Array):
    u, s, vt = jnp.linalg.svd(B, full_matrices=False)
    return _log_svd_quadrature(s, vt[:, 0]), (u, s, vt)


def _e1_log_svd_bwd(res, g):
    u, s, vt = res
    dtype = s.dtype
    tol = jnp.sqrt(jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype))
    si = s[:, None]
    sj = s[None, :]
    positive = (si > 0) & (sj > 0)
    scale = jnp.where(positive, jnp.maximum(si, sj), 1.0)
    ri, rj = si / scale, sj / scale
    diff = ri - rj
    total = jnp.where(positive, ri + rj, 1.0)
    close = jnp.abs(diff) <= tol
    divisor = jnp.where(positive & ~close, diff * total, 1.0)
    near_ratio = positive & (ri >= 0.5 * rj) & (rj >= 0.5 * ri)
    relative_diff = jnp.where(near_ratio, diff, 0.0) / jnp.where(near_ratio, rj, 1.0)
    log_s = jnp.log(jnp.where(s > 0, s, 1.0))
    log_diff = jnp.where(near_ratio, jnp.log1p(relative_diff), log_s[:, None] - log_s[None, :])
    # Normalize each pair before the Daleckii-Krein divided difference of
    # log(s^2). Directly squaring small singular values can underflow.
    ratio = 4.0 * ri * log_diff / divisor
    limit = 8.0 * ri / (total * total)
    two_si_delta = jnp.where(positive, jnp.where(close, limit, ratio) / scale, 0.0)
    v0 = vt[:, 0]
    W = (v0[:, None] * v0[None, :]) * two_si_delta
    grad_B = jnp.matmul(
        jnp.matmul(u, W, precision="highest"), vt, precision="highest",
    )
    return (g * grad_B,)


_e1_log_svd.defvjp(_e1_log_svd_fwd, _e1_log_svd_bwd)


def probing_gk_slq_trace_log(
    g_fwd,
    g_adj,
    probes: Array,
    lanczos_steps: int,
    u_size: int,
    *,
    sum_mode: bool = True,
) -> Array:
    """Unsquared Golub-Kahan bidiagonalization SLQ for ``tr(log(G^T G))``.

    Computes ``2 * tr(log(Sigma_G))`` without squaring ``G^T G``, extending
    Float32 dynamic range from ``1 / eps_f32 (~1e7)`` to ``1 / eps_f32^2 (~1e14)``.
    """
    k = int(lanczos_steps)
    n_vec = probes.shape[-1]
    dtype = probes.dtype
    absolute_tol_sq = jnp.asarray(_GK_BREAKDOWN_TOL**2, dtype=dtype)
    relative_tol_sq = jnp.asarray((_GK_RELATIVE_TOL_FACTOR * jnp.finfo(dtype).eps)**2, dtype=dtype)
    step_ids = jnp.arange(k, dtype=jnp.int32)

    def reorthogonalize(vector, basis):
        # A second pass removes components left by roundoff in the first
        # projection. Normalizing these components can amplify them each step.
        for _ in range(2):
            weights = jnp.matmul(basis, vector, precision="highest")
            vector = vector - jnp.matmul(basis.T, weights, precision="highest")
        return vector

    def one_probe(z: Array) -> Array:
        z_sq = jnp.dot(z, z)
        z_nz = z_sq > jnp.asarray(0.0, dtype=dtype)
        nrm_safe = jnp.sqrt(jnp.where(z_nz, z_sq, jnp.asarray(1.0, dtype=dtype)))
        nrm = jnp.where(z_nz, nrm_safe, jnp.asarray(0.0, dtype=dtype))
        v0 = jnp.where(z_nz, z / nrm_safe, jnp.zeros_like(z))

        def step(carry, idx):
            v_cur, u_prev, beta_prev, active, V, U = carry
            V_new = V.at[idx].set(v_cur)
            gv = g_fwd(v_cur)
            u_raw = reorthogonalize(gv - beta_prev * u_prev, U)
            u_sq = jnp.dot(u_raw, u_raw)
            u_scale_sq = jnp.dot(gv, gv) + beta_prev**2
            u_finite = jnp.isfinite(u_sq) & jnp.isfinite(u_scale_sq)
            nonzero_u = u_finite & (u_sq > 0)
            alpha_raw = jnp.sqrt(jnp.where(nonzero_u, u_sq, 1.0))
            # Scale the breakdown test to the terms in this recurrence so a
            # small, well-resolved action still contributes its coefficient.
            u_tol_sq = jnp.maximum(absolute_tol_sq, relative_tol_sq * u_scale_sq)
            has_u = active & u_finite & (u_sq > u_tol_sq)
            u_cur = jnp.where(has_u, u_raw / jnp.where(has_u, alpha_raw, 1.0), 0.0)
            U_new = U.at[idx].set(u_cur)

            alpha_used = jnp.where(has_u, alpha_raw, 0.0)
            gtu = g_adj(u_cur)
            v_raw = reorthogonalize(gtu - alpha_used * v_cur, V_new)
            v_sq = jnp.dot(v_raw, v_raw)
            v_scale_sq = jnp.dot(gtu, gtu) + alpha_used**2
            v_finite = jnp.isfinite(v_sq) & jnp.isfinite(v_scale_sq)
            v_tol_sq = jnp.maximum(absolute_tol_sq, relative_tol_sq * v_scale_sq)
            has_next = has_u & v_finite & (v_sq > v_tol_sq)
            beta_safe = jnp.sqrt(jnp.where(has_next, v_sq, 1.0))
            v_next = jnp.where(has_next, v_raw / beta_safe, 0.0)

            alpha_out = jnp.where(
                active, jnp.where(nonzero_u, alpha_raw, 0.0), 10.0 + idx.astype(dtype),
            )
            failed = active & (~u_finite | (has_u & ~v_finite))
            alpha_out = jnp.where(failed, jnp.asarray(jnp.nan, dtype=dtype), alpha_out)
            beta_out = jnp.where(has_next, beta_safe, 0.0)
            return (v_next, u_cur, beta_out, has_next, V_new, U_new), (
                alpha_out, beta_out,
            )

        init_carry = (
            v0,
            jnp.zeros((int(u_size),), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            z_nz,
            jnp.zeros((k, n_vec), dtype=dtype),
            jnp.zeros((k, int(u_size)), dtype=dtype),
        )
        _, (alphas, betas) = lax.scan(step, init_carry, step_ids)
        B = jnp.diag(alphas)
        if k > 1:
            B = B + jnp.diag(betas[:-1], k=1)
        return (nrm**2) * _e1_log_svd(B)

    ests = jax.vmap(one_probe)(probes)
    return jnp.sum(ests) if sum_mode else jnp.mean(ests)


def _product_and_roundoff(a: Array, b: Array) -> tuple[Array, Array]:
    # Split the significands so the two large products can cancel without
    # losing the difference between their discarded low bits.
    if a.dtype == jnp.float64:
        word, mask = jnp.uint64, jnp.uint64(0xffff_ffff_f800_0000)
    else:
        word, mask = jnp.uint32, jnp.uint32(0xffff_f000)
    a_high = lax.bitcast_convert_type(lax.bitcast_convert_type(a, word) & mask, a.dtype)
    b_high = lax.bitcast_convert_type(lax.bitcast_convert_type(b, word) & mask, b.dtype)
    a_low, b_low = a - a_high, b - b_high
    product = lax.optimization_barrier(a * b)
    roundoff = ((a_high * b_high - product) + a_high * b_low) + a_low * b_high
    return product, roundoff + a_low * b_low


def _compress_ill_conditioned_design(design: Array) -> tuple[Array, Array, Array]:
    """Extract a thin design factor with compensated, complete-pivoting elimination."""
    matrix = lax.stop_gradient(design)
    n_rows, n_columns = matrix.shape
    width = min(n_rows, n_columns)
    rows, columns = jnp.arange(n_rows), jnp.arange(n_columns)
    lower = jnp.zeros((n_rows, width), dtype=matrix.dtype)
    eps = jnp.asarray(jnp.finfo(matrix.dtype).eps, dtype=matrix.dtype)

    def eliminate(i, state):
        matrix, error, lower, row_order, column_order = state
        trailing = (rows[:, None] >= i) & (columns[None, :] >= i)
        magnitude = jnp.abs(matrix)
        resolved = trailing & (magnitude > error)
        pivot_index = jnp.argmax(jnp.where(resolved, magnitude, jnp.where(trailing, -1.0, -2.0)))
        pivot_row, pivot_column = pivot_index // n_columns, pivot_index % n_columns
        has_pivot = resolved[pivot_row, pivot_column]
        row_swap = jnp.where(rows == i, pivot_row, jnp.where(rows == pivot_row, i, rows))
        col_swap = jnp.where(columns == i, pivot_column, jnp.where(columns == pivot_column, i, columns))
        matrix = matrix[row_swap][:, col_swap]
        error = error[row_swap][:, col_swap]
        lower = lower[row_swap]

        # End the factorization when every trailing entry can be explained
        # by accumulated roundoff. This folds dependent rows into L's weights.
        matrix = jnp.where(trailing & ~has_pivot, 0.0, matrix)
        error = jnp.where(trailing & ~has_pivot, 0.0, error)
        pivot_row_values = matrix[i]
        pivot_value = pivot_row_values[i]
        # Extract a common power of two before forming the products. The
        # subtraction uses the scaled pivot column, before dividing by the pivot.
        pivot, exponent = jnp.frexp(jnp.where(pivot_value != 0, pivot_value, 1.0))
        below = jnp.ldexp(jnp.where(rows > i, matrix[:, i], 0.0), -exponent)
        positive, positive_error = _product_and_roundoff(pivot, matrix)
        cross, cross_error = _product_and_roundoff(below[:, None], pivot_row_values[None, :])
        updated = ((positive - cross) + (positive_error - cross_error)) / pivot
        multiplier = below / pivot
        abs_multiplier = jnp.abs(multiplier)

        # Bound the perturbation of a - b*c/p using the previous local
        # errors in a, b, c and p. Compensation makes new product error
        # second order in eps, even when the updated entry nearly cancels.
        pivot_error = jnp.ldexp(error[i, i], -exponent)
        below_error = jnp.ldexp(jnp.where(rows > i, error[:, i], 0.0), -exponent)
        multiplier_error = (below_error + abs_multiplier * pivot_error) / (jnp.abs(pivot) - pivot_error)
        pivot_row_error = error[i]
        cross_size = abs_multiplier[:, None] * jnp.abs(pivot_row_values)
        update_error = (
            error + abs_multiplier[:, None] * pivot_row_error
            + multiplier_error[:, None] * (jnp.abs(pivot_row_values) + pivot_row_error)
            + 4.0 * eps * (jnp.abs(updated) + eps * (jnp.abs(matrix) + cross_size))
        )
        eliminate_row = (rows[:, None] > i) & (columns[None, :] >= i)
        clear_column = columns[None, :] == i
        matrix = jnp.where(eliminate_row, jnp.where(clear_column, 0.0, updated), matrix)
        error = jnp.where(eliminate_row, jnp.where(clear_column, 0.0, update_error), error)
        lower = lower.at[:, i].set(jnp.where(rows == i, 1.0, multiplier))
        return matrix, error, lower, row_order[row_swap], column_order[col_swap]

    upper, _, lower, row_order, column_order = lax.fori_loop(
        0, width, eliminate, (matrix, jnp.zeros_like(matrix), lower, rows, columns),
    )
    upper = upper[:width]
    rank = jnp.count_nonzero(jnp.diag(upper[:, :width]))
    q, triangular = jnp.linalg.qr(lower, mode="reduced")
    stable = jnp.matmul(triangular, upper[:, jnp.argsort(column_order)], precision="highest")
    return stable, rank, q[jnp.argsort(row_order)]


def _with_projection_gradient(factor: Array, basis: Array, design: Array) -> Array:
    # At the expansion point the columns lie in Q's span. Projecting
    # tangents into that span gives the logdet derivative without
    # differentiating the permutations or the roundoff compensation.
    projection = jnp.matmul(basis.T, design, precision="highest")
    return factor + (projection - lax.stop_gradient(projection))


def _small_design_singular_values(design: Array, whiten) -> Array:
    singular = jnp.linalg.svd(whiten(design), compute_uv=False)
    if singular.size < 2:
        return singular

    def compressed(_):
        factor, rank, basis = _compress_ill_conditioned_design(design)
        factor = _with_projection_gradient(factor, basis, design)
        values = jnp.linalg.svd(whiten(factor), compute_uv=False)
        return jnp.where(jnp.arange(singular.size) < rank, values, 0.0)

    # Select the stable factorization using the condition estimate. Its
    # pivots distinguish resolved directions from roundoff in prior steps.
    ambiguous = singular[-1] <= jnp.sqrt(jnp.finfo(singular.dtype).eps) * singular[0]
    return lax.cond(ambiguous, compressed, lambda _: singular, operand=None)


def _exact_design_logdet(design: Array, whiten, log_lambda: Array) -> Array:
    singular = _small_design_singular_values(design, whiten)
    zero = singular == 0
    safe = jnp.where(zero, 1.0, singular)
    # Evaluate log1p(s^2 / lambda) without forming the potentially overflowing
    # squared ratio. Zero modes contribute exactly zero and have finite AD.
    terms = jax.nn.softplus(2.0 * jnp.log(safe) - log_lambda)
    return jnp.sum(jnp.where(zero, 0.0, terms))


class ProbingSLQLogdet:
    """Compute source log determinant ratios via order-matched factoring + 2D Probing-SLQ."""

    def __init__(
        self,
        simulator,
        reg_builder,
        noise_1d: Array,
        *,
        probing_stride: int = 4,
        lanczos_steps: int = 12,
        seed: int = 42,
        fixed_geometry=None,
    ) -> None:
        self._simulator = simulator
        self._reg_builder = reg_builder
        self._noise = noise_1d
        self._n = int(simulator.source_n)
        self._n_source = int(simulator.n_source_pixels)
        self._reg_type = str(simulator.reg_type)
        self._stride = int(probing_stride)
        self._lanczos_steps = int(lanczos_steps)
        self._seed = int(seed)

        self._use_exact_small = self._n <= _EXACT_SMALL_GRID_MAX_N
        self._fixed_whitened_design: Array | None = None
        if self._use_exact_small and fixed_geometry is not None:
            bbox, op_data = fixed_geometry
            self._fixed_whitened_design = self._build_whitened_design(bbox, op_data)

        self._unit_logdet_r_f64, self._unit_min_eigenvalue = _unit_uniform_prior_stats(
            self._n, self._reg_type,
        )

        if not self._use_exact_small:
            raw_probes = make_2d_probing_vectors(
                self._n, self._stride, signed=True, seed=self._seed,
            )
            if self._reg_type in ("zero-order", "second-order"):
                self._probes_f64 = raw_probes
            else:
                perm = _cr_permutation(self._n, self._n)
                self._probes_f64 = raw_probes[:, perm]
            if self._reg_type == "second-order":
                pad = self._n * (self._n % 2)
                perm = _cr_permutation((self._n + 1) // 2, 2 * self._n)
                self._cr_probes_f64 = np.pad(raw_probes, ((0, 0), (0, pad)))[:, perm]
                self._cr_physical_nodes = perm < self._n_source
        else:
            self._probes_f64 = None

    def _build_whitened_design(self, bbox, op_data) -> Array:
        """Exact small-grid noise-whitened design ``Sigma^{-1/2} S`` for tiny ``n <= 6``."""
        dtype = jnp.result_type(op_data.weights, self._noise, self._simulator.psf_kernel)

        def column(pixel):
            basis = jax.nn.one_hot(pixel, self._n_source, dtype=dtype)
            return self._simulator.forward_model(basis, *bbox, op_data=op_data) / self._noise

        cols = lax.map(column, jnp.arange(self._n_source), batch_size=min(16, self._n_source))
        return cols.T

    def _zero_order_supported_logdet(self, src_data, seen, scale, inv_sigma, log_strength):
        """Factor the supported source directions before applying PSF and noise."""
        indices = jnp.nonzero(seen, size=_EXACT_ZERO_ORDER_MAX_DIM, fill_value=self._n_source)[0]
        dtype = inv_sigma.dtype

        def render(idx):
            basis = jax.nn.one_hot(idx, self._n_source, dtype=dtype)
            return self._simulator.apply_source_native_render(basis, src_data)

        native = lax.map(render, indices, batch_size=min(16, indices.size))
        factor, _, basis = _compress_ill_conditioned_design(native)
        if scale is not None:
            inv_sqrt_scale = jnp.take(lax.rsqrt(scale.astype(dtype)), indices, mode="clip")
            # Use an orthonormal basis of the prior-whitened source space.
            # The triangular factor preserves the zero rows of the render factor.
            scaled_basis = lax.stop_gradient(inv_sqrt_scale)[:, None] * basis
            basis, triangular = jnp.linalg.qr(scaled_basis, mode="reduced")
            factor = jnp.matmul(triangular, factor, precision="highest")
            native = inv_sqrt_scale[:, None] * native
        factor = _with_projection_gradient(factor, basis, native)

        # Applying PSF to factor rows, instead of each correlated source
        # column, preserves the exact rank even when FFT roundoff is amplified
        # by the noise weights.
        design = self._simulator.apply_source_native_psf(factor, src_data).T * inv_sigma[:, None]
        return _exact_design_logdet(design, lambda rows: rows, log_strength)

    def unit_reg_logdet(self, bbox, scale: Array | None) -> Array:
        """Exact ``log|R(bbox, scale)|`` (excluding ``N_s * log(lambda_reg)``)."""
        xmin, xmax = bbox[0], bbox[1]
        span = xmax - xmin
        dtype = jnp.result_type(span, self._noise if scale is None else scale)
        n = self._n
        if self._reg_type == "zero-order":
            if scale is None:
                return jnp.asarray(0.0, dtype=dtype)
            return jnp.sum(jnp.log(jnp.maximum(scale.astype(dtype), jnp.asarray(1e-30, dtype=dtype))))

        power = 2 if self._reg_type == "first-order" else 4
        sf_log = power * jnp.log((n - 1) / span.astype(dtype))
        if scale is None:
            return jnp.asarray(self._unit_logdet_r_f64, dtype=dtype) + self._n_source * sf_log

        # Adaptive 1st/2nd-order: factor the dimensionless operator (sf = 1)
        # via Parallel Cyclic Reduction and add N_s * log(sf) analytically to
        # avoid float32 scaling loss on large grids with small physical spans.
        zeros = jnp.zeros((n, n), dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        unit_span = jnp.asarray(float(n - 1), dtype=dtype)
        scale_2d = scale.astype(dtype).reshape(n, n)
        if self._reg_type == "first-order":
            Ab, Bb = build_block_tridiag_1st_order(zeros, one, unit_span, scale_2d)
            _, _, logdet_raw = factor_btd_cyclic_reduction(Ab, Bb)
            return logdet_raw + self._n_source * sf_log

        # Second-order: Square-Root Block-QR avoids squaring the biharmonic
        # condition number (O(n^2) instead of O(n^4)), staying accurate and
        # smooth across all scale magnitudes in both float32 and float64.
        return logdet_2nd_order_sqrt_bqr(scale_2d, span.astype(dtype))

    def prepare_prior_diagonal(self, scale: Array | None) -> Array | None:
        """Cache dimensionless prior pivots when the regularization weights are fixed."""
        if self._reg_type == "zero-order" or self._use_exact_small:
            return None
        dtype = jnp.result_type(self._noise, scale) if scale is not None else self._noise.dtype
        scale_2d = None if scale is None else scale.astype(dtype).reshape(self._n, self._n)
        factor_diagonal = _prior_cr_diagonal if self._reg_type == "first-order" else _prior_bqr_diagonal
        return factor_diagonal(jnp.zeros((self._n, self._n), dtype=dtype), scale_2d)

    def __call__(
        self,
        source_operator,
        op_data,
        bbox,
        reg_data,
        lambda_reg: Array,
        d_lfull: Array,
        *,
        prior_diagonal: Array | None = None,
        log_lambda: Array | None = None,
    ) -> Array:
        """Estimate ``log|A_s| - log|lambda R|`` for the source curvature operator."""
        if self._use_exact_small:
            design = (
                self._fixed_whitened_design
                if self._fixed_whitened_design is not None
                else self._build_whitened_design(bbox, op_data)
            )
            dtype = jnp.result_type(design, lambda_reg)
            design = design.astype(dtype)
            unit = jnp.eye(self._n_source, dtype=dtype)
            prior_factor = self._reg_builder.apply_factor_free(unit, reg_data)
            _, r = jnp.linalg.qr(prior_factor, mode="reduced")

            def whiten(rows):
                return jsl.solve_triangular(r.T, rows.T, lower=True).T

            log_strength = jnp.log(lambda_reg) if log_lambda is None else log_lambda
            return _exact_design_logdet(design, whiten, jnp.asarray(log_strength, dtype=dtype))

        dtype = jnp.result_type(d_lfull, lambda_reg, bbox[0])
        lam = jnp.asarray(lambda_reg, dtype=dtype)
        scale = reg_data.scale
        probes = jnp.asarray(self._probes_f64, dtype=dtype)

        d_flat = d_lfull.astype(dtype).ravel()
        src_data = getattr(source_operator, "data", None)
        has_data_factors = (
            src_data is not None
            and hasattr(src_data, "noise_variance")
            and hasattr(self._simulator, "apply_source_data_forward")
            and hasattr(self._simulator, "apply_source_data_adjoint")
        )

        if self._reg_type == "zero-order":
            log_strength = jnp.log(lam) if log_lambda is None else jnp.asarray(log_lambda, dtype=dtype)
            log_r = log_strength
            if scale is not None:
                log_r = log_r + jnp.log(scale.astype(dtype))
            seen = d_flat > 0
            log_d = jnp.where(seen, jnp.log(jnp.where(seen, d_flat, 1.0)), -jnp.inf)
            log_p_over_r = jax.nn.softplus(log_d - log_r)
            # Stay in log precision so both the ratio and its reverse-mode
            # derivative are representable for a very weak prior.
            logdet_p_minus_r = jnp.sum(log_p_over_r)
            inv_sqrt_p = jnp.exp(-0.5 * jnp.logaddexp(log_d, log_r))
            # Diagonal P has no spatial coupling so PSF nullspace modes sit near
            # lambda / D_lfull; extra steps stay fast with no linear solves.
            k_zero = min(self._n_source, 4 * self._lanczos_steps)
            if has_data_factors:
                n_data = int(src_data.noise_variance.shape[0])
                if n_data == 0:
                    return jnp.zeros((), dtype=dtype)
                inv_sigma = lax.rsqrt(src_data.noise_variance.astype(dtype))

                def exact_on_observations(_):
                    # The zero-order prior is diagonal, so factor the small
                    # observation-space determinant at any source-grid size.
                    def row(idx):
                        basis = jax.nn.one_hot(idx, n_data, dtype=dtype) * inv_sigma[idx]
                        return self._simulator.apply_source_data_adjoint(basis, src_data).astype(dtype)

                    design = lax.map(row, jnp.arange(n_data), batch_size=min(16, n_data))
                    inv_sqrt_scale = 1.0 if scale is None else lax.rsqrt(scale.astype(dtype))
                    return _exact_design_logdet(design, lambda rows: rows * inv_sqrt_scale, log_strength)

                sqrt_r_over_p = jnp.exp(-0.5 * log_p_over_r)

                def g_fwd(v: Array) -> Array:
                    x = inv_sqrt_p * v
                    u1 = self._simulator.apply_source_data_forward(x, src_data).astype(dtype) * inv_sigma
                    u2 = sqrt_r_over_p * v
                    return jnp.concatenate([u1, u2], axis=0)

                def g_adj(u: Array) -> Array:
                    u1 = u[:n_data]
                    u2 = u[n_data:]
                    v1 = inv_sqrt_p * self._simulator.apply_source_data_adjoint(
                        u1 * inv_sigma, src_data,
                    ).astype(dtype)
                    v2 = sqrt_r_over_p * u2
                    return v1 + v2

                def scored(_):
                    corr = probing_gk_slq_trace_log(
                        g_fwd, g_adj, probes, k_zero, n_data + self._n_source,
                    )
                    return logdet_p_minus_r + corr

                def iterative_or_invalid(_):
                    # The augmented operator is a contraction. The recurrence
                    # scale sqrt(||Gv||^2 + beta^2) is at most sqrt(2) for
                    # orthonormal bases. Require the prior lower bound to
                    # exceed both the absolute and relative breakdown scales.
                    resolution = max(
                        _GK_BREAKDOWN_TOL, np.sqrt(2.0) * _GK_RELATIVE_TOL_FACTOR * jnp.finfo(dtype).eps,
                    )
                    return lax.cond(
                        jnp.all(sqrt_r_over_p > resolution),
                        scored, lambda _: jnp.asarray(jnp.nan, dtype=dtype), operand=None,
                    )

                score_full_support = (
                    exact_on_observations if n_data <= _EXACT_ZERO_ORDER_MAX_DIM else iterative_or_invalid
                )
                if (
                    hasattr(self._simulator, "apply_source_native_render")
                    and hasattr(self._simulator, "apply_source_native_psf")
                ):
                    # The data bound dominates the Gram, so a zero diagonal
                    # excludes that source direction from the determinant ratio.
                    return lax.cond(
                        jnp.count_nonzero(seen) <= _EXACT_ZERO_ORDER_MAX_DIM,
                        lambda _: self._zero_order_supported_logdet(src_data, seen, scale, inv_sigma, log_strength),
                        score_full_support, operand=None,
                    )
                return score_full_support(None)

            def mv_zero(y: Array) -> Array:
                return inv_sqrt_p * source_operator.matvec(inv_sqrt_p * y)

            corr = probing_slq_trace_log(mv_zero, probes, k_zero, sum_mode=True)
            return logdet_p_minus_r + corr

        # Normalize the prior before factoring or applying the probes. Keep
        # the operator and all dynamic factor inputs explicit for batched dispatch.
        if has_data_factors:
            args = (source_operator, reg_data, lam, d_flat, prior_diagonal)
            return _proposal_cond(
                jnp.any(d_flat != 0),
                self._higher_order_logdet,
                lambda _: jnp.zeros((), dtype),
                args,
            )

        return self._higher_order_logdet(
            (source_operator, reg_data, lam, d_flat, prior_diagonal), has_data_factors=False,
        )

    def _higher_order_logdet(self, args, *, has_data_factors=True):
        source_operator, reg_data, lam, d_flat, prior_diagonal = args
        dtype = d_flat.dtype
        physical_scale = reg_data.scale_factor.astype(dtype)
        relative = d_flat / lam
        normalized = relative.reshape(self._n, self._n) / physical_scale
        inv_sqrt_scale = lax.rsqrt(physical_scale)
        scale = reg_data.scale
        scale_2d = None if scale is None else scale.astype(dtype).reshape(self._n, self._n)
        probes = jnp.asarray(self._probes_f64, dtype=dtype)
        min_prior = jnp.asarray(self._unit_min_eigenvalue, dtype=dtype)
        if scale_2d is not None:
            min_prior = min_prior * jnp.minimum(1.0, jnp.min(scale_2d))
        near_identity = jnp.max(normalized) <= 0.5 * min_prior

        def correction(factors, ratio, probes, to_source, to_probe, source, reg, strength, data, near):
            return ratio + self._factored_correction(
                source, reg, strength, data, factors, probes,
                to_source, to_probe, near, has_data_factors=has_data_factors,
            )

        if self._reg_type == "first-order":
            levels, last, diagonal = _factor_first_order_cr(normalized, scale_2d)
            if prior_diagonal is None or prior_diagonal.dtype != dtype:
                prior_diagonal = _prior_cr_diagonal(jnp.zeros_like(normalized), scale_2d)
            pivot_change = (diagonal - prior_diagonal) / prior_diagonal
            ratio = 2.0 * jnp.sum(jnp.log1p(pivot_change))
            return correction(
                (levels, last, inv_sqrt_scale), ratio, probes,
                self._cr_to_source, self._cr_to_probe, source_operator, reg_data, lam, relative, near_identity,
            )

        def qr_logdet(values):
            source, reg, strength, data, norm, scale2d, inv_scale, prior, near = values
            factor = _factor_2nd_order_bqr(norm, scale2d)
            diagonal = _bqr_diagonal(factor)
            if prior is None or prior.dtype != dtype:
                prior = _prior_bqr_diagonal(jnp.zeros_like(norm), scale2d)
            pivot_change = (diagonal - prior) / prior
            ratio = 2.0 * jnp.sum(jnp.log1p(pivot_change))
            return correction(
                _bqr_inverse(factor, inv_scale), ratio, probes, apply_bqr_rinv,
                apply_bqr_rtinv, source, reg, strength, data, near,
            )

        def second_order(values):
            norm, scale2d = values[4:6]
            ok, (levels, last, diagonal) = _checked_second_order_cr(norm, scale2d)
            # The log pivot ratio in QR resolves prior-dominated problems where
            # a subtraction of complete log determinants would lose the signal.
            near = values[-1]

            def fast(packed):
                (levels, last, diagonal), inputs = packed
                source, reg, strength, data, norm, scale2d, inv_scale, prior, near = inputs
                if scale2d is None:
                    prior_logdet = jnp.asarray(self._unit_logdet_r_f64, dtype=dtype)
                else:
                    if prior is None or prior.dtype != dtype:
                        prior = _prior_bqr_diagonal(jnp.zeros_like(norm), scale2d)
                    prior_logdet = 2.0 * jnp.sum(jnp.log(prior))
                physical = jnp.asarray(self._cr_physical_nodes)
                ratio = 2.0 * jnp.sum(jnp.log(jnp.where(physical, diagonal, 1.0))) - prior_logdet

                return correction(
                    (levels, last, inv_scale), ratio, jnp.asarray(self._cr_probes_f64, dtype=dtype),
                    self._cr_to_source, self._cr_to_probe, source, reg, strength, data, near,
                )

            return _proposal_cond(
                ok & ~near, fast, lambda packed: qr_logdet(packed[1]),
                ((levels, last, diagonal), values),
            )

        values = (source_operator, reg_data, lam, relative, normalized, scale_2d,
                  inv_sqrt_scale, prior_diagonal, near_identity)
        if not has_data_factors:
            # Kept for curvature-only callers that expose just a matvec.
            return qr_logdet(values)
        return _proposal_cond(
            jnp.all(jnp.isfinite(normalized)), second_order,
            lambda _: jnp.asarray(jnp.nan, dtype=dtype), values,
        )

    def _cr_to_source(self, factor, v):
        levels, last, inv_sqrt_scale = factor
        return inv_sqrt_scale * apply_cr_linvT(levels, last, v)[:self._n_source]

    def _cr_to_probe(self, factor, x):
        levels, last, inv_sqrt_scale = factor
        # Row-paired reduction inserts one identity row on odd second-order grids.
        pad = self._n * (self._n % 2) if self._reg_type == "second-order" else 0
        data = jnp.pad(x, (0, pad)) if pad else x
        return apply_cr_linv(levels, last, inv_sqrt_scale * data)

    def _factored_correction(
        self, source, reg, lam, relative, factor, probes, to_source, to_probe, near_identity,
        *, has_data_factors,
    ):
        steps = min(self._n_source, self._lanczos_steps)
        if not has_data_factors:
            def mv(v):
                return to_probe(factor, source.matvec(to_source(factor, v)) / lam)
            return probing_slq_trace_log(mv, probes, steps, sum_mode=True)

        def augmented(args):
            source, reg, strength, _, factor, probes = args
            data = source.data
            inv_sigma = lax.rsqrt(data.noise_variance.astype(probes.dtype) * strength)
            n_observed = inv_sigma.size

            def prior_factor(x):
                return self._reg_builder.apply_factor_free(x[:, None], reg).ravel()
            prior_adj = jax.linear_transpose(
                prior_factor, jnp.zeros((self._n_source,), dtype=probes.dtype),
            )

            def g_fwd(v):
                x = to_source(factor, v)
                return jnp.concatenate([
                    inv_sigma * self._simulator.apply_source_data_forward(x, data).astype(probes.dtype),
                    prior_factor(x),
                ])

            def g_adj(u):
                adj = self._simulator.apply_source_data_adjoint(u[:n_observed] * inv_sigma, data)
                return to_probe(factor, adj.astype(probes.dtype) + prior_adj(u[n_observed:])[0])

            return probing_gk_slq_trace_log(
                g_fwd, g_adj, probes, steps, n_observed + 2 * self._n_source,
            )

        def log_complement(args):
            source, _, strength, relative, factor, probes = args
            data = source.data
            inv_sigma = lax.rsqrt(data.noise_variance.astype(probes.dtype) * strength)

            def residual(v):
                x = to_source(factor, v)
                forward = self._simulator.apply_source_data_forward(x, data).astype(probes.dtype)
                adj = self._simulator.apply_source_data_adjoint(
                    inv_sigma * (inv_sigma * forward), data,
                ).astype(probes.dtype)
                return to_probe(factor, relative * x - adj)

            # The prior-dominance bound makes all Ritz values at most 1/2.
            return probing_slq_trace_log(residual, probes, steps, log_complement=True)

        return _proposal_cond(
            near_identity, log_complement, augmented, (source, reg, lam, relative, factor, probes),
        )

__all__ = [
    "ProbingSLQLogdet",
    "apply_bqr_rinv",
    "apply_bqr_rtinv",
    "build_block_tridiag_1st_order",
    "build_block_tridiag_2nd_order",
    "factor_2nd_order_sqrt_bqr",
    "factor_btd_cyclic_reduction",
    "apply_cr_linv",
    "apply_cr_linvT",
    "make_2d_probing_vectors",
    "probing_gk_slq_trace_log",
    "probing_slq_trace_log",
]
