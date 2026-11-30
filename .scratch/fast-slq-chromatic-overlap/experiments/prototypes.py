"""Self-contained JAX prototypes of ChromaticOverlap and FastSLQ.

Depends strictly on maintained ``TinyLensGpu`` modules (zero external local
scratch imports). Used by ``reproduce_pareto.py`` to verify accuracy, C1
smoothness, JAX autodiff parity, and GPU speed.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
    adaptive_reg_enabled,
)
from TinyLensGpu.ObservationModel.LensImage._slq_block_factors import (
    apply_cr_linv,
    apply_cr_linvT,
    cr_permutation,
    factor_first_order_cr,
    matched_pivot_logdet_ratio,
    second_order_cr_prior_diagonal_f64,
    try_second_order_cr,
    unit_uniform_prior_stats,
)
from TinyLensGpu.ObservationModel.LensImage._slq_krylov import (
    make_2d_probing_vectors,
    probing_slq_trace_log,
)
from TinyLensGpu.ObservationModel.LensImage._slq_logdet import _prior_cr_diagonal


# ---------------------------------------------------------------------------
# 1. Baseline Block-10
# ---------------------------------------------------------------------------

def block10_logdet_ratio(
    model,
    bbox,
    reg_data,
    lam: Array,
    *,
    block_size: int = 10,
    data_blocks=None,
    reg_blocks=None,
) -> Array:
    """Evaluate baseline production Block-10 source log-determinant ratio."""
    scale = reg_data.scale
    if reg_blocks is None:
        reg_blocks = model.reg_builder.block_matrices(
            *bbox, scale=scale, block_size=block_size,
        )
    if data_blocks is None:
        data_blocks = model.sim_obj.build_data_blocks(
            model.noise_1d,
            *bbox,
            block_size,
            model._prepared.noise_weights,
        )
    bchols, _ = model.sim_obj.build_block_diag_preconditioner(
        model.noise_1d,
        *bbox,
        lam,
        model.reg_builder,
        block_size=block_size,
        scale=scale,
        noise_weights=model._prepared.noise_weights,
        data_blocks=data_blocks,
        reg_blocks=reg_blocks,
    )
    logdet_p = model.sim_obj.logdet_block_diag(bchols)
    if model.reg_type == "zero-order":
        logdet_h = model.reg_builder.logdet_free(*bbox, scale=scale, block_size=block_size)
    else:
        logdet_h = model.reg_builder.logdet_blocks(reg_blocks)
    n_src = model.sim_obj.n_source_pixels
    return logdet_p - (n_src * jnp.log(lam) + logdet_h)


# ---------------------------------------------------------------------------
# 2. ChromaticOverlap (Color-Compressed + C1 Halo + compact_gemm + Vectorized IE)
# ---------------------------------------------------------------------------

class ChromaticOverlapSpec(NamedTuple):
    n: int
    tile: int
    color_stride: int
    r_in: float
    r_out: float
    assembly: str  # "masked_gemm" or "compact_gemm"
    win_batch: int
    compact_k: int
    gemm_precision: str  # "default" or "highest"
    win_pixels: Array
    win_colors: Array
    win_x0: Array
    win_x1: Array
    win_y0: Array
    win_y1: Array
    top_win_idx: Array
    left_win_idx: Array
    corner_win_idx: Array
    sel_top: Array
    sel_left: Array
    sel_corner: Array


def prepare_chromatic_overlap(
    sim_obj,
    *,
    tile: int = 5,
    color_stride: int = 18,
    r_in: float = 3.0,
    r_out: float = 5.5,
    assembly: str = "compact_gemm",
    win_batch: int | None = None,
    compact_k: int = 1024,
    gemm_precision: str = "default",
) -> ChromaticOverlapSpec:
    """Precompute static window topology and Inclusion-Exclusion selectors."""
    n = int(sim_obj.source_n)
    b = int(tile)
    p = int(color_stride)
    if n % b != 0:
        raise ValueError(f"Prototype requires n={n} divisible by tile={b}")
    nw = n // b - 1
    if nw < 2:
        raise ValueError(f"Need n // tile - 1 >= 2, got {nw}")
    if assembly not in ("masked_gemm", "compact_gemm"):
        raise ValueError(f"Unsupported assembly={assembly!r}")
    if gemm_precision not in ("default", "highest"):
        raise ValueError(f"Unsupported gemm_precision={gemm_precision!r}")
    if win_batch is None:
        win_batch = (16 if b <= 5 else 8) if assembly == "compact_gemm" else 32

    nodes = np.arange(n * n, dtype=np.int32).reshape(n, n)
    wside = 2 * b
    local = np.arange(wside * wside, dtype=np.int32).reshape(wside, wside)
    sel_top = jnp.asarray(local[:b, :].ravel(), dtype=jnp.int32)
    sel_left = jnp.asarray(local[:, :b].ravel(), dtype=jnp.int32)
    sel_corner = jnp.asarray(local[:b, :b].ravel(), dtype=jnp.int32)

    pix_list, col_list = [], []
    x0_list, x1_list, y0_list, y1_list = [], [], [], []
    top_idx, left_idx, corner_idx = [], [], []
    for r in range(nw):
        for c in range(nw):
            idx = r * nw + c
            y0, x0 = r * b, c * b
            y1, x1 = y0 + wside, x0 + wside
            pix_win = nodes[y0:y1, x0:x1]
            yy_g, xx_g = np.meshgrid(
                np.arange(y0, y1, dtype=np.int32),
                np.arange(x0, x1, dtype=np.int32),
                indexing="ij",
            )
            col_win = (yy_g % p) * p + (xx_g % p)
            pix_list.append(pix_win.ravel())
            col_list.append(col_win.ravel())
            x0_list.append(float(x0))
            x1_list.append(float(x1 - 1))
            y0_list.append(float(y0))
            y1_list.append(float(y1 - 1))
            if r > 0:
                top_idx.append(idx)
            if c > 0:
                left_idx.append(idx)
            if r > 0 and c > 0:
                corner_idx.append(idx)

    return ChromaticOverlapSpec(
        n=n,
        tile=b,
        color_stride=p,
        r_in=float(r_in),
        r_out=float(r_out),
        assembly=assembly,
        win_batch=int(win_batch),
        compact_k=int(compact_k),
        gemm_precision=gemm_precision,
        win_pixels=jnp.asarray(np.stack(pix_list), dtype=jnp.int32),
        win_colors=jnp.asarray(np.stack(col_list), dtype=jnp.int32),
        win_x0=jnp.asarray(x0_list, dtype=jnp.float32)[:, None],
        win_x1=jnp.asarray(x1_list, dtype=jnp.float32)[:, None],
        win_y0=jnp.asarray(y0_list, dtype=jnp.float32)[:, None],
        win_y1=jnp.asarray(y1_list, dtype=jnp.float32)[:, None],
        top_win_idx=jnp.asarray(top_idx, dtype=jnp.int32),
        left_win_idx=jnp.asarray(left_idx, dtype=jnp.int32),
        corner_win_idx=jnp.asarray(corner_idx, dtype=jnp.int32),
        sel_top=sel_top,
        sel_left=sel_left,
        sel_corner=sel_corner,
    )


def _build_color_map_and_forward(model, op_data, p: int) -> Array:
    """Color source nodes modulo p, scatter, and run one batched FFT PSF forward."""
    n = int(model.sim_obj.source_n)
    n_src = n * n
    C = p * p
    s_idx = np.arange(n_src, dtype=np.int32)
    sy, sx = s_idx // n, s_idx % n
    color_np = (sy % p) * p + (sx % p)
    color_table = jnp.asarray(np.append(color_np, C), dtype=jnp.int32)

    dtype = jnp.result_type(op_data.w_perm, model.noise_1d, model.sim_obj.psf_kernel)
    w_perm = op_data.w_perm.astype(dtype)
    c_perm = color_table[op_data.i_perm]
    n_render = int(w_perm.shape[0])
    r_ids = jnp.broadcast_to(jnp.arange(n_render, dtype=jnp.int32)[:, None], c_perm.shape)
    cols = jnp.zeros((C, n_render), dtype=dtype).at[
        c_perm.ravel(), r_ids.ravel()
    ].add(w_perm.ravel(), mode="drop")
    convolved = model.sim_obj.psf_response.forward(cols)
    return convolved / model.noise_1d.astype(dtype)[None, :]


def _fit_grid_coords(model, bbox, beta_active=None):
    """Map fitted active pixels to clamped continuous source-grid coordinates."""
    n = int(model.sim_obj.source_n)
    xmin, xmax, ymin, ymax = bbox
    if beta_active is None:
        bx, by = model.phys_model.deflection(
            x=model.sim_obj.image_x_active,
            y=model.sim_obj.image_y_active,
        )
    else:
        bx, by = beta_active
    dx = (xmax - xmin) / float(n - 1)
    dy = (ymax - ymin) / float(n - 1)
    ux_c = jnp.clip((bx - xmin) / dx, 0.0, float(n - 1))
    uy_c = jnp.clip((by - ymin) / dy, 0.0, float(n - 1))
    return ux_c, uy_c


def _smooth_halo_half_weights(
    ux_c: Array,
    uy_c: Array,
    x0: Array,
    x1: Array,
    y0: Array,
    y1: Array,
    r_in: float,
    r_out: float,
) -> Array:
    """Compute C1-smooth raised-cosine half-weights w_half in [0, 1] directly."""
    dtype = ux_c.dtype
    if r_out >= 1e5 or r_in >= 1e5:
        return jnp.ones(jnp.broadcast_shapes(ux_c.shape, x0.shape), dtype=dtype)
    dx = jnp.maximum(jnp.asarray(0.0, dtype=dtype), jnp.maximum(x0 - ux_c, ux_c - x1))
    dy = jnp.maximum(jnp.asarray(0.0, dtype=dtype), jnp.maximum(y0 - uy_c, uy_c - y1))
    if r_out <= 0.0:
        return ((dx <= 0.0) & (dy <= 0.0)).astype(dtype)
    if r_out <= r_in:
        return ((dx <= r_in) & (dy <= r_in)).astype(dtype)
    inv_span = jnp.asarray(1.0 / (r_out - r_in), dtype=dtype)
    tx = jnp.clip((dx - r_in) * inv_span, 0.0, 1.0)
    ty = jnp.clip((dy - r_in) * inv_span, 0.0, 1.0)
    wx = jnp.asarray(0.5, dtype=dtype) * (1.0 + jnp.cos(jnp.asarray(math.pi, dtype=dtype) * tx))
    wy = jnp.asarray(0.5, dtype=dtype) * (1.0 + jnp.cos(jnp.asarray(math.pi, dtype=dtype) * ty))
    return wx * wy


def max_active_pixels_per_window(ux_c: Array, uy_c: Array, spec: ChromaticOverlapSpec) -> int:
    """Return max fitted pixels with w_half > 0 across all windows."""
    wh_all = _smooth_halo_half_weights(
        ux_c[None, :],
        uy_c[None, :],
        spec.win_x0,
        spec.win_x1,
        spec.win_y0,
        spec.win_y1,
        spec.r_in,
        spec.r_out,
    )
    return int(jnp.max(jnp.sum(wh_all > 0.0, axis=1)))


def _principal_prior_batch(pixels_batch: Array, diagonal: Array, bands) -> Array:
    row = pixels_batch[:, :, None]
    col = pixels_batch[:, None, :]
    first = jnp.minimum(row, col)
    distance = jnp.abs(row - col)
    prior = jnp.where(row == col, diagonal[first], jnp.asarray(0.0, dtype=diagonal.dtype))
    for offset, band in bands:
        prior = prior + jnp.where(distance == offset, band[first], jnp.asarray(0.0, dtype=diagonal.dtype))
    return 0.5 * (prior + jnp.swapaxes(prior, -1, -2))


def _chol_logdet_diff(prior: Array, posterior: Array) -> Array:
    p_sym = 0.5 * (prior + prior.T)
    q_sym = 0.5 * (posterior + posterior.T)
    lp = jnp.diag(jnp.linalg.cholesky(p_sym))
    lq = jnp.diag(jnp.linalg.cholesky(q_sym))
    return 2.0 * jnp.sum(jnp.log(lq) - jnp.log(lp))


def _assemble_grams(Y: Array, ux_c: Array, uy_c: Array, spec: ChromaticOverlapSpec) -> tuple[Array, Array]:
    """Assemble (n_win, M, M) data Gram matrices plus runtime overflow flag."""
    dtype = Y.dtype
    prec = lax.Precision.HIGHEST if spec.gemm_precision == "highest" else lax.Precision.DEFAULT

    if spec.assembly == "compact_gemm":
        Nd = int(Y.shape[1])
        Y_pad = jnp.pad(Y, ((0, 0), (0, 1)))

        def build_compact(inp):
            cols, x0, x1, y0, y1 = inp
            wh = _smooth_halo_half_weights(
                ux_c, uy_c, x0, x1, y0, y1, spec.r_in, spec.r_out,
            ).astype(dtype)
            nnz = jnp.sum(wh > 0.0)
            idx = lax.stop_gradient(
                jnp.nonzero(wh > 0.0, size=spec.compact_k, fill_value=Nd)[0]
            )
            wh_act = jnp.pad(wh, (0, 1))[idx]
            Yw = Y_pad[cols[:, None], idx[None, :]] * wh_act[None, :]
            return jnp.matmul(Yw, Yw.T, precision=prec), nnz

        grams, nnzs = lax.map(
            build_compact,
            (spec.win_colors, spec.win_x0, spec.win_x1, spec.win_y0, spec.win_y1),
            batch_size=min(spec.win_batch, spec.win_colors.shape[0]),
        )
        return grams, jnp.any(nnzs > spec.compact_k)

    def build_masked(inp):
        cols, x0, x1, y0, y1 = inp
        wh = _smooth_halo_half_weights(
            ux_c, uy_c, x0, x1, y0, y1, spec.r_in, spec.r_out,
        ).astype(dtype)
        Yw = Y[cols, :] * wh[None, :]
        return jnp.matmul(Yw, Yw.T, precision=prec)

    grams = lax.map(
        build_masked,
        (spec.win_colors, spec.win_x0, spec.win_x1, spec.win_y0, spec.win_y1),
        batch_size=min(spec.win_batch, spec.win_colors.shape[0]),
    )
    return grams, jnp.asarray(False)


def chromatic_overlap_logdet_ratio(
    model,
    op_data,
    bbox,
    reg_data,
    lam: Array,
    spec: ChromaticOverlapSpec,
    *,
    beta_active=None,
    return_overflow: bool = False,
):
    """Evaluate ChromaticOverlap log|A_s| - log|lambda R| via Inclusion-Exclusion."""
    Y = _build_color_map_and_forward(model, op_data, spec.color_stride)
    ux_c, uy_c = _fit_grid_coords(model, bbox, beta_active=beta_active)
    dtype = Y.dtype
    grams, overflow = _assemble_grams(Y, ux_c, uy_c, spec)

    diagonal = lam.astype(dtype) * model.reg_builder.diag_R(*bbox, scale=reg_data.scale).astype(dtype)
    bands = tuple(
        (off, b_arr.astype(dtype))
        for off, b_arr in model.reg_builder.scaled_off_diagonal_bands(reg_data, lam)
    )
    priors = _principal_prior_batch(spec.win_pixels, diagonal, bands)
    posts = 0.5 * ((priors + grams) + jnp.swapaxes(priors + grams, -1, -2))

    d_full = jax.vmap(_chol_logdet_diff)(priors, posts)

    def sub_diff(win_idx, sel):
        sub_posts = posts[win_idx[:, None, None], sel[None, :, None], sel[None, None, :]]
        sub_priors = priors[win_idx[:, None, None], sel[None, :, None], sel[None, None, :]]
        return jax.vmap(_chol_logdet_diff)(sub_priors, sub_posts)

    d_top = sub_diff(spec.top_win_idx, spec.sel_top)
    d_left = sub_diff(spec.left_win_idx, spec.sel_left)
    d_corner = sub_diff(spec.corner_win_idx, spec.sel_corner)
    ratio = jnp.sum(d_full) - jnp.sum(d_top) - jnp.sum(d_left) + jnp.sum(d_corner)
    if return_overflow:
        return ratio, overflow
    return ratio


# ---------------------------------------------------------------------------
# 3. FastSLQ (Parallel Cyclic Reduction + Full-vmap 2D Signed-Probing SLQ)
# ---------------------------------------------------------------------------

class FastSLQSpec(NamedTuple):
    n: int
    reg_type: str
    stride: int
    lanczos_steps: int
    probes_cr: Array
    physical_mask: Array | None
    cr_prior_2nd: Array | None
    unit_logdet_r: float
    is_adaptive_fixed: bool


def prepare_fast_slq(
    model,
    *,
    stride: int = 3,
    lanczos_steps: int = 12,
    seed: int = 42,
    fixed_scale: Array | None = None,
) -> FastSLQSpec:
    """Precompute 2D signed sublattice probes and optional 2nd-order F64 prior pivots."""
    n = int(model.sim_obj.source_n)
    n_src = n * n
    reg_type = str(model.reg_type)
    raw_probes = jnp.asarray(
        make_2d_probing_vectors(n, int(stride), signed=True, seed=int(seed)),
        dtype=jnp.float32,
    )
    physical_mask = None
    cr_prior_2nd = None

    if reg_type == "first-order":
        perm = cr_permutation(n, n)
        probes_cr = raw_probes[:, perm]
    elif reg_type == "second-order":
        pad = n * (n % 2)
        perm = cr_permutation((n + 1) // 2, 2 * n)
        padded = jnp.pad(raw_probes, ((0, 0), (0, pad)))
        probes_cr = padded[:, perm]
        physical_mask = jnp.asarray(perm < n_src, dtype=jnp.bool_)
        scale_np = None if fixed_scale is None else np.asarray(fixed_scale, dtype=np.float64).reshape(n, n)
        cr_diag = second_order_cr_prior_diagonal_f64(n, scale_np)
        if cr_diag is not None:
            cr_prior_2nd = jnp.asarray(cr_diag, dtype=jnp.float32)
    else:
        raise ValueError(f"FastSLQ prototype expects first- or second-order, got {reg_type!r}")

    unit_ld, _ = unit_uniform_prior_stats(n, reg_type)
    return FastSLQSpec(
        n=n,
        reg_type=reg_type,
        stride=int(stride),
        lanczos_steps=int(lanczos_steps),
        probes_cr=probes_cr,
        physical_mask=physical_mask,
        cr_prior_2nd=cr_prior_2nd,
        unit_logdet_r=float(unit_ld),
        is_adaptive_fixed=adaptive_reg_enabled(model.source_model.adaptive_reg_rho),
    )


def fast_slq_logdet_ratio(
    model,
    op_data,
    reg_data,
    lam: Array,
    spec: FastSLQSpec,
    *,
    bbox=None,
) -> Array:
    """Evaluate FastSLQ log|A_s| - log|lambda R| using full-vmap symmetric Lanczos."""
    if bbox is None:
        bbox = model._fixed_source_bbox
    n = spec.n
    n_src = n * n
    dtype = lam.dtype
    scale = reg_data.scale
    scale_2d = None if scale is None else scale.astype(dtype).reshape(n, n)
    edge_weights = None if scale_2d is None else reg_data.edge_weights
    inv_sqrt_scale = lax.rsqrt(reg_data.scale_factor.astype(dtype))

    d_lfull = model.sim_obj.compute_lumped_data_diagonal(
        op_data, model._prepared.lumped_noise_weights,
    ).astype(dtype)
    normalized = (d_lfull / lam).reshape(n, n) / reg_data.scale_factor.astype(dtype)
    src_op = model.sim_obj.build_source_curvature_operator(
        model.noise_1d, *bbox, lam, reg_data, op_data=op_data,
    )

    if spec.reg_type == "first-order":
        levels, last, diag = factor_first_order_cr(normalized, scale_2d, edge_weights=edge_weights)
        prior_diag = _prior_cr_diagonal(jnp.zeros_like(normalized), scale_2d, edge_weights)
        base_ratio = matched_pivot_logdet_ratio(diag, prior_diag)
        pad = 0
    else:
        levels, last, diag = try_second_order_cr(normalized, scale_2d, edge_weights=edge_weights)
        if spec.cr_prior_2nd is not None and scale_2d is None:
            base_ratio = matched_pivot_logdet_ratio(
                diag, spec.cr_prior_2nd.astype(dtype), mask=spec.physical_mask,
            )
        else:
            physical = spec.physical_mask
            post_ld = 2.0 * jnp.sum(
                jnp.log(jnp.where(physical, diag, jnp.asarray(1.0, dtype=dtype)))
            )
            base_ratio = post_ld - jnp.asarray(spec.unit_logdet_r, dtype=dtype)
        pad = n * (n % 2)

    def mv_cr(v: Array) -> Array:
        x = inv_sqrt_scale * apply_cr_linvT(levels, last, v)[:n_src]
        ax = src_op.matvec(x).astype(dtype) / lam
        data = inv_sqrt_scale * ax
        if pad:
            data = jnp.pad(data, (0, pad))
        return apply_cr_linv(levels, last, data)

    corr = probing_slq_trace_log(
        mv_cr, spec.probes_cr.astype(dtype), spec.lanczos_steps, sum_mode=True,
    )
    return base_ratio + corr
