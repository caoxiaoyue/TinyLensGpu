"""Overlapping principal windows for operator source evidence."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from TinyLensGpu.utils.inversion.regularization import RegData
from ._pixelized_regularization import safe_inv_scale


class _WindowGroup(NamedTuple):
    pixels: Array
    colors: Array
    x0: Array
    x1: Array
    y0: Array
    y1: Array
    top_win_idx: Array
    left_win_idx: Array
    corner_win_idx: Array
    sel_top: Array
    sel_left: Array
    sel_corner: Array


def _window_groups(n: int, tile: int, color_stride: int) -> tuple[_WindowGroup, ...]:
    """Group maximal windows of equal shape, including partial edge tiles."""
    edges = (*range(0, n, tile), n)
    if len(edges) <= 3:
        # One maximal window already covers the entire source grid.
        return ()

    nodes = np.arange(n * n, dtype=np.int32).reshape(n, n)
    groups = defaultdict(list)
    for row in range(len(edges) - 2):
        for col in range(len(edges) - 2):
            y0, y1 = edges[row], edges[row + 2]
            x0, x1 = edges[col], edges[col + 2]
            pixels = nodes[y0:y1, x0:x1]
            yy_g, xx_g = np.meshgrid(
                np.arange(y0, y1, dtype=np.int32),
                np.arange(x0, x1, dtype=np.int32),
                indexing="ij",
            )
            colors = (yy_g % color_stride) * color_stride + (xx_g % color_stride)
            groups[pixels.shape].append(
                (pixels.ravel(), colors.ravel(), x0, x1 - 1, y0, y1 - 1, row > 0, col > 0)
            )

    windows = []
    for shape, entries in groups.items():
        pix_list, col_list, x0_list, x1_list, y0_list, y1_list = [], [], [], [], [], []
        top_idx, left_idx, corner_idx = [], [], []
        for idx, (pix, col, x0, x1, y0, y1, has_top, has_left) in enumerate(entries):
            pix_list.append(pix)
            col_list.append(col)
            x0_list.append(x0)
            x1_list.append(x1)
            y0_list.append(y0)
            y1_list.append(y1)
            if has_top:
                top_idx.append(idx)
            if has_left:
                left_idx.append(idx)
            if has_top and has_left:
                corner_idx.append(idx)

        local = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
        selectors = (local[:tile, :], local[:, :tile], local[:tile, :tile])
        windows.append(
            _WindowGroup(
                pixels=jnp.asarray(np.stack(pix_list), dtype=jnp.int32),
                colors=jnp.asarray(np.stack(col_list), dtype=jnp.int32),
                x0=jnp.asarray(x0_list, dtype=jnp.int32),
                x1=jnp.asarray(x1_list, dtype=jnp.int32),
                y0=jnp.asarray(y0_list, dtype=jnp.int32),
                y1=jnp.asarray(y1_list, dtype=jnp.int32),
                top_win_idx=jnp.asarray(top_idx, dtype=jnp.int32),
                left_win_idx=jnp.asarray(left_idx, dtype=jnp.int32),
                corner_win_idx=jnp.asarray(corner_idx, dtype=jnp.int32),
                sel_top=jnp.asarray(selectors[0].ravel(), dtype=jnp.int32),
                sel_left=jnp.asarray(selectors[1].ravel(), dtype=jnp.int32),
                sel_corner=jnp.asarray(selectors[2].ravel(), dtype=jnp.int32),
            )
        )
    return tuple(windows)


def _estimate_psf_radius_pixels(psf_kernel: Array) -> float:
    """Estimate effective PSF footprint radius in native image pixels."""
    if isinstance(psf_kernel, jax.core.Tracer):
        h, w = psf_kernel.shape
        return 0.5 * float(max(h - 1, w - 1))

    psf = np.abs(np.asarray(psf_kernel, dtype=np.float64))
    h, w = psf.shape
    total = float(np.sum(psf))
    peak = float(np.max(psf))
    if not (np.isfinite(total) and total > 0.0 and peak > 0.0):
        return 0.0

    ay, ax = (h - 1) // 2, (w - 1) // 2
    yy, xx = np.indices(psf.shape)
    dy = yy - ay
    dx = xx - ax
    sigma_y = math.sqrt(float(np.sum(psf * (dy * dy)) / total))
    sigma_x = math.sqrt(float(np.sum(psf * (dx * dx)) / total))
    sigma_pix = max(sigma_x, sigma_y)

    nz = psf > (1.0e-6 * peak)
    r_support = (
        float(max(int(np.max(np.abs(dy[nz]))), int(np.max(np.abs(dx[nz])))))
        if np.any(nz)
        else 0.0
    )
    core = psf > (1.0e-3 * peak)
    r_support_core = (
        float(max(int(np.max(np.abs(dy[core]))), int(np.max(np.abs(dx[core])))))
        if np.any(core)
        else 0.0
    )
    return min(r_support, max(sigma_pix, 0.35 * r_support_core))


def _concrete_bbox(bbox) -> tuple[float, float, float, float] | None:
    if bbox is None or any(isinstance(v, jax.core.Tracer) for v in bbox):
        return None
    try:
        vals = tuple(float(np.asarray(v)) for v in bbox)
    except (TypeError, ValueError):
        return None
    if len(vals) != 4 or not all(math.isfinite(v) for v in vals):
        return None
    if vals[1] <= vals[0] or vals[3] <= vals[2]:
        return None
    return vals


def _clamp_grid_coords(bx: Array, by: Array, bbox, n: int) -> tuple[Array, Array]:
    """Convert source-plane coordinates to clamped continuous source-grid indices."""
    grid = getattr(bbox, "grid", None)
    if grid is not None:
        # Periodic colors and tile edges live in computational coordinates.
        return (
            (n - 1) * jnp.clip(grid.x_map.forward(bx), 0, 1),
            (n - 1) * jnp.clip(grid.y_map.forward(by), 0, 1),
        )
    xmin, xmax, ymin, ymax = bbox
    scale = float(max(n - 1, 1))
    dx = (xmax - xmin) / scale
    dy = (ymax - ymin) / scale
    max_idx = float(n - 1)
    ux_c = jnp.clip((bx - xmin) / dx, 0.0, max_idx)
    uy_c = jnp.clip((by - ymin) / dy, 0.0, max_idx)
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
    if math.isinf(r_out) or r_out >= 1.0e5 or math.isinf(r_in) or r_in >= 1.0e5:
        return jnp.ones(jnp.broadcast_shapes(ux_c.shape, x0.shape), dtype=dtype)

    x0_f = jnp.asarray(x0, dtype=dtype)
    x1_f = jnp.asarray(x1, dtype=dtype)
    y0_f = jnp.asarray(y0, dtype=dtype)
    y1_f = jnp.asarray(y1, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    dx = jnp.maximum(zero, jnp.maximum(x0_f - ux_c, ux_c - x1_f))
    dy = jnp.maximum(zero, jnp.maximum(y0_f - uy_c, uy_c - y1_f))

    if r_out <= 0.0:
        return ((dx <= zero) & (dy <= zero)).astype(dtype)
    if r_out <= r_in:
        r_in_f = jnp.asarray(r_in, dtype=dtype)
        return ((dx <= r_in_f) & (dy <= r_in_f)).astype(dtype)

    inv_span = jnp.asarray(1.0 / max(r_out - r_in, 1.0e-6), dtype=dtype)
    r_in_f = jnp.asarray(r_in, dtype=dtype)
    tx = jnp.clip((dx - r_in_f) * inv_span, 0.0, 1.0)
    ty = jnp.clip((dy - r_in_f) * inv_span, 0.0, 1.0)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    pi = jnp.asarray(math.pi, dtype=dtype)
    wx = half * (one + jnp.cos(pi * tx))
    wy = half * (one + jnp.cos(pi * ty))
    return wx * wy


def _principal_prior_batch(
    pixels_batch: Array,
    diagonal: Array,
    bands: tuple[tuple[int, Array], ...],
) -> Array:
    """Assemble batched principal prior blocks for a group of equal-shape windows."""
    dtype = diagonal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    row = pixels_batch[:, :, None]
    col = pixels_batch[:, None, :]
    first = jnp.minimum(row, col)
    distance = jnp.abs(row - col)
    prior = jnp.where(row == col, diagonal[first], zero)
    for offset, band in bands:
        prior = prior + jnp.where(distance == offset, band[first], zero)
    return 0.5 * (prior + jnp.swapaxes(prior, -1, -2))


def _chol_logdet_diff(prior: Array, posterior: Array) -> Array:
    """Compute log|posterior| - log|prior| via Cholesky diagonals."""
    p_sym = 0.5 * (prior + prior.T)
    q_sym = 0.5 * (posterior + posterior.T)
    lp = jnp.diag(jnp.linalg.cholesky(p_sym))
    lq = jnp.diag(jnp.linalg.cholesky(q_sym))
    return 2.0 * jnp.sum(jnp.log(lq) - jnp.log(lp))


def _group_ie_diff(
    group: _WindowGroup,
    grams: Array,
    diagonal: Array,
    bands: tuple[tuple[int, Array], ...],
    dtype,
) -> Array:
    """Evaluate 4-batch vectorized Inclusion-Exclusion logdet difference for one group."""
    priors = _principal_prior_batch(group.pixels, diagonal, bands)
    grams_cast = grams.astype(dtype)
    posts = 0.5 * ((priors + grams_cast) + jnp.swapaxes(priors + grams_cast, -1, -2))
    d_full = jnp.sum(jax.vmap(_chol_logdet_diff)(priors, posts))

    def sub_diff(win_idx: Array, sel: Array) -> Array:
        if win_idx.size == 0:
            return jnp.zeros((), dtype=dtype)
        sub_posts = posts[win_idx[:, None, None], sel[None, :, None], sel[None, None, :]]
        sub_priors = priors[win_idx[:, None, None], sel[None, :, None], sel[None, None, :]]
        return jnp.sum(jax.vmap(_chol_logdet_diff)(sub_priors, sub_posts))

    d_top = sub_diff(group.top_win_idx, group.sel_top)
    d_left = sub_diff(group.left_win_idx, group.sel_left)
    d_corner = sub_diff(group.corner_win_idx, group.sel_corner)
    return d_full - d_top - d_left + d_corner


class OverlapLogdet:
    """Compute source log determinant differences via ChromaticOverlap or exact fallbacks."""

    def __init__(
        self,
        simulator,
        builder,
        noise: Array,
        block_size: int,
        *,
        fixed_geometry=None,
        initial_bbox=None,
    ):
        self._simulator = simulator
        self._builder = builder
        self._noise = noise
        self._n = int(simulator.source_n)
        self._n_source = int(simulator.n_source_pixels)
        self._tile = int(block_size)
        self._response = simulator.psf_response
        self._n_fit = int(self._response.n_fit)

        n = self._n
        tile = self._tile
        edges = (*range(0, n, tile), n)
        if len(edges) <= 3:
            self._color_stride = n
            self._unmasked = True
            self._r_in = math.inf
            self._r_out = math.inf
            self._windows: tuple[_WindowGroup, ...] = ()
            self._color_table = None
            self._assembly = "masked_gemm"
            self._compact_k = max(128, ((self._n_fit + 127) // 128) * 128)
        else:
            calib_bbox = _concrete_bbox(
                fixed_geometry[0] if fixed_geometry is not None else initial_bbox
            )
            if calib_bbox is None:
                try:
                    bx_seed, by_seed = simulator.ray_trace_seed()
                    inferred = simulator._infer_and_fix_bbox(bx_seed, by_seed)
                    calib_bbox = _concrete_bbox(inferred)
                except Exception:
                    calib_bbox = None

            if calib_bbox is not None:
                source_dx = (calib_bbox[1] - calib_bbox[0]) / float(max(n - 1, 1))
                scale_ratio = float(simulator.sim_config.dpix) / source_dx
            else:
                scale_ratio = max(1.0, float(n) / float(max(simulator.image_shape)))

            r_psf_pix = _estimate_psf_radius_pixels(simulator.psf_kernel)
            r_psf_src = r_psf_pix * scale_ratio
            r_out_max = max(3.0, min(max(6.0, 0.8 * tile), 0.15 * n))
            r_out = min(r_out_max, max(2.0, 1.05 * r_psf_src + 0.4))
            r_in = 0.55 * r_out
            p_raw = 2 * tile + math.ceil(2.0 * r_out) + 2

            if p_raw >= n:
                self._color_stride = n
                self._unmasked = True
                self._r_in = math.inf
                self._r_out = math.inf
            else:
                self._color_stride = int(p_raw)
                self._unmasked = False
                self._r_in = float(r_in)
                self._r_out = float(r_out)

            self._windows = _window_groups(n, tile, self._color_stride)
            p = self._color_stride
            s_idx = np.arange(self._n_source, dtype=np.int32)
            sy, sx = s_idx // n, s_idx % n
            color_np = (sy % p) * p + (sx % p)
            self._color_table = jnp.asarray(np.append(color_np, p * p), dtype=jnp.int32)
            self._assembly, self._compact_k = self._select_assembly_strategy(
                fixed_geometry, calib_bbox,
            )

        self._fixed_grams = None
        self._fixed_overflow = None
        self._fixed_cache_key = None
        if fixed_geometry is not None:
            bbox, mapping = fixed_geometry
            dtype = jnp.result_type(
                jnp.float32, mapping.weights, self._noise, self._simulator.psf_kernel,
            )
            if self._windows:
                self._fixed_grams, self._fixed_overflow = self._assemble_all_group_grams(
                    mapping, bbox, dtype,
                )
            else:
                self._fixed_grams = (self._full_gram(bbox, mapping, dtype),)
                self._fixed_overflow = jnp.asarray(False)
            self._fixed_cache_key = (self._assembly, self._compact_k, dtype)

    def _max_active_pixels(self, ux_c: Array, uy_c: Array) -> int:
        max_nnz = 0
        for group in self._windows:
            wh_all = _smooth_halo_half_weights(
                ux_c[None, :],
                uy_c[None, :],
                group.x0[:, None],
                group.x1[:, None],
                group.y0[:, None],
                group.y1[:, None],
                self._r_in,
                self._r_out,
            )
            group_max = int(np.asarray(jnp.max(jnp.sum(wh_all > 0.0, axis=1))))
            if group_max > max_nnz:
                max_nnz = group_max
        return max_nnz

    def _select_assembly_strategy(
        self,
        fixed_geometry,
        calib_bbox: tuple[float, float, float, float] | None,
    ) -> tuple[str, int]:
        n_fit = self._n_fit
        aligned_n_fit = max(128, ((n_fit + 127) // 128) * 128)
        if self._unmasked or n_fit <= 512:
            return "masked_gemm", aligned_n_fit

        n = self._n
        ext_side = min(float(n), 2.0 * self._tile + 2.0 * self._r_out)
        area_frac = (ext_side / float(n)) ** 2
        geom_est = int(math.ceil(min(float(n_fit), max(128.0, 2.5 * area_frac * n_fit))))

        raw_k = geom_est
        if fixed_geometry is not None:
            bbox, mapping = fixed_geometry
            ux_c, uy_c = self._fit_grid_coords(mapping, bbox)
            raw_k = max(1, self._max_active_pixels(ux_c, uy_c))
        elif calib_bbox is not None:
            try:
                bx, by = self._simulator.phys_model.deflection(
                    x=self._simulator.image_x_active,
                    y=self._simulator.image_y_active,
                )
                if not isinstance(bx, jax.core.Tracer) and not isinstance(by, jax.core.Tracer):
                    ux_c, uy_c = _clamp_grid_coords(bx, by, calib_bbox, n)
                    max_nnz_init = self._max_active_pixels(ux_c, uy_c)
                    raw_k = max(geom_est, int(math.ceil(1.6 * max_nnz_init)))
            except Exception:
                raw_k = geom_est

        compact_k = max(128, ((int(raw_k) + 127) // 128) * 128)
        if compact_k >= int(0.75 * n_fit):
            return "masked_gemm", compact_k
        return "compact_gemm", compact_k

    def _build_color_map_and_forward(self, mapping, dtype) -> Array:
        """Scatter colored source columns and run one batched FFT PSF convolution."""
        p = self._color_stride
        C = p * p
        n_src = self._n_source
        if mapping.w_perm is not None and mapping.i_perm is not None:
            w_perm = mapping.w_perm.astype(dtype)
            valid = (mapping.i_perm >= 0) & (mapping.i_perm < n_src)
            safe_idx = jnp.where(valid, mapping.i_perm, n_src)
            c_perm = self._color_table[safe_idx]
            n_render = int(w_perm.shape[0])
            r_ids = jnp.broadcast_to(
                jnp.arange(n_render, dtype=jnp.int32)[:, None], c_perm.shape,
            )
            cols = jnp.zeros((C, n_render), dtype=dtype).at[
                c_perm.ravel(), r_ids.ravel()
            ].add(w_perm.ravel(), mode="drop")
            convolved = self._response.forward(cols)
        else:
            valid = (mapping.indices >= 0) & (mapping.indices < n_src)
            safe_idx = jnp.where(valid, mapping.indices, n_src)
            c_idx = self._color_table[safe_idx]
            convolved = self._response.convolved_columns(
                mapping.weights.astype(dtype), c_idx, C,
            )
        return convolved / self._noise.astype(dtype)[None, :]

    def _fit_grid_coords(self, mapping, bbox) -> tuple[Array, Array]:
        """Map active fitted pixels to continuous clamped source-grid coordinates."""
        if mapping.beta_x_active is not None and mapping.beta_y_active is not None:
            bx, by = mapping.beta_x_active, mapping.beta_y_active
        else:
            bx, by = self._simulator.phys_model.deflection(
                x=self._simulator.image_x_active,
                y=self._simulator.image_y_active,
            )
        return _clamp_grid_coords(bx, by, bbox, self._n)

    def _assemble_all_group_grams(
        self,
        mapping,
        bbox,
        dtype,
    ) -> tuple[tuple[Array, ...], Array]:
        """Build colored forward map and assemble window Grams for all window groups."""
        if self._unmasked:
            # One color per pixel would materialize the entire image design.
            # Render only a window at a time, also during reverse mode.
            def render(pixel):
                basis = jax.nn.one_hot(pixel, self._n_source, dtype=dtype)
                return self._simulator.forward_model(basis, *bbox, op_data=mapping)

            @jax.checkpoint
            def window_gram(pixels):
                panel = jax.vmap(render)(pixels) / self._noise.astype(dtype)
                return jnp.matmul(panel, panel.T, precision=lax.Precision.HIGHEST)

            grams = tuple(lax.map(window_gram, group.pixels) for group in self._windows)
            return grams, jnp.asarray(False)

        Y = self._build_color_map_and_forward(mapping, dtype)
        ux_c, uy_c = self._fit_grid_coords(mapping, bbox)
        grams_list = []
        overflow = jnp.asarray(False)
        for group in self._windows:
            grams, group_ovf = self._assemble_group_grams(
                group, Y, ux_c, uy_c, dtype,
            )
            grams_list.append(grams)
            overflow = overflow | group_ovf
        return tuple(grams_list), overflow

    def _assemble_group_grams(
        self,
        group: _WindowGroup,
        Y: Array,
        ux_c: Array,
        uy_c: Array,
        dtype,
    ) -> tuple[Array, Array]:
        """Assemble `(n_win, M, M)` Gram matrices and runtime overflow flag for a group."""
        n_win = int(group.colors.shape[0])
        win_size = int(group.colors.shape[1])
        win_batch = 8 if win_size > 100 else 16
        batch_size = min(win_batch, n_win)
        prec = (
            lax.Precision.HIGHEST
            if (self._unmasked or jnp.dtype(dtype) == jnp.float64)
            else lax.Precision.DEFAULT
        )

        if self._assembly == "compact_gemm":
            Nd = int(Y.shape[1])
            compact_k = int(self._compact_k)
            Y_pad = jnp.pad(Y, ((0, 0), (0, 1)))

            def build_compact(inp):
                cols, x0, x1, y0, y1 = inp
                wh = _smooth_halo_half_weights(
                    ux_c, uy_c, x0, x1, y0, y1, self._r_in, self._r_out,
                ).astype(dtype)
                nnz = jnp.sum(wh > 0.0)
                idx = lax.stop_gradient(
                    jnp.nonzero(wh > 0.0, size=compact_k, fill_value=Nd)[0]
                )
                wh_act = jnp.pad(wh, (0, 1))[idx]
                Yw = Y_pad[cols[:, None], idx[None, :]] * wh_act[None, :]
                return jnp.matmul(Yw, Yw.T, precision=prec), nnz

            fn = jax.checkpoint(build_compact, prevent_cse=False) if n_win > batch_size else build_compact
            grams, nnzs = lax.map(
                fn,
                (group.colors, group.x0, group.x1, group.y0, group.y1),
                batch_size=batch_size,
            )
            return grams, jnp.any(nnzs > compact_k)

        def build_masked(inp):
            cols, x0, x1, y0, y1 = inp
            if self._unmasked:
                Yw = Y[cols, :]
            else:
                wh = _smooth_halo_half_weights(
                    ux_c, uy_c, x0, x1, y0, y1, self._r_in, self._r_out,
                ).astype(dtype)
                Yw = Y[cols, :] * wh[None, :]
            return jnp.matmul(Yw, Yw.T, precision=prec)

        fn = jax.checkpoint(build_masked, prevent_cse=False) if n_win > batch_size else build_masked
        grams = lax.map(
            fn,
            (group.colors, group.x0, group.x1, group.y0, group.y1),
            batch_size=batch_size,
        )
        return grams, jnp.asarray(False)

    def _full_gram(self, bbox, mapping, dtype) -> Array:
        """Assemble a full-grid window without storing an image-by-source panel."""
        noise = self._noise.astype(dtype)

        def column(pixel):
            basis = jax.nn.one_hot(pixel, self._n_source, dtype=dtype)
            image = self._simulator.forward_model(basis, *bbox, op_data=mapping)
            return self._simulator.build_rhs(
                image, noise, *bbox, op_data=mapping,
            )

        columns = lax.map(
            jax.checkpoint(column, prevent_cse=False),
            jnp.arange(self._n_source),
            batch_size=min(16, max(1, self._n_source - 1)),
        )
        return 0.5 * (columns + columns.T)

    @staticmethod
    def _principal_prior(pixels, diagonal, off_diagonals):
        return _principal_prior_batch(
            jnp.asarray(pixels)[None, :], diagonal, off_diagonals,
        )[0]

    def __call__(
        self,
        mapping,
        bbox,
        reg_data,
        strength: Array,
        *,
        return_status: bool = False,
    ):
        inv_scale, scale_valid = safe_inv_scale(reg_data.scale)
        dtype = jnp.result_type(
            jnp.float32,
            strength,
            mapping.weights,
            self._noise,
            self._simulator.psf_kernel,
            *((inv_scale,) if inv_scale is not None else ()),
        )
        strength_d = jnp.asarray(strength, dtype=dtype)
        precision = reg_data.scaled_bands
        if precision is None:
            diagonal = strength_d * self._builder.diag_R(scale=None, dtype=dtype)
            raw_bands = self._builder.scaled_off_diagonal_bands(RegData(), strength_d)
        else:
            diagonal = strength_d * precision.diagonal.astype(dtype)
            raw_bands = tuple(
                (offset, strength_d * band)
                for offset, band in precision.flat_bands(self._n)
            )
        bands = tuple((offset, band.astype(dtype)) for offset, band in raw_bands)
        w = None if inv_scale is None else inv_scale.astype(dtype)

        use_cache = (
            self._fixed_grams is not None
            and (self._assembly, self._compact_k, dtype) == self._fixed_cache_key
        )

        if not self._windows:
            gram = (
                self._fixed_grams[0]
                if use_cache
                else self._full_gram(bbox, mapping, dtype)
            ).astype(dtype)
            if w is not None:
                gram = (w[:, None] * gram) * w[None, :]
            prior = self._principal_prior(jnp.arange(self._n_source), diagonal, bands)
            ratio = _chol_logdet_diff(prior, prior + gram)
            ratio = jnp.where(scale_valid, ratio, jnp.asarray(jnp.nan, dtype=dtype))
            if return_status:
                return ratio, jnp.asarray(False)
            return ratio

        if use_cache:
            grams_per_group = self._fixed_grams
            overflow = self._fixed_overflow
        else:
            grams_per_group, overflow = self._assemble_all_group_grams(
                mapping, bbox, dtype,
            )

        def group_diff(group: _WindowGroup, grams: Array) -> Array:
            grams_d = grams.astype(dtype)
            if w is not None:
                w_win = w[group.pixels]
                grams_d = (w_win[:, :, None] * grams_d) * w_win[:, None, :]
            return _group_ie_diff(group, grams_d, diagonal, bands, dtype)

        ratio = sum(
            group_diff(group, grams)
            for group, grams in zip(self._windows, grams_per_group)
        )
        ratio = jnp.where(scale_valid, ratio, jnp.asarray(jnp.nan, dtype=dtype))
        if return_status:
            return ratio, overflow
        return ratio
