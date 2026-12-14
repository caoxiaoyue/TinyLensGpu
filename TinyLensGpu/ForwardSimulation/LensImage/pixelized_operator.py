"""Operator-based (matrix-free) joint pixelized-source forward simulator.

Provides :class:`PixelizedLensOperator`, a drop-in replacement for
:class:`PixelizedLensSimulator` that avoids building the dense (Nd x Ns)
design matrix.  Uses precomputed lens-operator data and JIT-compiled
primitives for efficient matrix-vector products inside PCG.

"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.signal as jsp_signal
from jax import Array

from TinyLensGpu.utils.inversion.spatial_blocks import grouped_gram

from TinyLensGpu.ForwardSimulation.LensImage._source_grid import SourceGridBuilder
from TinyLensGpu.ForwardSimulation.LensImage._pixelized_psf import (
    PSFData,
    PixelizedPSFResponse,
    prepare_permuted_stencil,
    psf_adjoint,
    psf_forward,
    render_source,
    render_source_adjoint,
    render_source_adjoint_permuted,
    render_source_permuted,
)
from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.parametric import bin_image_general
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import (
    validate_unit_lens_light_bases,
)
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import (
    is_pixelized_source_model,
)
from TinyLensGpu.utils.inversion._reg_stencils import (
    first_order_matvec,
    second_order_matvec,
)
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
    RegData,
    map_source_blocks,
)
from TinyLensGpu.utils.curvature_operator import CurvatureOperator

# ==================================================================
# Operator data — precomputed once per bbox, reused across matvecs
# ==================================================================


class LensOperatorData(NamedTuple):
    """Precomputed data for lens mapping operator matvec / rmatvec.

    Stencils are ordered by render subpixel, including the PSF footprint.
    ``w_perm`` and ``i_perm`` store pre-grouped native-pixel stencils with
    unsupported rays redirected to sentinel ``n_source``.
    """
    weights: Array       # (N_render_sub, stencil_width) interpolation weights
    indices: Array       # (N_render_sub, stencil_width) flat source-pixel indices
    n_source: int
    nsub: int
    render_parents: Array | None
    n_render: int
    render_subpixel_groups: Array | None = None
    w_perm: Array | None = None
    i_perm: Array | None = None
    beta_x_active: Array | None = None
    beta_y_active: Array | None = None


class SourceCurvatureData(NamedTuple):
    """Dynamic numerical data for a source-only curvature operator."""

    weights: Array
    indices: Array
    render_parents: Array | None
    psf: PSFData
    noise_variance: Array
    regularization: RegData
    lambda_reg: Array
    render_subpixel_groups: Array | None = None
    w_perm: Array | None = None
    i_perm: Array | None = None


class SourceCurvatureSpec(NamedTuple):
    """Hashable source topology used as static JIT metadata."""

    psf_shape: tuple[int, int]
    n_source: int
    nsub: int
    n_render: int
    grid_size: int | None
    regularization_type: str
    z_space: bool = False


class JointCurvatureData(NamedTuple):
    """Dynamic numerical data for joint source/lens-light curvature."""

    source: SourceCurvatureData
    lens_matrix: Array
    lens_light_regularization: Array


class JointCurvatureSpec(NamedTuple):
    """Hashable topology for a joint source/lens-light operator."""

    source: SourceCurvatureSpec


@partial(jax.jit, static_argnames=("spec",))
def _source_curvature_kernel(
    source: Array,
    data: SourceCurvatureData,
    spec: SourceCurvatureSpec,
) -> Array:
    """Apply source curvature in physical ``s``-space or reparameterized ``z``-space."""
    inv_scale = data.regularization.inv_scale if spec.z_space else None
    phys_source = (
        source if inv_scale is None else inv_scale.astype(source.dtype) * source
    )
    fitted = _source_data_forward(phys_source, data, spec)
    data_out = _source_data_adjoint(fitted / data.noise_variance, data, spec)
    if inv_scale is not None:
        data_out = inv_scale.astype(data_out.dtype) * data_out
    return data_out + _source_prior_matvec(source, data, spec)


@partial(jax.jit, static_argnames=("spec",))
def _joint_curvature_kernel(
    x: Array,
    data: JointCurvatureData,
    spec: JointCurvatureSpec,
) -> Array:
    """Apply joint source/lens-light curvature in ``s``-space or ``z``-space."""
    source_spec = spec.source
    n_source = source_spec.n_source
    coeff = x[:n_source]
    lens = x[n_source:]
    inv_scale = (
        data.source.regularization.inv_scale if source_spec.z_space else None
    )
    phys_source = (
        coeff if inv_scale is None else inv_scale.astype(coeff.dtype) * coeff
    )
    fitted = _source_data_forward(phys_source, data.source, source_spec) + data.lens_matrix @ lens
    weighted = fitted / data.source.noise_variance
    data_out = _source_data_adjoint(weighted, data.source, source_spec)
    if inv_scale is not None:
        data_out = inv_scale.astype(data_out.dtype) * data_out
    source_out = data_out + _source_prior_matvec(coeff, data.source, source_spec)
    lens_out = data.lens_matrix.T @ weighted + data.lens_light_regularization * lens
    return jnp.concatenate([source_out, lens_out])


def _source_native_render(
    source: Array,
    data: SourceCurvatureData,
    spec: SourceCurvatureSpec,
) -> Array:
    if data.w_perm is not None and data.i_perm is not None:
        return render_source_permuted(source, data.w_perm, data.i_perm)
    return render_source(
        source, data.weights, data.indices, data.render_parents, spec.nsub, spec.n_render,
        data.render_subpixel_groups,
    )


def _source_data_forward(
    source: Array,
    data: SourceCurvatureData,
    spec: SourceCurvatureSpec,
) -> Array:
    brightness = _source_native_render(source, data, spec)
    return psf_forward(brightness, data.psf, spec.psf_shape)


def _source_data_adjoint(
    weighted_active: Array,
    data: SourceCurvatureData,
    spec: SourceCurvatureSpec,
) -> Array:
    brightness_adj = psf_adjoint(weighted_active, data.psf, spec.psf_shape)
    if data.w_perm is not None and data.i_perm is not None:
        return render_source_adjoint_permuted(
            brightness_adj, data.w_perm, data.i_perm, spec.n_source,
        )
    return render_source_adjoint(
        brightness_adj,
        data.weights, data.indices, data.render_parents, spec.nsub, spec.n_source,
    )


# ==================================================================
# JIT-compiled operator primitives  (no ``self`` — pure array args)
# ==================================================================


def _weighted_first_order_matvec_jit(
    s: Array,
    scale: Array | None,
    n: int,
) -> Array:
    """Congruence symmetric first-order ``D * Q0_1st_sym * D @ s``."""
    scale_2d = None if scale is None else scale.reshape(n, n)
    return first_order_matvec(s.reshape(n, n), scale_2d).ravel()


def _weighted_second_order_matvec_jit(
    s: Array,
    scale: Array | None,
    n: int,
) -> Array:
    """Congruence symmetric second-order ``D * Q0_2nd_sym * D @ s``."""
    scale_2d = None if scale is None else scale.reshape(n, n)
    return second_order_matvec(s.reshape(n, n), scale_2d).ravel()


def _source_prior_matvec(s: Array, data: SourceCurvatureData, spec: SourceCurvatureSpec) -> Array:
    """Apply the source prior in the same coordinate space as ``spec.z_space``."""
    reg = data.regularization
    if reg.scaled_bands is not None:
        return data.lambda_reg * reg.prior_matvec(s, z_space=spec.z_space)
    scale = None if spec.z_space else reg.scale
    n, reg_type = spec.grid_size, spec.regularization_type
    if reg_type == "zero-order":
        if scale is not None:
            d = scale.astype(s.dtype)
            reg_term = (d * d) * s
        else:
            reg_term = s
    elif reg_type == "first-order":
        reg_term = _weighted_first_order_matvec_jit(s, scale, n)
    elif reg_type == "second-order":
        reg_term = _weighted_second_order_matvec_jit(s, scale, n)
    else:
        raise ValueError(f"Unsupported reg_type for operator backend: {reg_type!r}")
    return data.lambda_reg * reg_term


def _exact_grouped_data_diagonal(
    w_rows: Array,
    i_rows: Array,
    noise_weights: Array,
    n_source: int,
) -> Array:
    """Compute exact ``diag(S^T diag(noise_weights) S)`` from per-render-pixel rows.

    Each row of ``(w_rows, i_rows)`` stores one native render pixel's linear
    stencil weights and source indices (with duplicate source indices possible
    when ``nsub > 1`` merges multiple subpixels). Duplicate source indices
    within each row are summed before squaring so ``S_{p, j}^2 = (sum w)^2``.
    """
    dtype = jnp.result_type(w_rows, noise_weights)
    if i_rows.shape[0] == 0 or i_rows.shape[1] == 0:
        return jnp.zeros(n_source, dtype=dtype)
    w_rows = w_rows.astype(dtype)
    nw = noise_weights.astype(dtype)
    valid = (i_rows >= 0) & (i_rows < n_source)
    w_safe = jnp.where(valid, w_rows, jnp.asarray(0.0, dtype=dtype))
    i_safe = jnp.where(valid, i_rows, jnp.asarray(n_source, dtype=i_rows.dtype))

    i_sorted, w_sorted = jax.lax.sort_key_val(i_safe, w_safe, dimension=1)

    def _combine(left, right):
        k_l, v_l = left
        k_r, v_r = right
        return k_r, v_r + jnp.where(k_l == k_r, v_l, jnp.asarray(0.0, dtype=dtype))

    _, acc = jax.lax.associative_scan(_combine, (i_sorted, w_sorted), axis=1)
    is_last = jnp.concatenate(
        [
            i_sorted[:, :-1] != i_sorted[:, 1:],
            jnp.ones((i_sorted.shape[0], 1), dtype=bool),
        ],
        axis=1,
    )
    run_sum = jnp.where(is_last, acc, jnp.asarray(0.0, dtype=dtype))
    contrib = ((run_sum * run_sum) * nw[:, None]).ravel()
    return jnp.zeros(n_source, dtype=dtype).at[i_sorted.ravel()].add(
        contrib, mode="drop",
    )


@partial(jax.jit, static_argnames=("fft_shape", "n_source", "block_size"))
def _full_data_diagonal(w_perm, i_perm, noise_1d, slots, kernel, fft_shape, n_source,
                        rank=None, block_size=1):
    height, width = fft_shape
    lookup = jnp.full(height * width, slots.render_slots.size, dtype=jnp.int32)
    lookup = lookup.at[slots.render_slots].set(
        jnp.arange(slots.render_slots.size, dtype=jnp.int32)
    )
    ky, kx = jnp.indices(kernel.shape, dtype=jnp.int32).reshape(2, -1)
    chunk = max(1, min(slots.fit_slots.size, 65536 // (kernel.size * w_perm.shape[1] * block_size)))
    pad = (-slots.fit_slots.size) % chunk

    def accumulate(total, inputs):
        fitted, ivar = inputs
        y, x = jnp.divmod(fitted[:, None], width)
        # Wrap padded canvas coordinates as in the FFT convolution.
        render = lookup[((y - ky) % height) * width + (x - kx) % width]
        weights = w_perm.at[render].get(mode="fill", fill_value=0)
        indices = i_perm.at[render].get(mode="fill", fill_value=n_source)
        weights = weights * kernel.reshape(1, -1, 1)
        rows = weights.reshape(chunk, -1), indices.reshape(chunk, -1)
        if rank is None:
            diagonal = _exact_grouped_data_diagonal(*rows, ivar, n_source)
        else:
            diagonal = grouped_gram(*rows, ivar, rank, block_size)
        return total + diagonal, None

    inputs = tuple(jnp.pad(v, (0, pad)).reshape(-1, chunk)
                   for v in (slots.fit_slots, 1 / noise_1d**2))
    dtype = jnp.result_type(w_perm, kernel, noise_1d)
    shape = n_source if rank is None else (
        (n_source + block_size - 1) // block_size, block_size, block_size
    )
    initial = jnp.zeros(shape, dtype=dtype)
    return jax.lax.scan(accumulate, initial, inputs)[0]


def _lumped_grouped_data_diagonal(
    w_rows: Array,
    i_rows: Array,
    lumped_noise_weights: Array,
    n_source: int,
) -> Array:
    """Compute Cauchy-Schwarz lumped ``D_lfull`` from per-render-pixel rows.

    Each row of ``(w_rows, i_rows)`` stores one native render pixel's linear
    stencil weights and source indices.
    """
    lumped_noise_weights = jnp.asarray(lumped_noise_weights)
    dtype = jnp.result_type(w_rows, lumped_noise_weights)
    if i_rows.shape[0] == 0 or i_rows.shape[1] == 0:
        return jnp.zeros(n_source, dtype=dtype)
    valid = (i_rows >= 0) & (i_rows < n_source)
    w_safe = jnp.where(
        valid, w_rows, jnp.asarray(0.0, dtype=w_rows.dtype),
    ).astype(dtype)
    abs_w = jnp.abs(w_safe)
    i_safe = jnp.where(valid, i_rows, jnp.asarray(n_source, dtype=i_rows.dtype))
    row_sum = jnp.sum(abs_w, axis=1)
    pixel_factor = row_sum * lumped_noise_weights.astype(dtype)
    contrib = (abs_w * pixel_factor[:, None]).ravel()
    return jnp.zeros(n_source, dtype=dtype).at[i_safe.ravel()].add(
        contrib, mode="drop",
    )


# ==================================================================
# Main class
# ==================================================================


class PixelizedLensOperator:
    """Matrix-free simulator for a pixelized source and optional lens light.

    Parameters
    ----------
    phys_model : PhysicalModel
        Model with lens mass and exactly one pixelized source.
    sim_config : SimulatorConfig
        Image grid, PSF, mask, and subsampling configuration.
    """

    def __init__(
        self,
        phys_model: PhysicalModel,
        sim_config: SimulatorConfig,
    ) -> None:
        self.phys_model = phys_model
        self.sim_config = sim_config
        self.nsub = int(sim_config.nsub)

        n_pixelized = sum(
            is_pixelized_source_model(s) for s in phys_model.source_light
        )
        if n_pixelized != len(phys_model.source_light):
            raise ValueError("PixelizedLensOperator does not support a parametric source")
        if n_pixelized != 1:
            raise ValueError("PixelizedLensOperator requires a single pixelized source")

        source = phys_model.source_light[0]
        self.source_model = source
        _reg_type = str(source.regularization_type)
        if _reg_type not in ("zero-order", "first-order", "second-order"):
            raise ValueError(
                f"PixelizedLensOperator only supports finite-difference "
                f"regularization types (zero-order, first-order, second-order), "
                f"got {_reg_type!r}."
            )
        self.reg_type = _reg_type
        self.grid_builder = SourceGridBuilder(source, sim_config)
        self.source_n = source.n
        self.n_source_pixels = source.n_nodes if source.n is None else int(source.n) ** 2

        self.n_lens_light = len(phys_model.lens_light)
        self.has_lens_light = self.n_lens_light > 0
        validate_unit_lens_light_bases(phys_model)

        self.image_shape = tuple(sim_config.mask.shape)
        H, W = self.image_shape
        self.n_full_pixels = H * W

        self.mask = jnp.asarray(sim_config.mask, dtype=bool)
        self.active_mask = ~self.mask
        self.flat_indices = jnp.flatnonzero(self.active_mask.ravel())
        self.n_active = int(self.flat_indices.shape[0])

        self.image_x_active = jnp.asarray(sim_config.xgrid)[self.active_mask]
        self.image_y_active = jnp.asarray(sim_config.ygrid)[self.active_mask]
        self.psf_kernel = jnp.asarray(sim_config.psf_kernel)
        self._psf_response = PixelizedPSFResponse(sim_config.mask, self.psf_kernel, self.nsub)
        self._render_coords = self._psf_response.ray_coordinates(sim_config)
        self._render_native_coords = (
            sim_config.xgrid.ravel()[self._psf_response.render_indices],
            sim_config.ygrid.ravel()[self._psf_response.render_indices],
        )

        # Source seed mask
        self.source_seed_mask = jnp.asarray(sim_config.source_seed_mask, dtype=bool)
        self.seed_active_mask = ~self.source_seed_mask
        if not jnp.all(self.seed_active_mask <= self.active_mask):
            raise ValueError(
                "source_seed_mask active region must be a subset of mask active region."
            )
        self.seed_flat_indices = jnp.flatnonzero(self.seed_active_mask.ravel())
        if self.nsub > 1:
            self.seed_active_mask_sub = jnp.repeat(
                jnp.repeat(self.seed_active_mask, self.nsub, axis=0),
                self.nsub,
                axis=1,
            )
            self.image_x_seed = jnp.asarray(sim_config.xgrid_sub)[self.seed_active_mask_sub]
            self.image_y_seed = jnp.asarray(sim_config.ygrid_sub)[self.seed_active_mask_sub]
        else:
            self.seed_active_mask_sub = self.seed_active_mask
            self.image_x_seed = jnp.asarray(sim_config.xgrid)[self.seed_active_mask]
            self.image_y_seed = jnp.asarray(sim_config.ygrid)[self.seed_active_mask]

        # Optional pre-PSF source support mask (True = explicitly zero pre-PSF mapping)
        raw_support_mask = getattr(sim_config, "source_support_mask", None)
        if raw_support_mask is None:
            self.source_support_mask = None
            self.source_support_active_mask = None
            self._render_support_sub = None
            self._render_support_native = None
        else:
            self.source_support_mask = jnp.asarray(raw_support_mask, dtype=bool)
            if self.source_support_mask.shape != self.image_shape:
                raise ValueError(
                    f"source_support_mask shape {self.source_support_mask.shape} "
                    f"must match mask shape {self.image_shape}."
                )
            self.source_support_active_mask = ~self.source_support_mask
            if self.nsub > 1:
                support_active_sub = jnp.repeat(
                    jnp.repeat(self.source_support_active_mask, self.nsub, axis=0),
                    self.nsub,
                    axis=1,
                )
            else:
                support_active_sub = self.source_support_active_mask
            self._render_support_sub = support_active_sub.ravel()[
                self._psf_response.render_subpixels
            ]
            self._render_support_native = self.source_support_active_mask.ravel()[
                self._psf_response.render_indices
            ]

        self.image_shape_sub = sim_config.subgrid_shape
        self.flat_indices_sub = sim_config.flat_indices
        self.image_x_active_sub = sim_config.xgrid_sub_1d
        self.image_y_active_sub = sim_config.ygrid_sub_1d

        self._source_curvature_spec = SourceCurvatureSpec(
            psf_shape=self._psf_response.fft_shape,
            n_source=self.n_source_pixels,
            nsub=self.nsub,
            n_render=self._psf_response.n_render,
            grid_size=self.source_n,
            regularization_type=self.reg_type,
        )

    @property
    def psf_response(self) -> PixelizedPSFResponse:
        """Shared fitted/rendered image response and source-stencil operations."""
        return self._psf_response

    # ------------------------------------------------------------------
    # Bbox helpers
    # ------------------------------------------------------------------

    def _get_beta_sub_and_seed(self):
        x, y = self._render_coords
        beta_x_sub, beta_y_sub = self.phys_model.deflection(x=x, y=y)
        beta_x_seed, beta_y_seed = self.phys_model.deflection(
            x=self.image_x_seed, y=self.image_y_seed
        )
        return beta_x_sub, beta_y_sub, beta_x_seed, beta_y_seed

    def _infer_and_fix_bbox(self, beta_x_seed, beta_y_seed):
        xmin, xmax, ymin, ymax = self.grid_builder.infer_bbox(
            beta_x_seed, beta_y_seed,
            padding=self.sim_config.source_bbox_padding,
            outlier_frac=self.sim_config.source_bbox_outlier_frac,
        )
        return xmin, xmax, ymin, ymax

    def ray_trace_seed(self) -> tuple[Array, Array]:
        """Ray-trace seed mask pixels to the source plane.

        Returns ``(beta_x_seed, beta_y_seed)`` for all active pixels in the
        source seed mask.
        """
        anchors = self.grid_builder.anchors
        if anchors is not None:
            return self.phys_model.deflection(x=anchors[:, 0], y=anchors[:, 1])
        return self.phys_model.deflection(x=self.image_x_seed, y=self.image_y_seed)

    # ------------------------------------------------------------------
    # Precompute lens-operator data (called ONCE per bbox)
    # ------------------------------------------------------------------

    def grid_diagnostics(self, bbox):
        """Check pre-PSF coverage and capacity on required render rays."""
        mapping = self.grid_builder(bbox, self.ray_trace_seed)
        x, y = self._render_coords
        beta = self.phys_model.deflection(x=x, y=y)
        stats = mapping.diagnostics(*beta, required=self._render_support_sub)
        if self.source_model.regularization_type == "first-order" or self.grid_builder.fixed is None:
            reg = mapping.grid.regularization_diagnostics(mapping.config)
            stats.update(reg)
            stats["valid"] &= ~(reg["reg_candidate_overflow"] | reg["reg_active_overflow"])
        return stats

    def precompute_operator_data(
        self, xmin, xmax, ymin, ymax, *,
        _betas_sub: tuple | None = None,
        _grid=None,
    ) -> LensOperatorData:
        """Ray-trace and compute weights and indices for source interpolation.

        Prepare once per geometry and reuse for all matvecs.

        If ``_betas_sub`` is provided, it must cover the render subpixels in
        their fixed order; the deflection call is then skipped.
        """
        if _betas_sub is not None:
            beta_x_sub, beta_y_sub = _betas_sub
            if beta_x_sub.shape != self._render_coords[0].shape or beta_y_sub.shape != beta_x_sub.shape:
                raise ValueError("Precomputed rays must cover the render subpixels")
        else:
            x, y = self._render_coords
            beta_x_sub, beta_y_sub = self.phys_model.deflection(x=x, y=y)
        grid = _grid if _grid is not None else self.grid_builder((xmin, xmax, ymin, ymax), self.ray_trace_seed)
        weights, indices, support = grid.stencil(
            beta_x_sub, beta_y_sub,
            interpolation=getattr(self.source_model, "interpolation", "bilinear"),
        )
        if self._render_support_sub is not None:
            support = support & self._render_support_sub
            weights = jnp.where(self._render_support_sub[:, None], weights, 0.0)
        w_perm, i_perm = prepare_permuted_stencil(
            weights,
            indices,
            support,
            self._psf_response.render_subpixel_groups,
            self._psf_response.n_render,
            self.nsub,
            self.n_source_pixels,
        )
        beta_x_active = self._psf_response.integrate_render_to_fit(jnp.ravel(beta_x_sub))
        beta_y_active = self._psf_response.integrate_render_to_fit(jnp.ravel(beta_y_sub))
        return LensOperatorData(
            weights=weights,
            indices=indices,
            n_source=self.n_source_pixels,
            nsub=self.nsub,
            render_parents=self._psf_response.render_parents,
            n_render=self._psf_response.n_render,
            render_subpixel_groups=self._psf_response.render_subpixel_groups,
            w_perm=w_perm,
            i_perm=i_perm,
            beta_x_active=beta_x_active,
            beta_y_active=beta_y_active,
        )

    # ------------------------------------------------------------------
    # Forward model (with optional precomputed data)
    # ------------------------------------------------------------------

    def forward_model(
        self, s: Array, xmin, xmax, ymin, ymax,
        op_data: LensOperatorData | None = None,
    ) -> Array:
        """Render, convolve and select the native fitted pixels."""
        if op_data is None:
            op_data = self.precompute_operator_data(xmin, xmax, ymin, ymax)
        s_arr = jnp.asarray(s)
        if op_data.w_perm is not None and op_data.i_perm is not None:
            brightness = render_source_permuted(s_arr, op_data.w_perm, op_data.i_perm)
        else:
            brightness = render_source(
                s_arr, op_data.weights, op_data.indices,
                op_data.render_parents, op_data.nsub, op_data.n_render,
                op_data.render_subpixel_groups,
            )
        return self._psf_response.forward(brightness)

    def build_lens_light_matrix(self) -> Array:
        """Return the PSF-convolved unit-amplitude lens-light basis matrix."""
        if not self.has_lens_light:
            return jnp.zeros((self.n_active, 0), dtype=self.psf_kernel.dtype)
        if self.nsub > 1:
            xgrid = jnp.asarray(self.sim_config.xgrid_sub)
            ygrid = jnp.asarray(self.sim_config.ygrid_sub)
        else:
            xgrid = jnp.asarray(self.sim_config.xgrid)
            ygrid = jnp.asarray(self.sim_config.ygrid)
        images = jnp.stack([
            component.light(x=xgrid, y=ygrid)
            for component in self.phys_model.lens_light
        ], axis=-1)
        if self.nsub > 1:
            images = bin_image_general(images, self.nsub)
        convolved = jax.vmap(
            lambda image: jsp_signal.fftconvolve(
                image, self.psf_kernel, mode="same"
            ),
            in_axes=-1,
            out_axes=-1,
        )(images)
        return convolved.reshape(self.n_full_pixels, self.n_lens_light)[
            self.flat_indices
        ]

    def build_joint_system(
        self,
        noise_1d: Array,
        data_1d: Array,
        xmin,
        xmax,
        ymin,
        ymax,
        lambda_reg: Array,
        reg_data: RegData,
        lens_light_regularization: Array,
        op_data: LensOperatorData | None = None,
        image_adjoint: Array | None = None,
        source_rhs: Array | None = None,
        lens_matrix: Array | None = None,
        *,
        z_space: bool = False,
    ) -> tuple[CurvatureOperator, Array, Array]:
        """Build the joint curvature operator, right-hand side, and lens matrix."""
        source_operator = self.build_source_curvature_operator(
            noise_1d,
            xmin,
            xmax,
            ymin,
            ymax,
            lambda_reg,
            reg_data,
            op_data=op_data,
            z_space=z_space,
        )
        if lens_matrix is None:
            lens_matrix = self.build_lens_light_matrix()
        eps = jnp.asarray(lens_light_regularization, dtype=lens_matrix.dtype)
        joint_data = JointCurvatureData(
            source=source_operator.data,
            lens_matrix=lens_matrix,
            lens_light_regularization=eps,
        )
        joint_operator = CurvatureOperator(
            data=joint_data,
            kernel=_joint_curvature_kernel,
            spec=JointCurvatureSpec(source=source_operator.spec),
            size=self.n_source_pixels + self.n_lens_light,
        )
        if source_rhs is None:
            source_rhs = self.build_rhs(
                data_1d,
                noise_1d,
                xmin,
                xmax,
                ymin,
                ymax,
                op_data=op_data,
                image_adjoint=image_adjoint,
            )
        if z_space and reg_data.inv_scale is not None:
            source_rhs = reg_data.inv_scale.astype(source_rhs.dtype) * source_rhs
        lens_rhs = lens_matrix.T @ (jnp.asarray(data_1d) / (jnp.asarray(noise_1d) ** 2))
        return joint_operator, jnp.concatenate([source_rhs, lens_rhs]), lens_matrix

    def reconstruct_components(
        self, source_pixels: Array, lens_light_intensities: Array,
        xmin, xmax, ymin, ymax,
        op_data: LensOperatorData | None = None,
        lens_matrix: Array | None = None,
    ) -> tuple[Array, Array]:
        """Return active-pixel lensed-source and lens-light images."""
        source_image = self.forward_model(
            source_pixels, xmin, xmax, ymin, ymax, op_data=op_data,
        )
        if lens_matrix is None:
            lens_matrix = self.build_lens_light_matrix()
        lens_image = lens_matrix @ jnp.asarray(lens_light_intensities)
        return source_image, lens_image

    # ------------------------------------------------------------------
    # Right-hand side: b = Mᵀ C⁻¹ d
    # ------------------------------------------------------------------

    def prepare_observation(self, data_1d: Array, noise_1d: Array):
        """Precompute the data adjoint and the preconditioner's noise weights."""
        image_adjoint = self._psf_response.adjoint(data_1d / noise_1d**2)
        return image_adjoint, self._effective_noise_weights(noise_1d)

    def _effective_noise_weights(self, noise_1d):
        return self._psf_response.precision_diagonal(1.0 / noise_1d**2)

    def prepare_lumped_weights(self, noise_1d: Array) -> Array:
        """Precompute Cauchy-Schwarz lumped render precision weights."""
        return self._psf_response.lumped_precision_weights(1.0 / jnp.asarray(noise_1d) ** 2)

    def compute_lumped_data_diagonal(
        self,
        op_data: LensOperatorData,
        lumped_noise_weights: Array,
    ) -> Array:
        """Compute the Cauchy-Schwarz lumped source data diagonal ``D_lfull``.

        Satisfies ``diag(D_lfull) >= M^T C_n^{-1} M`` in Loewner order by
        bounding both the PSF Gram and the interpolation stencil via per-native-
        pixel row-sum absolute-weight lumping consistently across ``w_perm``,
        ``render_subpixel_groups``, and ``render_parents`` paths.
        """
        lumped_noise_weights = jnp.asarray(lumped_noise_weights)
        n_source = (
            self.n_source_pixels
            if isinstance(op_data.n_source, jax.core.Tracer)
            else int(op_data.n_source)
        )
        if op_data.w_perm is not None and op_data.i_perm is not None:
            return _lumped_grouped_data_diagonal(
                op_data.w_perm, op_data.i_perm, lumped_noise_weights, n_source,
            )
        nsub = (
            self.nsub
            if isinstance(op_data.nsub, jax.core.Tracer)
            else int(op_data.nsub)
        )
        m = nsub * nsub
        if nsub == 1:
            return _lumped_grouped_data_diagonal(
                op_data.weights, op_data.indices, lumped_noise_weights, n_source,
            )
        if op_data.render_subpixel_groups is not None:
            n_render = lumped_noise_weights.shape[0]
            row_width = op_data.render_subpixel_groups.shape[1] * op_data.weights.shape[1]
            w_grouped = (op_data.weights[op_data.render_subpixel_groups] / m).reshape(
                n_render, row_width
            )
            i_grouped = op_data.indices[op_data.render_subpixel_groups].reshape(
                n_render, row_width
            )
            return _lumped_grouped_data_diagonal(
                w_grouped, i_grouped, lumped_noise_weights, n_source,
            )
        if op_data.render_parents is None:
            return _lumped_grouped_data_diagonal(
                op_data.weights / m, op_data.indices, lumped_noise_weights, n_source,
            )

        dtype = jnp.result_type(op_data.weights, lumped_noise_weights)
        if op_data.weights.shape[0] == 0 or op_data.weights.shape[1] == 0:
            return jnp.zeros(n_source, dtype=dtype)
        n_render = lumped_noise_weights.shape[0]
        parents = op_data.render_parents
        valid = (op_data.indices >= 0) & (op_data.indices < n_source)
        w_safe = jnp.where(
            valid, op_data.weights, jnp.asarray(0.0, dtype=op_data.weights.dtype),
        )
        abs_w = (jnp.abs(w_safe) / m).astype(dtype)
        i_safe = jnp.where(
            valid, op_data.indices, jnp.asarray(n_source, dtype=op_data.indices.dtype),
        )
        sub_row_sum = jnp.sum(abs_w, axis=1)
        pixel_row_sum = jax.ops.segment_sum(
            sub_row_sum, parents, num_segments=n_render,
        )
        pixel_factor = pixel_row_sum * lumped_noise_weights.astype(dtype)
        contrib = (abs_w * pixel_factor[parents, None]).ravel()
        return jnp.zeros(n_source, dtype=dtype).at[i_safe.ravel()].add(
            contrib, mode="drop",
        )

    def compute_full_data_diagonal(self, op_data, noise_1d, *, rank=None, block_size=1):
        """Exact diagonal or ranked principal blocks of Fᵀ C⁻¹ F including PSF cross terms.

        Gather the render stencils contributing to each fitted pixel on the
        same padded canvas as the FFT. Bound temporary storage by processing
        a chunk of fitted pixels at a time.
        """
        response = self.psf_response
        return _full_data_diagonal(
            op_data.w_perm, op_data.i_perm, noise_1d, response.data,
            response.kernel, response.fft_shape, self.n_source_pixels, rank, block_size,
        )

    def compute_data_diagonal(
        self,
        op_data: LensOperatorData,
        noise_weights: Array,
    ) -> Array:
        """Compute the exact PSF-diagonal source precision ``diag(S^T diag(w) S)``.

        Consistently sums duplicate source-node weights within each native
        render pixel before squaring across ``w_perm`` and fallback paths for
        all ``nsub >= 1``.
        """
        n_source = (
            self.n_source_pixels
            if isinstance(op_data.n_source, jax.core.Tracer)
            else int(op_data.n_source)
        )
        if op_data.w_perm is not None and op_data.i_perm is not None:
            return _exact_grouped_data_diagonal(
                op_data.w_perm, op_data.i_perm, noise_weights, n_source,
            )
        nsub = (
            self.nsub
            if isinstance(op_data.nsub, jax.core.Tracer)
            else int(op_data.nsub)
        )
        m = nsub * nsub
        if nsub == 1:
            return _exact_grouped_data_diagonal(
                op_data.weights, op_data.indices, noise_weights, n_source,
            )
        if op_data.render_subpixel_groups is not None:
            n_render = noise_weights.shape[0]
            row_width = op_data.render_subpixel_groups.shape[1] * op_data.weights.shape[1]
            w_grouped = (op_data.weights[op_data.render_subpixel_groups] / m).reshape(
                n_render, row_width
            )
            i_grouped = op_data.indices[op_data.render_subpixel_groups].reshape(
                n_render, row_width
            )
            return _exact_grouped_data_diagonal(
                w_grouped, i_grouped, noise_weights, n_source,
            )
        if op_data.render_parents is None:
            return _exact_grouped_data_diagonal(
                op_data.weights / m, op_data.indices, noise_weights, n_source,
            )

        dtype = jnp.result_type(op_data.weights, noise_weights)
        if op_data.weights.shape[0] == 0 or op_data.weights.shape[1] == 0:
            return jnp.zeros(n_source, dtype=dtype)
        nw = noise_weights.astype(dtype)
        k_width = op_data.weights.shape[1]
        p_flat = jnp.repeat(op_data.render_parents, k_width)
        i_flat = op_data.indices.ravel()
        w_flat = (op_data.weights.astype(dtype) / m).ravel()
        valid = (i_flat >= 0) & (i_flat < n_source)
        w_safe = jnp.where(valid, w_flat, jnp.asarray(0.0, dtype=dtype))
        i_safe = jnp.where(valid, i_flat, jnp.asarray(n_source, dtype=i_flat.dtype))

        p_s, i_s, w_s = jax.lax.sort((p_flat, i_safe, w_safe), num_keys=2)

        def _combine(left, right):
            pl, il, vl = left
            pr, ir, vr = right
            same = (pl == pr) & (il == ir)
            return pr, ir, vr + jnp.where(same, vl, jnp.asarray(0.0, dtype=dtype))

        _, _, acc = jax.lax.associative_scan(_combine, (p_s, i_s, w_s))
        is_last = jnp.concatenate(
            [
                (p_s[:-1] != p_s[1:]) | (i_s[:-1] != i_s[1:]),
                jnp.ones((1,), dtype=bool),
            ],
            axis=0,
        )
        run_sum = jnp.where(is_last, acc, jnp.asarray(0.0, dtype=dtype))
        contrib = (run_sum * run_sum) * nw[p_s]
        return jnp.zeros(n_source, dtype=dtype).at[i_s].add(
            contrib, mode="drop",
        )

    def build_rhs(
        self,
        data_1d: Array,
        noise_1d: Array,
        xmin,
        xmax,
        ymin,
        ymax,
        op_data: LensOperatorData | None = None,
        image_adjoint: Array | None = None,
    ) -> Array:
        """Compute b = Lᵀ Bᵀ C⁻¹ d, optionally reusing the fixed data adjoint."""
        if op_data is None:
            op_data = self.precompute_operator_data(xmin, xmax, ymin, ymax)
        if image_adjoint is None:
            weighted = jnp.asarray(data_1d) / jnp.asarray(noise_1d)**2
            image_adjoint = self._psf_response.adjoint(weighted)
        if op_data.w_perm is not None and op_data.i_perm is not None:
            return render_source_adjoint_permuted(
                image_adjoint, op_data.w_perm, op_data.i_perm, op_data.n_source,
            )
        return render_source_adjoint(
            image_adjoint, op_data.weights, op_data.indices,
            op_data.render_parents, op_data.nsub, op_data.n_source,
        )

    # ------------------------------------------------------------------
    # A-operator: A(s) = Mᵀ C⁻¹ M s + λ R s   (Ns → Ns)
    # ------------------------------------------------------------------

    def build_source_curvature_operator(
        self,
        noise_1d: Array,
        xmin, xmax, ymin, ymax,
        lambda_reg: Array,
        reg_data: RegData,
        op_data: LensOperatorData | None = None,
        *,
        z_space: bool = False,
    ) -> CurvatureOperator:
        """Build source curvature as a typed JAX PyTree operator."""
        if reg_data.scaled_bands is None and (
            self.source_model.regularization_geometry != "pixel"
            or self.source_model.adaptive_reg_weighting != "node"
        ):
            raise ValueError("Selected source prior requires scaled precision bands.")
        if op_data is None:
            op_data = self.precompute_operator_data(xmin, xmax, ymin, ymax)

        data = SourceCurvatureData(
            weights=op_data.weights,
            indices=op_data.indices,
            render_parents=op_data.render_parents,
            psf=self._psf_response.data,
            noise_variance=jnp.asarray(noise_1d) ** 2,
            regularization=reg_data,
            lambda_reg=jnp.asarray(lambda_reg),
            render_subpixel_groups=op_data.render_subpixel_groups,
            w_perm=op_data.w_perm,
            i_perm=op_data.i_perm,
        )
        spec = self._source_curvature_spec._replace(z_space=bool(z_space))
        return CurvatureOperator(
            data=data,
            kernel=_source_curvature_kernel,
            spec=spec,
            size=self.n_source_pixels,
        )

    def apply_source_data_forward(
        self,
        source: Array,
        data: SourceCurvatureData,
    ) -> Array:
        """Apply the source data forward operator without exposing mapping internals."""
        return _source_data_forward(
            jnp.asarray(source), data, self._source_curvature_spec,
        )

    def apply_source_native_render(self, source: Array, data: SourceCurvatureData) -> Array:
        """Apply the source interpolation and integration before PSF convolution."""
        return _source_native_render(jnp.asarray(source), data, self._source_curvature_spec)

    def apply_source_native_psf(self, brightness: Array, data: SourceCurvatureData) -> Array:
        """Apply the same PSF and fitted-pixel crop to native render vectors."""
        return psf_forward(brightness, data.psf, self._source_curvature_spec.psf_shape)

    def apply_source_data_adjoint(
        self,
        weighted_active: Array,
        data: SourceCurvatureData,
    ) -> Array:
        """Apply the source data adjoint without exposing mapping internals."""
        return _source_data_adjoint(
            jnp.asarray(weighted_active), data, self._source_curvature_spec,
        )

    # ------------------------------------------------------------------
    # Block-diagonal preconditioner
    # ------------------------------------------------------------------

    def build_data_blocks(
        self,
        noise_1d,
        xmin,
        xmax,
        ymin,
        ymax,
        block_size=10,
        noise_weights=None,
    ):
        """Build native-resolution data blocks and their source pixel indices.

        This approximation uses the selected interpolation at native
        resolution even when the curvature operator integrates a sub-grid.
        """
        if noise_weights is None:
            noise_weights = self._effective_noise_weights(jnp.asarray(noise_1d))
        else:
            noise_weights = jnp.asarray(noise_weights)
        x, y = self._render_native_coords
        beta_x, beta_y = self.phys_model.deflection(x=x, y=y)
        grid = self.grid_builder((xmin, xmax, ymin, ymax), self.ray_trace_seed)
        weights, indices, support = grid.stencil(
            beta_x, beta_y,
            interpolation=getattr(self.source_model, "interpolation", "bilinear"),
        )
        if self._render_support_native is not None:
            support = support & self._render_support_native
            weights = jnp.where(self._render_support_native[:, None], weights, 0.0)

        bs = int(block_size)
        if bs < 1:
            raise ValueError("block_size must be positive")
        out_dtype = jnp.result_type(weights, noise_weights)
        w = weights.astype(out_dtype)
        nw = noise_weights.astype(out_dtype)
        values = w[:, :, None] * w[:, None, :] * nw[:, None, None]
        if self.source_n % bs == 0:
            n = self.source_n
            nb = n // bs
            n_blocks = nb * nb
            bp = bs * bs
            iy = indices // n
            ix = indices % n
            bid = (iy // bs) * nb + (ix // bs)
            lid = (iy % bs) * bs + (ix % bs)
            same = (bid[:, :, None] == bid[:, None, :]) & support[:, None, None]
            target_bid = jnp.where(same, jnp.broadcast_to(bid[:, :, None], same.shape), n_blocks)
            rows = jnp.broadcast_to(lid[:, :, None], same.shape)
            cols = jnp.broadcast_to(lid[:, None, :], same.shape)
            blocks = jnp.zeros((n_blocks, bp, bp), dtype=out_dtype).at[
                target_bid.ravel(), rows.ravel(), cols.ravel()
            ].add(values.ravel(), mode="drop")
            axis = jnp.arange(bs, dtype=jnp.int32)
            by = jnp.arange(nb, dtype=jnp.int32) * bs
            bx = jnp.arange(nb, dtype=jnp.int32) * bs
            pixels = (
                (by[:, None, None, None] + axis[None, None, :, None]) * n
                + (bx[None, :, None, None] + axis[None, None, None, :])
            ).reshape(n_blocks, bp)
            return blocks, pixels

        def build(x, xe, y, ye, pixels):
            local = -jnp.ones(self.n_source_pixels, dtype=jnp.int32)
            local = local.at[pixels].set(jnp.arange(pixels.size, dtype=jnp.int32))
            neighbors = local[indices]
            valid = (
                (neighbors[:, :, None] >= 0)
                & (neighbors[:, None, :] >= 0)
                & support[:, None, None]
            )
            rows = jnp.broadcast_to(neighbors[:, :, None], valid.shape)
            cols = jnp.broadcast_to(neighbors[:, None, :], valid.shape)
            block = jnp.zeros((pixels.size, pixels.size), dtype=out_dtype)
            # Drop cross-block pairs to avoid concentrated zero updates at (0, 0).
            return block.at[
                jnp.where(valid, rows, pixels.size).ravel(),
                jnp.where(valid, cols, 0).ravel(),
            ].add(values.ravel(), mode="drop")

        return map_source_blocks(self.source_n, bs, build)

    def build_block_diag_preconditioner(
        self,
        noise_1d: Array,
        xmin,
        xmax,
        ymin,
        ymax,
        lambda_reg: Array,
        reg_builder: FiniteDifferenceRegularization,
        block_size: int = 10,
        scale: Array | None = None,
        *,
        noise_weights=None,
        data_blocks=None,
        reg_blocks=None,
        inv_node_scale: Array | None = None,
    ) -> tuple[Array | list[Array], Array | list[Array]]:
        """Factor ``G_k + lambda R_k`` (or ``W_k G_k W_k + lambda Q0_k`` when ``inv_node_scale`` is set)."""
        if data_blocks is None:
            data_blocks = self.build_data_blocks(
                noise_1d,
                xmin,
                xmax,
                ymin,
                ymax,
                block_size,
                noise_weights,
            )
        matrices, masks = data_blocks
        if reg_blocks is None:
            sample_data = matrices[0] if isinstance(matrices, (list, tuple)) else matrices
            block_dtype = jnp.result_type(
                jnp.float32,
                noise_1d,
                sample_data,
                *((scale,) if scale is not None else ()),
            )
            reg_blocks = reg_builder.block_matrices(
                scale=scale,
                block_size=block_size,
                dtype=block_dtype,
            )

        def factor(data, regularization, mask):
            if inv_node_scale is not None:
                w_blk = inv_node_scale[mask].astype(data.dtype)
                data = w_blk[:, None] * data * w_blk[None, :]
            block = data + lambda_reg * regularization
            block = 0.5 * (block + block.T)
            jitter = 1e-6 * jnp.maximum(jnp.mean(jnp.abs(jnp.diag(block))), 1e-8)
            return jnp.linalg.cholesky(
                block + jitter * jnp.eye(block.shape[0], dtype=block.dtype)
            )

        if isinstance(matrices, (list, tuple)):
            chols = [
                factor(data, reg, mask)
                for data, reg, mask in zip(matrices, reg_blocks, masks)
            ]
        else:
            chols = jax.vmap(factor)(matrices, reg_blocks, masks)
        return chols, masks

    # ------------------------------------------------------------------
    # Legacy: dense preconditioner  (for testing / small grids)
    # ------------------------------------------------------------------
    @staticmethod
    def logdet_block_diag(block_chols: Array | list[Array]) -> Array:
        """Compute ``log|P|`` from block-diagonal Cholesky factors."""
        if not isinstance(block_chols, (list, tuple)):
            return 2.0 * jnp.sum(jnp.log(jnp.diagonal(block_chols, axis1=-2, axis2=-1)))

        if len(block_chols) == 0:
            return jnp.array(0.0)

        total = jnp.array(0.0, dtype=block_chols[0].dtype)
        for chol in block_chols:
            total = total + 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        return total

    # ------------------------------------------------------------------
    # design_matrix — for parity testing only
    # ------------------------------------------------------------------

    def design_matrix(self) -> tuple[Array, tuple]:
        """Build F (Nd × Ns) by applying forward_model to each basis vector.

        **Slow** — for verification only.
        """
        _, _, beta_x_seed, beta_y_seed = self._get_beta_sub_and_seed()
        xmin, xmax, ymin, ymax = self._infer_and_fix_bbox(
            beta_x_seed, beta_y_seed
        )
        eye = jnp.eye(self.n_source_pixels, dtype=self.psf_kernel.dtype)
        columns = [self.forward_model(eye[i], xmin, xmax, ymin, ymax)
                   for i in range(self.n_source_pixels)]
        F = jnp.stack(columns, axis=1)
        return F, (xmin, xmax, ymin, ymax)

    def __repr__(self) -> str:
        return (
            f"PixelizedLensOperator(image_shape={self.image_shape}, "
            f"source_shape=({self.source_n}, {self.source_n}), "
            f"n_active={self.n_active})"
        )


__all__ = ["PixelizedLensOperator"]
