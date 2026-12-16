r"""Regularization builders and helpers for pixelized source inversion.

Provides derivative weighting by geometric mean row strengths, the unit-spacing
symmetric-boundary finite-difference base precision
:math:`Q_{0,\mathrm{sym}}` and diagonal amplitude-factor congruence
:math:`R = D\, Q_{0,\mathrm{sym}}\, D` across dense, matrix-free, block, band,
and square-root factor APIs, plus normalized source-template envelope maps
(``"asinh"`` default with fixed ``omega = 0.08`` and singularity-free ``"pow1"``).
"""

from __future__ import annotations

# pyright: reportMissingImports=false

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .graph_energy import GraphPrecision
    from .metric_energy import PrecisionBands
    from .mls_energy import MLSPrecision

import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.utils.inversion._derivative_weighting import derivative_strengths
from TinyLensGpu.utils.inversion._reg_stencils import (
    difference_rows_2d,
    make_1d_reg_factor_f64,
    precision_block,
    reg_diag_2d,
    reg_matvec_2d,
    weighted_precision_bands,
)

VALID_REGULARIZATION_TYPES: frozenset[str] = frozenset({
    "zero-order", "first-order", "second-order",
})
"""All supported regularization type names."""

VALID_ADAPTIVE_REG_ENVELOPES: frozenset[str] = frozenset({"asinh", "pow1"})
"""Supported adaptive regularization envelope names."""

ADAPTIVE_REG_ASINH_OMEGA: float = 0.08
"""Fixed internal saturation scale for the ``"asinh"`` adaptive envelope."""


def validate_adaptive_reg_envelope(envelope: str) -> str:
    """Return validated envelope name or raise ``ValueError``."""
    if not isinstance(envelope, str) or envelope not in VALID_ADAPTIVE_REG_ENVELOPES:
        raise ValueError(
            f"Unsupported adaptive_reg_envelope: {envelope!r}; "
            f"expected one of {sorted(VALID_ADAPTIVE_REG_ENVELOPES)}."
        )
    return envelope


def _normalize_source_template(
    source_pixels: "jax.Array",
    n: int,
    *,
    ref_percentile: float = 99.5,
    eps: float = 1.0e-10,
) -> "jax.Array":
    """Normalize an S0 source template to unit peak brightness.

    Negative pixels are clipped to zero and the positive map is divided by its
    ``ref_percentile`` brightness (floored at ``eps`` so all-dark templates
    stay finite), then clipped to ``[0, 1]``. Accepts ``(n * n,)`` or
    ``(n, n)`` input and always returns the flat ``(n * n,)`` float32 map.
    """
    n = int(n)
    ref_percentile = float(ref_percentile)
    if not 0.0 <= ref_percentile <= 100.0:
        raise ValueError(f"ref_percentile must be in [0, 100], got {ref_percentile}")
    source = jnp.asarray(source_pixels, dtype=jnp.float32)
    if source.shape == (n, n):
        source = source.reshape(n * n)
    elif source.shape != (n * n,):
        raise ValueError(
            "source_pixels must have shape "
            f"({n * n},) or ({n}, {n}), got {source.shape}."
        )
    positive = jnp.maximum(source, 0.0)
    reference = jnp.percentile(positive, ref_percentile)
    return jnp.clip(positive / jnp.maximum(reference, float(eps)), 0.0, 1.0)


def _source_template_scale_from_normalized(
    template_u: "jax.Array",
    rho: float,
    envelope: str = "asinh",
) -> "jax.Array":
    """Evaluate per-node congruence amplitude factor ``d_i in [1, exp(rho/2)]``.

    Supports ``"asinh"`` (default, fixed internal ``omega = 0.08``) and
    singularity-free ``"pow1"`` (``w_i = u_i + (1 - u_i) * exp(-rho/2)``,
    ``d_i = 1 / w_i``). Both evaluate to exact ``1.0`` with smooth finite
    right-hand derivatives at ``rho = 0`` while keeping traced ``|rho| < 1e-10``
    at unit scale.
    """
    envelope = validate_adaptive_reg_envelope(envelope)
    template_u = jnp.asarray(template_u)
    dtype = template_u.dtype
    rho_arr = jnp.asarray(rho, dtype=dtype)
    rho_pos = jnp.where(rho_arr >= 0.0, rho_arr, jnp.zeros_like(rho_arr))
    if envelope == "asinh":
        omega = jnp.asarray(ADAPTIVE_REG_ASINH_OMEGA, dtype=dtype)
        denom = jnp.arcsinh(jnp.asarray(1.0 / ADAPTIVE_REG_ASINH_OMEGA, dtype=dtype))
        u_eff = jnp.arcsinh(template_u / omega) / denom
        linear_slope = 0.5 * (1.0 - u_eff)
        scale = jnp.exp(rho_pos * linear_slope)
    else:
        linear_slope = 0.5 * (1.0 - template_u)
        w = template_u + (1.0 - template_u) * jnp.exp(-0.5 * rho_pos)
        scale = 1.0 / w
    scale_small = (
        jnp.ones_like(template_u)
        + (rho_pos - jax.lax.stop_gradient(rho_pos)) * linear_slope
    )
    return jnp.where(jnp.abs(rho_pos) < 1.0e-10, scale_small, scale)


def source_template_scale_map(
    source_pixels: "jax.Array",
    n: int,
    rho: float,
    *,
    ref_percentile: float = 99.5,
    eps: float = 1.0e-10,
    envelope: str = "asinh",
) -> "jax.Array | None":
    """Build a per-node congruence amplitude factor map ``d_i`` from a source template.

    Values of ``rho`` within ``1e-10`` of zero return ``None`` for the
    uniform-regularization fast path.
    """
    envelope = validate_adaptive_reg_envelope(envelope)
    n = int(n)
    try:
        rho_static = float(rho)
    except (TypeError, jax.errors.ConcretizationTypeError):
        rho_static = None

    if rho_static is not None and rho_static < 0.0:
        raise ValueError(f"rho must be >= 0, got {rho}")
    if rho_static is not None and abs(rho_static) < 1.0e-10:
        return None
    template_u = _normalize_source_template(
        source_pixels, n, ref_percentile=ref_percentile, eps=eps,
    )
    return _source_template_scale_from_normalized(
        template_u, rho, envelope=envelope,
    )


def map_source_blocks(n, block_size, build_block):
    """Build blocks and pixel indices in row-major order, including ragged edges.

    Uniform grids use scan so JIT compiles one block body instead of unrolling
    a Python loop. ``build_block`` accepts x/y bounds and flat pixel indices.
    """
    if block_size < 1:
        raise ValueError("block_size must be positive")
    bounds = [(x, min(x + block_size, n), y, min(y + block_size, n))
              for y in range(0, n, block_size)
              for x in range(0, n, block_size)]
    if n % block_size == 0:
        axis = jnp.arange(block_size, dtype=jnp.int32)

        def body(_, bound):
            x, xe, y, ye = bound
            pixels = ((y + axis[:, None]) * n + x + axis).ravel()
            return None, (build_block(x, xe, y, ye, pixels), pixels)

        return jax.lax.scan(body, None, jnp.asarray(bounds, dtype=jnp.int32))[1]
    pixels = [jnp.asarray([iy * n + ix for iy in range(y, ye)
                          for ix in range(x, xe)], dtype=jnp.int32) for x, xe, y, ye in bounds]
    blocks = [build_block(*bound, indices) for bound, indices in zip(bounds, pixels)]
    if len({indices.size for indices in pixels}) == 1:
        return jnp.stack(blocks), jnp.stack(pixels)
    return blocks, pixels


class ScaledScatteredPrecision(NamedTuple):
    """Represent a derivative-weighted physical prior in amplitude coordinates."""

    physical: GraphPrecision | MLSPrecision
    inv_scale: jax.Array

    def matvec(self, values):
        return self.inv_scale * self.physical.matvec(self.inv_scale * values)

    @property
    def diagonal(self):
        return self.inv_scale**2 * self.physical.diagonal


class RegData(NamedTuple):
    """Compact source regularisation data for matrix-free matvec / logdet.

    Stores the per-pixel amplitude factor ``scale = d_i`` (``None`` for
    uniform priors) and optional precomputed inverse amplitude factor
    ``inv_scale = w_i = 1 / d_i``.
    """

    scale: "jax.Array | None" = None
    inv_scale: "jax.Array | None" = None
    scaled_bands: PrecisionBands | GraphPrecision | MLSPrecision | ScaledScatteredPrecision | None = None  # unit-strength D⁻¹ R D⁻¹

    def prior_matvec(self, values, *, z_space=False):
        """Apply the bound unit-strength precision in physical or scaled coordinates."""
        if self.scaled_bands is None:
            raise ValueError("The source precision bands have not been bound.")
        if z_space or self.scale is None:
            return self.scaled_bands.matvec(values)
        return self.scale * self.scaled_bands.matvec(self.scale * values)

    def prior_diagonal(self, *, z_space=False):
        """Return the bound unit-strength precision diagonal."""
        if self.scaled_bands is None:
            raise ValueError("The source precision bands have not been bound.")
        diagonal = self.scaled_bands.diagonal
        return diagonal if z_space or self.scale is None else diagonal * self.scale**2


def _resolve_dtype(scale: "jax.Array | None", dtype) -> jnp.dtype:
    """Resolve output dtype, respecting x64 when both ``scale`` and ``dtype`` are omitted."""
    if dtype is not None:
        return jnp.dtype(dtype)
    if scale is not None:
        return jnp.result_type(jnp.float32, scale)
    return jnp.asarray(0.0).dtype


class FiniteDifferenceRegularization:
    """Build unit-spacing finite-difference priors with symmetric anchors.

    Parameters
    ----------
    n : int
        Number of source pixels per side (n x n square grid).
    regularization_type : str
        Regularization family: ``"zero-order"``, ``"first-order"``, or
        ``"second-order"``.
    adaptive_reg_weighting_scheme : str
        ``"node"`` (historical) differences the scaled brightness.
        ``"derivative"`` (default) weights each squared physical difference or anchor
        by the geometric mean of participating squared scale factors.
        Both modes coincide for zero order or omitted scale.
    """

    _VALID_TYPES = VALID_REGULARIZATION_TYPES

    def __init__(
        self,
        n: int,
        regularization_type: str,
        *,
        adaptive_reg_weighting_scheme: str = "derivative",
    ) -> None:
        if adaptive_reg_weighting_scheme not in ("node", "derivative"):
            raise ValueError(f"Unsupported adaptive_reg_weighting_scheme: {adaptive_reg_weighting_scheme!r}.")
        self.adaptive_reg_weighting_scheme = adaptive_reg_weighting_scheme
        self.n = int(n)
        if self.n < 2:
            raise ValueError("n must be at least 2.")

        self.n_pixels = self.n * self.n
        self.regularization_type = regularization_type.lower()

        if self.regularization_type not in self._VALID_TYPES:
            raise ValueError(f"Unsupported regularization_type: {regularization_type!r}.")

        self._l1d_f64 = make_1d_reg_factor_f64(self.n, self.regularization_type)
        self._t1d_f64 = self._l1d_f64.T @ self._l1d_f64
        self._factor_row_count = (
            self.n_pixels
            if self.regularization_type == "zero-order"
            else 2 * self.n * int(self._l1d_f64.shape[0])
        )
        self._q0_unit_np: np.ndarray | None = None
        self._unit_logdet_f64: float | None = None

    @property
    def factor_row_count(self) -> int:
        """Row count of the rectangular square-root prior factor."""
        return self._factor_row_count

    def _unit_q0_np(self) -> np.ndarray:
        """Lazily assemble float64 host-NumPy unit base precision ``Q0_sym``."""
        if self._q0_unit_np is None:
            if self.regularization_type == "zero-order":
                self._q0_unit_np = np.eye(self.n_pixels, dtype=np.float64)
            else:
                eye = np.eye(self.n, dtype=np.float64)
                self._q0_unit_np = (
                    np.kron(eye, self._t1d_f64) + np.kron(self._t1d_f64, eye)
                )
        return self._q0_unit_np

    def _unit_logdet(self) -> float:
        """Exact float64 ``log|Q0_sym|`` cached on host."""
        if self._unit_logdet_f64 is None:
            _, logdet = np.linalg.slogdet(self._unit_q0_np())
            self._unit_logdet_f64 = float(logdet)
        return self._unit_logdet_f64

    def _prepare_dense_operators(self) -> None:
        """Prepare host-side base prior cache outside JAX proposal tracing."""
        self._unit_q0_np()

    def _check_scale(
        self, scale: "jax.Array | None", expected_size: int | None = None,
    ) -> "jax.Array | None":
        """Return validated scale as ``(Ns,)`` or ``None`` for uniform scaling."""
        if scale is None:
            return None

        scale_arr = jnp.asarray(scale)
        expected_size = self.n_pixels if expected_size is None else int(expected_size)
        if scale_arr.shape != (expected_size,):
            raise ValueError(
                "scale must have shape "
                f"({expected_size},), got {scale_arr.shape}."
            )

        valid = jnp.all(jnp.isfinite(scale_arr) & (scale_arr > 0.0))
        try:
            is_valid = bool(valid)
        except jax.errors.TracerBoolConversionError:
            is_valid = True
        if not is_valid:
            raise ValueError("scale values must be finite and strictly positive.")
        return scale_arr

    def _scale_to_2d(self, scale: "jax.Array | None") -> "jax.Array | None":
        """Return ``scale`` reshaped to ``(n, n)``, or ``None`` if uniform."""
        if scale is None:
            return None
        return scale.reshape(self.n, self.n)

    def _weights_derivatives(self, scale):
        return (
            scale is not None
            and self.adaptive_reg_weighting_scheme == "derivative"
            and self.regularization_type != "zero-order"
        )

    def _row_strengths(self, scale, dtype):
        return derivative_strengths(
            self._scale_to_2d(scale).astype(dtype), self.regularization_type,
        )

    def _derivative_bands(self, scale, dtype):
        return weighted_precision_bands(self._l1d_f64, self._row_strengths(scale, dtype))

    def matrix(
        self, *, scale: "jax.Array | None" = None, dtype=None,
    ) -> "jax.Array":
        """Return the unit-spacing precision in physical brightness coordinates."""
        scale = self._check_scale(scale)
        dtype = _resolve_dtype(scale, dtype)
        if self.regularization_type == "zero-order":
            if scale is None:
                return jnp.eye(self.n_pixels, dtype=dtype)
            d = scale.astype(dtype)
            return jnp.diag(d * d)

        if self._weights_derivatives(scale):
            d = scale.astype(dtype)
            return jax.vmap(lambda s: self.matvec_free(s, scale=d))(
                jnp.eye(self.n_pixels, dtype=dtype)
            )
        q0 = jnp.asarray(self._unit_q0_np(), dtype=dtype)
        if scale is not None:
            d = scale.astype(dtype)
            q0 = d[:, None] * q0 * d[None, :]
        return 0.5 * (q0 + q0.T)

    # ------------------------------------------------------------------
    # Matrix-free path  (used by operator / PCG backend)
    # ------------------------------------------------------------------

    def matvec_free(
        self, s: "jax.Array",
        *, scale: "jax.Array | None" = None,
    ) -> "jax.Array":
        """Apply the physical precision without assembling a dense matrix."""
        scale = self._check_scale(scale)
        scale_2d = self._scale_to_2d(scale)
        if self._weights_derivatives(scale):
            values = s.reshape(self.n, self.n).astype(jnp.result_type(s, scale, jnp.float32))
            weights = self._row_strengths(scale, values.dtype)

            def factor(u):
                return difference_rows_2d(u, self.regularization_type)

            weighted = tuple(w * row for w, row in zip(weights, factor(values)))
            return jax.linear_transpose(factor, values)(weighted)[0].ravel()
        return reg_matvec_2d(
            s.reshape(self.n, self.n),
            self.regularization_type,
            scale_2d,
        ).ravel()

    def quadratic_form_free(
        self, s: "jax.Array", *, scale: "jax.Array | None" = None,
    ) -> "jax.Array":
        """Return sᵀ R s before global strength and the Gaussian half factor."""
        return jnp.dot(s.ravel(), self.matvec_free(s, scale=scale))

    def apply_factor_free(self, columns: "jax.Array", reg_data: RegData) -> "jax.Array":
        """Apply a rectangular square root ``F`` satisfying ``F^T F == R``."""
        if reg_data.scaled_bands is not None:
            raise ValueError("Pixel-only helper cannot replace a bound precision.")
        scale = reg_data.scale
        dtype = jnp.result_type(
            columns,
            *((scale,) if scale is not None else ()),
        )
        cols = columns.astype(dtype)
        if scale is not None and not self._weights_derivatives(scale):
            cols = scale[:, None].astype(dtype) * cols
        if self.regularization_type == "zero-order":
            return cols

        values = cols.reshape(self.n, self.n, -1)
        k = columns.shape[1]
        rows = difference_rows_2d(values, self.regularization_type)
        if self._weights_derivatives(scale):
            weights = self._row_strengths(scale, dtype)
            rows = tuple(jnp.sqrt(w)[..., None] * row for w, row in zip(weights, rows))
        return jnp.concatenate([row.reshape(-1, k) for row in rows], axis=0)

    def block_matrices(self, *, scale=None, block_size=10, dtype=None):
        """Return regularization principal blocks without forming the full R."""
        scale = self._check_scale(scale)

        if self._weights_derivatives(scale):
            diagonal, bands = self._derivative_bands(scale, _resolve_dtype(scale, dtype))
            return map_source_blocks(
                self.n, block_size,
                lambda x, xe, y, ye, pixels: precision_block(diagonal, bands, pixels),
            )[0]

        def build(x, xe, y, ye, _):
            if self.n % block_size == 0:
                return self.block_diag_R_vec(
                    x, xe, y, ye,
                    scale=scale, block_size=block_size, dtype=dtype,
                )
            return self.block_diag_R(x, xe, y, ye, scale=scale, dtype=dtype)

        return map_source_blocks(self.n, block_size, build)[0]

    @staticmethod
    def logdet_blocks(blocks):
        """Sum block log determinants using the existing regularization jitter."""
        def block_logdet(matrix):
            diag_mean = jnp.mean(jnp.abs(jnp.diag(matrix)))
            jitter = 1e-6 * jnp.maximum(diag_mean, 1.0)
            chol = jnp.linalg.cholesky(
                matrix + jitter * jnp.eye(matrix.shape[0], dtype=matrix.dtype)
            )
            return 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))

        if isinstance(blocks, (list, tuple)):
            if not blocks:
                return jnp.zeros((), dtype=jnp.float32)
            dtype = jnp.result_type(*(b.dtype for b in blocks))
            return sum(
                (block_logdet(block) for block in blocks),
                jnp.zeros((), dtype=dtype),
            )

        def body(total, block):
            return total + block_logdet(block), None

        return jax.lax.scan(body, jnp.zeros((), dtype=blocks.dtype), blocks)[0]

    def _logdet_block_diag(self, scale, block_size, dtype=None):
        return self.logdet_blocks(self.block_matrices(
            scale=scale, block_size=block_size, dtype=dtype,
        ))

    def logdet_free(
        self,
        *, scale: "jax.Array | None" = None, block_size: int = 10,
        exact: bool = False, dtype=None,
    ) -> "jax.Array":
        """Log-determinant of ``R`` (exact or block-diagonal)."""
        scale = self._check_scale(scale)
        resolved_dtype = _resolve_dtype(scale, dtype)
        if self.regularization_type == "zero-order":
            logdet_r = jnp.zeros((), dtype=resolved_dtype)
            if scale is not None:
                logdet_r = logdet_r + 2.0 * jnp.sum(jnp.log(scale.astype(resolved_dtype)))
            return logdet_r
        if exact and self._weights_derivatives(scale):
            return jnp.linalg.slogdet(self.matrix(scale=scale, dtype=resolved_dtype))[1]
        if exact:
            logdet_r = jnp.asarray(self._unit_logdet(), dtype=resolved_dtype)
            if scale is not None:
                logdet_r = logdet_r + 2.0 * jnp.sum(jnp.log(scale.astype(resolved_dtype)))
            return logdet_r
        return self._logdet_block_diag(scale, block_size, dtype=resolved_dtype)

    def to_dense_free(
        self,
        *, scale: "jax.Array | None" = None, dtype=None,
    ) -> "jax.Array":
        """Materialise the dense ``(N_s, N_s)`` regularisation matrix."""
        return self.matrix(scale=scale, dtype=dtype)

    # ------------------------------------------------------------------
    # Block-diagonal R
    # ------------------------------------------------------------------

    def block_diag_R(
        self,
        x_start: int, x_end: int,
        y_start: int, y_end: int,
        *, scale: "jax.Array | None" = None,
        dtype=None,
    ) -> "jax.Array":
        """Exact principal submatrix ``R[bf, bf]`` for one grid block."""
        scale = self._check_scale(scale)
        resolved_dtype = _resolve_dtype(scale, dtype)
        scale_2d = self._scale_to_2d(scale)
        nx = x_end - x_start
        ny = y_end - y_start
        if self._weights_derivatives(scale):
            pixels = (y_start + jnp.arange(ny)[:, None]) * self.n + x_start + jnp.arange(nx)
            return precision_block(*self._derivative_bands(scale, resolved_dtype), pixels.ravel())

        if self.regularization_type == "zero-order":
            if scale_2d is None:
                return jnp.eye(nx * ny, dtype=resolved_dtype)
            d_blk = scale_2d[y_start:y_end, x_start:x_end].ravel().astype(resolved_dtype)
            return jnp.diag(d_blk * d_blk)

        tx = jnp.asarray(self._t1d_f64[x_start:x_end, x_start:x_end], dtype=resolved_dtype)
        ty = jnp.asarray(self._t1d_f64[y_start:y_end, y_start:y_end], dtype=resolved_dtype)
        Q0_blk = jnp.kron(jnp.eye(ny, dtype=resolved_dtype), tx) + jnp.kron(ty, jnp.eye(nx, dtype=resolved_dtype))
        if scale_2d is not None:
            d_blk = scale_2d[y_start:y_end, x_start:x_end].ravel().astype(resolved_dtype)
            Q0_blk = d_blk[:, None] * Q0_blk * d_blk[None, :]
        return 0.5 * (Q0_blk + Q0_blk.T)

    def block_diag_R_vec(
        self,
        x_start: "jax.Array", x_end: "jax.Array",
        y_start: "jax.Array", y_end: "jax.Array",
        *, scale: "jax.Array | None" = None, block_size: int = 10,
        dtype=None,
    ) -> "jax.Array":
        """Vectorized :meth:`block_diag_R` for ``lax.scan`` bodies."""
        del x_end, y_end
        scale = self._check_scale(scale)
        resolved_dtype = _resolve_dtype(scale, dtype)
        scale_2d = self._scale_to_2d(scale)
        if self._weights_derivatives(scale):
            axis = jnp.arange(block_size)
            pixels = (y_start + axis[:, None]) * self.n + x_start + axis
            return precision_block(*self._derivative_bands(scale, resolved_dtype), pixels.ravel())

        if self.regularization_type == "zero-order":
            if scale_2d is None:
                return jnp.eye(block_size * block_size, dtype=resolved_dtype)
            d_blk = jax.lax.dynamic_slice(
                scale_2d, (y_start, x_start), (block_size, block_size),
            ).ravel().astype(resolved_dtype)
            return jnp.diag(d_blk * d_blk)

        t_jax = jnp.asarray(self._t1d_f64, dtype=resolved_dtype)
        tx = jax.lax.dynamic_slice(t_jax, (x_start, x_start), (block_size, block_size))
        ty = jax.lax.dynamic_slice(t_jax, (y_start, y_start), (block_size, block_size))
        eye_bs = jnp.eye(block_size, dtype=resolved_dtype)
        Q0_blk = jnp.kron(eye_bs, tx) + jnp.kron(ty, eye_bs)
        if scale_2d is not None:
            d_blk = jax.lax.dynamic_slice(
                scale_2d, (y_start, x_start), (block_size, block_size),
            ).ravel().astype(resolved_dtype)
            Q0_blk = d_blk[:, None] * Q0_blk * d_blk[None, :]
        return 0.5 * (Q0_blk + Q0_blk.T)

    def diag_R(
        self,
        *, scale: "jax.Array | None" = None, dtype=None,
    ) -> "jax.Array":
        """Return the exact diagonal of ``R`` in ``O(Ns)``."""
        scale = self._check_scale(scale)
        resolved_dtype = _resolve_dtype(scale, dtype)
        scale_2d = self._scale_to_2d(scale)
        if self._weights_derivatives(scale):
            return self._derivative_bands(scale, resolved_dtype)[0]
        return reg_diag_2d(
            self.n, self.regularization_type, scale_2d, dtype=resolved_dtype,
        ).ravel()

    def scaled_off_diagonal_bands(
        self, reg_data: RegData, strength: "jax.Array",
    ) -> tuple[tuple[int, "jax.Array"], ...]:
        """Return precision bands indexed by their lower flat node."""
        if reg_data.scaled_bands is not None:
            raise ValueError("Pixel-only helper cannot replace a bound precision.")
        reg_type = self.regularization_type
        if reg_type == "zero-order":
            return ()

        n = self.n
        scale_2d = self._scale_to_2d(reg_data.scale)
        factor = jnp.asarray(strength)
        dtype = factor.dtype
        if self._weights_derivatives(reg_data.scale):
            dtype = jnp.result_type(factor, reg_data.scale, jnp.float32)
            _, bands = self._derivative_bands(reg_data.scale, dtype)
            return tuple((offset, factor * band) for offset, band in bands)
        t1 = jnp.asarray(np.diag(self._t1d_f64, k=1), dtype=dtype)
        x1_mat = jnp.broadcast_to(t1[None, :], (n, n - 1))
        y1_mat = jnp.broadcast_to(t1[:, None], (n - 1, n))
        if scale_2d is not None:
            sd = scale_2d.astype(dtype)
            x1_mat = x1_mat * (sd[:, :-1] * sd[:, 1:])
            y1_mat = y1_mat * (sd[:-1, :] * sd[1:, :])
        x1 = jnp.pad(x1_mat, ((0, 0), (0, 1)))
        y1 = jnp.pad(y1_mat, ((0, 1), (0, 0)))

        if reg_type == "first-order":
            return (
                (1, (factor * x1).ravel()),
                (n, (factor * y1).ravel()),
            )

        t2 = jnp.asarray(np.diag(self._t1d_f64, k=2), dtype=dtype)
        x2_mat = jnp.broadcast_to(t2[None, :], (n, n - 2))
        y2_mat = jnp.broadcast_to(t2[:, None], (n - 2, n))
        if scale_2d is not None:
            sd = scale_2d.astype(dtype)
            x2_mat = x2_mat * (sd[:, :-2] * sd[:, 2:])
            y2_mat = y2_mat * (sd[:-2, :] * sd[2:, :])
        x2 = jnp.pad(x2_mat, ((0, 0), (0, 2)))
        y2 = jnp.pad(y2_mat, ((0, 2), (0, 0)))
        return tuple(
            (offset, (factor * band).ravel())
            for offset, band in ((1, x1), (n, y1), (2, x2), (2 * n, y2))
        )

    def make_reg_data(
        self,
        *, scale: "jax.Array | None" = None,
    ) -> RegData:
        """Return a compact :class:`RegData` tuple for the operator backend."""
        scale = self._check_scale(scale)
        inv_scale = None if scale is None else (1.0 / scale)
        return RegData(scale=scale, inv_scale=inv_scale)


__all__ = [
    "FiniteDifferenceRegularization",
    "RegData",
    "VALID_REGULARIZATION_TYPES",
    "VALID_ADAPTIVE_REG_ENVELOPES",
    "validate_adaptive_reg_envelope",
]
