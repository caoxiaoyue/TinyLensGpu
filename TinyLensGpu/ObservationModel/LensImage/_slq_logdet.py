"""2D Signed-Probing SLQ source log-determinant with order-matched factoring.

Computes the operator source log-determinant ratio ``log|A_s| - log|lambda R|``
using the exact identity::

    log|A_s| - log|lambda R| = (log|P| - log|lambda R|) + tr(log(L_P^{-1} A_s L_P^{-T}))

where ``P = D_lfull + lambda * R`` dominates ``A_s`` in Loewner order via the
Cauchy-Schwarz lumped data diagonal ``D_lfull``.

- For tiny grids (``n <= 6``), the exact ratio is computed with the matrix
  determinant lemma via :mod:`._slq_exact_small`.
- For ``zero-order``, ``P`` is diagonal and the residual trace-log is computed
  via unsquared Golub-Kahan bidiagonalization on
  ``G = [Sigma^{-1/2} S P^{-1/2}; (lambda R)^{1/2} P^{-1/2}]``.
- For ``first-order``, odd-even Parallel Cyclic Reduction factors ``P`` in
  ``O(log n)`` elimination levels using matched-pivot ratios against the
  same-family CR prior.
- For ``second-order``, row-paired Parallel Cyclic Reduction factors ``P`` when
  the system is above the near-identity regime and passes pivot-preservation
  and whitened-energy accuracy checks (pairing against Float64-precomputed
  CR prior pivots via elementwise matched ratios, or adaptive CR/BQR prior
  ratios), and automatically falls back to Square-Root Block-QR otherwise. In
  the near-identity regime, the cached dimensionless prior factor evaluates
  ``tr(log(I + F_prior^{-1} A_data F_prior^{-T}))`` directly without runtime BQR.
- The higher-order correction uses unsquared Golub-Kahan on the augmented
  ``G = [Sigma^{-1/2} S F_P^{-1}; (lambda R)^{1/2} F_P^{-1}]`` or
  ``log(I - K)`` Lanczos when the residual ``K`` is small.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array, lax

from TinyLensGpu.utils.inversion.regularization import RegData
from ._jax_dispatch import (
    batched_cond,
    batched_switch,
    is_inexact_leaf,
    proposal_cond,
    proposal_switch,
)
from ._pixelized_regularization import safe_inv_scale
from ._slq_block_factors import (
    CR_2ND_ORDER_PRIOR_COARSE_MAX_TOL,
    CR_2ND_ORDER_PRIOR_ENERGY_MAX_TOL,
    CR_2ND_ORDER_PRIOR_ENERGY_MEAN_TOL,
    apply_bqr_rinv,
    apply_bqr_rtinv,
    apply_cr_linv,
    apply_cr_linvT,
    bqr_diagonal,
    bqr_inverse,
    build_block_tridiag_1st_order,
    build_block_tridiag_2nd_order,
    cholesky_with_f32_fallback,
    compress_row_sqrt,
    cr_factor_zeros,
    cr_permutation,
    factor_2nd_order_bqr,
    factor_cr,
    factor_first_order_cr,
    matched_pivot_logdet_ratio,
    second_order_bqr_prior_state_np,
    second_order_cr_accuracy_ok,
    second_order_cr_prior_diagonal_f64,
    try_second_order_cr,
    unit_uniform_prior_stats,
)
from ._slq_exact_small import (
    EXACT_SMALL_GRID_MAX_N,
    EXACT_ZERO_ORDER_MAX_DIM,
    compress_ill_conditioned_design,
    exact_design_logdet,
    with_projection_gradient,
)
from ._slq_krylov import (
    GK_BREAKDOWN_TOL,
    GK_RELATIVE_TOL_FACTOR,
    e1_log_e1,
    e1_log_one_minus,
    e1_log_svd,
    make_2d_probing_vectors,
    probing_gk_slq_trace_log,
    probing_slq_trace_log,
)

_UNSET = object()


class SecondOrderPriorState(NamedTuple):
    """Cached dimensionless second-order prior pivots, logdet, and inverse factor."""

    bqr_diagonal: Array
    prior_logdet: Array
    cr_diagonal: Array | None = None
    bqr_inv_factor: tuple | None = None


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _checked_second_order_cr_impl(d_hat, strict_prior: bool):
    factors = try_second_order_cr(d_hat)
    levels, last_inv, diagonals = factors
    all_finite = functools.reduce(
        jnp.logical_and,
        (jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(factors)),
        jnp.asarray(True),
    )
    if strict_prior:
        accurate = second_order_cr_accuracy_ok(
            levels,
            last_inv,
            diagonals,
            d_hat,
            mean_tol=CR_2ND_ORDER_PRIOR_ENERGY_MEAN_TOL,
            max_tol=CR_2ND_ORDER_PRIOR_ENERGY_MAX_TOL,
            coarse_tol=CR_2ND_ORDER_PRIOR_COARSE_MAX_TOL,
        )
    else:
        accurate = second_order_cr_accuracy_ok(levels, last_inv, diagonals, d_hat)
    ok = all_finite & jnp.all(diagonals > 0) & accurate
    # The unused factor must not inject NaNs into the QR path's pullback.
    safe = jax.tree.map(lambda x: jnp.where(ok, x, jnp.zeros_like(x)), factors)
    return ok, safe


def _checked_second_order_cr_fwd(d_hat, strict_prior: bool):
    result = _checked_second_order_cr_impl(d_hat, strict_prior)
    return result, (d_hat, result[0])


def _checked_second_order_cr_bwd(strict_prior: bool, saved, cotangents):
    del strict_prior
    d_hat, ok = saved
    g_factors = cotangents[1]
    g_leaves = [g for g in jax.tree.leaves(g_factors) if is_inexact_leaf(g)]
    has_cotangent = functools.reduce(
        jnp.logical_or,
        (jnp.any(g != 0) for g in g_leaves),
        jnp.asarray(False),
    )

    def valid(inputs):
        d, g = inputs
        return jax.vjp(try_second_order_cr, d)[1](g)

    return batched_cond(
        ok & has_cotangent,
        valid,
        lambda xs: (jnp.zeros_like(xs[0]),),
        (d_hat, g_factors),
    )


_checked_second_order_cr_impl.defvjp(
    _checked_second_order_cr_fwd, _checked_second_order_cr_bwd,
)


def _checked_second_order_cr(d_hat, *, strict_prior: bool = False):
    return _checked_second_order_cr_impl(d_hat, strict_prior)


@jax.custom_vjp
def _run_checked_second_order_cr_impl(can_run: Array, d_hat: Array):
    can_run = jnp.asarray(can_run, dtype=jnp.bool_)
    safe_d = jnp.where(can_run, d_hat, jnp.zeros_like(d_hat))
    return batched_cond(
        can_run,
        lambda d: _checked_second_order_cr_impl(d, False),
        lambda _: (jnp.asarray(False), cr_factor_zeros(d_hat.shape[0], d_hat.dtype)),
        safe_d,
    )


def _run_checked_second_order_cr_fwd(can_run: Array, d_hat: Array):
    can_run = jnp.asarray(can_run, dtype=jnp.bool_)
    safe_d = jnp.where(can_run, d_hat, jnp.zeros_like(d_hat))
    result = batched_cond(
        can_run,
        lambda d: _checked_second_order_cr_impl(d, False),
        lambda _: (jnp.asarray(False), cr_factor_zeros(d_hat.shape[0], d_hat.dtype)),
        safe_d,
    )
    return result, (safe_d, result[0])


def _run_checked_second_order_cr_bwd(saved, cotangents):
    (g_d,) = _checked_second_order_cr_bwd(False, saved, cotangents)
    return None, g_d


_run_checked_second_order_cr_impl.defvjp(
    _run_checked_second_order_cr_fwd, _run_checked_second_order_cr_bwd,
)


def _run_checked_second_order_cr(can_run: Array, d_hat: Array):
    return _run_checked_second_order_cr_impl(can_run, d_hat)


@jax.jit
def _prior_cr_diagonal(zero_data: Array) -> Array:
    return factor_first_order_cr(zero_data)[2]


@jax.jit
def _prior_bqr_diagonal(zero_data: Array) -> Array:
    return bqr_diagonal(factor_2nd_order_bqr(zero_data))


@jax.jit
def _prior_bqr_state(zero_data: Array) -> tuple[Array, tuple]:
    factor = factor_2nd_order_bqr(zero_data)
    diag = bqr_diagonal(factor)
    R_diag_inv, R_off, tail, _ = bqr_inverse(
        factor, jnp.ones((), dtype=zero_data.dtype),
    )
    return diag, (R_diag_inv, R_off, tail)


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

        self._use_exact_small = self._n <= EXACT_SMALL_GRID_MAX_N
        self._fixed_whitened_design: Array | None = None
        if self._use_exact_small and fixed_geometry is not None:
            bbox, op_data = fixed_geometry
            self._fixed_whitened_design = self._build_whitened_design(bbox, op_data)

        self._unit_logdet_r_f64, self._unit_min_eigenvalue = unit_uniform_prior_stats(
            self._n, self._reg_type,
        )
        self._unit_cr_diag_f64: object = _UNSET
        self._unit_bqr_state_cache: dict[np.dtype, tuple[np.ndarray, tuple]] = {}

        if not self._use_exact_small:
            raw_probes = make_2d_probing_vectors(
                self._n, self._stride, signed=True, seed=self._seed,
            )
            if self._reg_type in ("zero-order", "second-order"):
                self._probes_f64 = raw_probes
            else:
                perm = cr_permutation(self._n, self._n)
                self._probes_f64 = raw_probes[:, perm]
            if self._reg_type == "second-order":
                pad = self._n * (self._n % 2)
                perm = cr_permutation((self._n + 1) // 2, 2 * self._n)
                self._cr_probes_f64 = np.pad(raw_probes, ((0, 0), (0, pad)))[:, perm]
                self._cr_physical_nodes = perm < self._n_source
        else:
            self._probes_f64 = None

    def _get_unit_cr_diag_f64(self) -> np.ndarray | None:
        """Lazily compute exact host-Float64 CR pivots for the uniform 2nd-order prior."""
        if self._unit_cr_diag_f64 is _UNSET:
            self._unit_cr_diag_f64 = second_order_cr_prior_diagonal_f64(self._n)
        return self._unit_cr_diag_f64

    def _get_unit_bqr_state_np(self, dtype) -> tuple[np.ndarray, tuple]:
        """Lazily compute host NumPy/SciPy BQR prior state for the uniform 2nd-order prior."""
        dt = np.dtype(dtype)
        cached = self._unit_bqr_state_cache.get(dt)
        if cached is None:
            cached = second_order_bqr_prior_state_np(self._n, dtype=dt)
            self._unit_bqr_state_cache[dt] = cached
        return cached

    def _build_whitened_design(self, bbox, op_data) -> Array:
        """Exact small-grid noise-whitened design ``Sigma^{-1/2} S`` for tiny ``n <= 6``."""
        dtype = jnp.result_type(op_data.weights, self._noise, self._simulator.psf_kernel)

        def column(pixel):
            basis = jax.nn.one_hot(pixel, self._n_source, dtype=dtype)
            return self._simulator.forward_model(basis, *bbox, op_data=op_data) / self._noise

        cols = lax.map(column, jnp.arange(self._n_source), batch_size=min(16, self._n_source))
        return cols.T

    def _zero_order_supported_logdet(self, src_data, seen, inv_scale, inv_sigma, log_strength):
        """Factor the supported source directions before applying PSF and noise."""
        indices = jnp.nonzero(seen, size=EXACT_ZERO_ORDER_MAX_DIM, fill_value=self._n_source)[0]
        dtype = inv_sigma.dtype

        def render(idx):
            basis = jax.nn.one_hot(idx, self._n_source, dtype=dtype)
            return self._simulator.apply_source_native_render(basis, src_data)

        native = lax.map(render, indices, batch_size=min(16, indices.size))
        factor, _, basis = compress_ill_conditioned_design(native)
        if inv_scale is not None:
            w_sub = jnp.take(inv_scale.astype(dtype), indices, mode="clip")
            # Use an orthonormal basis of the z = D s whitened source space.
            scaled_basis = lax.stop_gradient(w_sub)[:, None] * basis
            basis, triangular = jnp.linalg.qr(scaled_basis, mode="reduced")
            factor = jnp.matmul(triangular, factor, precision="highest")
            native = w_sub[:, None] * native
        factor = with_projection_gradient(factor, basis, native)

        # Applying PSF to factor rows, instead of each correlated source
        # column, preserves the exact rank even when FFT roundoff is amplified
        # by the noise weights.
        design = self._simulator.apply_source_native_psf(factor, src_data).T * inv_sigma[:, None]
        return exact_design_logdet(design, lambda rows: rows, log_strength)

    def prepare_prior_state(
        self, scale: Array | None = None, dtype=None,
    ) -> Array | SecondOrderPriorState | None:
        """Compute concrete static uniform symmetric prior state in Float64 (cast to *dtype*).

        Accepts ``scale`` for API/spy compatibility and ignores it because the
        ``z = D s`` reparameterization maps all higher-order adaptive priors onto
        the uniform symmetric prior ``Q0_sym``.
        """
        del scale
        if self._reg_type == "zero-order" or self._use_exact_small:
            return None
        target_dtype = self._noise.dtype if dtype is None else jnp.dtype(dtype)
        canon_dtype = np.dtype(jax.dtypes.canonicalize_dtype(target_dtype))

        if self._reg_type == "first-order":
            with jax.ensure_compile_time_eval():
                zeros = jnp.zeros((self._n, self._n), dtype=canon_dtype)
                return _prior_cr_diagonal(zeros)

        bqr_diag_np, bqr_inv_np = self._get_unit_bqr_state_np(canon_dtype)
        prior_logdet_np = np.asarray(self._unit_logdet_r_f64, dtype=canon_dtype)
        cr_diag_f64 = self._get_unit_cr_diag_f64()
        with jax.ensure_compile_time_eval():
            bqr_diag = jnp.asarray(bqr_diag_np, dtype=canon_dtype)
            prior_logdet = jnp.asarray(prior_logdet_np, dtype=canon_dtype)
            cr_diag = (
                None
                if cr_diag_f64 is None
                else jnp.asarray(cr_diag_f64, dtype=canon_dtype)
            )
            bqr_inv = jax.tree.map(lambda a: jnp.asarray(a, dtype=canon_dtype), bqr_inv_np)
        return SecondOrderPriorState(
            bqr_diagonal=bqr_diag,
            prior_logdet=prior_logdet,
            cr_diagonal=cr_diag,
            bqr_inv_factor=bqr_inv,
        )

    def prepare_prior_diagonal(
        self, scale: Array | None = None, dtype=None,
    ) -> Array | SecondOrderPriorState | None:
        """Backward-compatible alias for :meth:`prepare_prior_state`."""
        return self.prepare_prior_state(scale, dtype=dtype)

    def __call__(
        self,
        source_operator,
        op_data,
        bbox,
        reg_data,
        lambda_reg: Array,
        d_lfull: Array,
        *,
        prior_diagonal: Array | SecondOrderPriorState | None = None,
        log_lambda: Array | None = None,
    ) -> Array:
        """Estimate ``log|A_s| - log|lambda D Q0_sym D|`` for the source curvature."""
        if self._use_exact_small:
            design = (
                self._fixed_whitened_design
                if self._fixed_whitened_design is not None
                else self._build_whitened_design(bbox, op_data)
            )
            scale = reg_data.scale
            inv_scale, scale_valid = safe_inv_scale(scale)
            dtype = jnp.result_type(
                design,
                lambda_reg,
                *((inv_scale,) if inv_scale is not None else ()),
            )
            design = design.astype(dtype)
            if inv_scale is not None:
                design = design * inv_scale[None, :].astype(dtype)
            unit = jnp.eye(self._n_source, dtype=dtype)
            uniform_reg = RegData(None, reg_data.scale_factor, None)
            prior_factor = self._reg_builder.apply_factor_free(unit, uniform_reg)
            _, r = jnp.linalg.qr(prior_factor, mode="reduced")

            def whiten(rows):
                return jsl.solve_triangular(r.T, rows.T, lower=True).T

            log_strength = jnp.log(lambda_reg) if log_lambda is None else log_lambda
            result = exact_design_logdet(design, whiten, jnp.asarray(log_strength, dtype=dtype))
            return jnp.where(scale_valid, result, jnp.asarray(jnp.nan, dtype=dtype))

        dtype = jnp.result_type(d_lfull, lambda_reg, bbox[0])
        lam = jnp.asarray(lambda_reg, dtype=dtype)
        scale = reg_data.scale
        d_flat = d_lfull.astype(dtype).ravel()
        src_data = getattr(source_operator, "data", None)
        has_data_factors = (
            src_data is not None
            and hasattr(src_data, "noise_variance")
            and hasattr(self._simulator, "apply_source_data_forward")
            and hasattr(self._simulator, "apply_source_data_adjoint")
        )

        if self._reg_type == "zero-order":
            return self._zero_order_logdet(
                source_operator, src_data, scale, lam, d_flat,
                log_lambda=log_lambda, has_data_factors=has_data_factors,
            )

        if self._reg_type == "first-order":
            return self._first_order_logdet(
                source_operator, reg_data, lam, d_flat, prior_diagonal,
                has_data_factors=has_data_factors,
            )

        return self._second_order_logdet(
            source_operator, reg_data, lam, d_flat, prior_diagonal,
            has_data_factors=has_data_factors,
        )

    def _zero_order_logdet(
        self, source_operator, src_data, scale, lam, d_flat, *, log_lambda, has_data_factors,
    ) -> Array:
        dtype = d_flat.dtype
        log_strength = jnp.log(lam) if log_lambda is None else jnp.asarray(log_lambda, dtype=dtype)
        seen = d_flat > 0
        # Diagonal P has no spatial coupling so PSF nullspace modes sit near
        # lambda / D_lfull; extra steps stay fast with no linear solves.
        k_zero = min(self._n_source, 4 * self._lanczos_steps)
        if scale is None:
            safe_scale = None
            safe_w = None
            scale_valid = jnp.asarray(True)
        else:
            scale_arr = scale.astype(dtype)
            scale_valid = jnp.all(jnp.isfinite(scale_arr)) & jnp.all(scale_arr > 0)
            safe_scale = jnp.where(
                jnp.isfinite(scale_arr) & (scale_arr > 0),
                scale_arr,
                jnp.asarray(1.0, dtype=dtype),
            )
            safe_w = 1.0 / safe_scale

        def diag_terms(d_vals, seen_mask, scl, log_str):
            log_r = log_str if scl is None else log_str + 2.0 * jnp.log(scl)
            log_d = jnp.where(seen_mask, jnp.log(jnp.where(seen_mask, d_vals, 1.0)), -jnp.inf)
            log_p_over_r = jax.nn.softplus(log_d - log_r)
            # Stay in log precision so both the ratio and its reverse-mode
            # derivative are representable for a very weak prior.
            logdet_p_minus_r = jnp.sum(log_p_over_r)
            inv_sqrt_p = jnp.exp(-0.5 * jnp.logaddexp(log_d, log_r))
            return log_p_over_r, logdet_p_minus_r, inv_sqrt_p

        if has_data_factors:
            n_data = int(src_data.noise_variance.shape[0])
            if n_data == 0:
                return jnp.where(scale_valid, jnp.zeros((), dtype=dtype), jnp.asarray(jnp.nan, dtype=dtype))
            inv_sigma = lax.rsqrt(src_data.noise_variance.astype(dtype))
            has_native_support = (
                hasattr(self._simulator, "apply_source_native_render")
                and hasattr(self._simulator, "apply_source_native_psf")
            )

            def run_supported(vals):
                s_data, seen_l, w_l, inv_sig, log_str = vals[:5]
                return self._zero_order_supported_logdet(
                    s_data, seen_l, w_l, inv_sig, log_str,
                )

            def run_exact_obs(vals):
                # The zero-order prior is diagonal, so factor the small
                # observation-space determinant at any source-grid size.
                s_data, _, w_l, inv_sig, log_str = vals[:5]

                def row(idx):
                    basis = jax.nn.one_hot(idx, n_data, dtype=dtype) * inv_sig[idx]
                    return self._simulator.apply_source_data_adjoint(basis, s_data).astype(dtype)

                design = lax.map(row, jnp.arange(n_data), batch_size=min(16, n_data))
                rows_scaled = design if w_l is None else design * w_l[None, :]
                return exact_design_logdet(rows_scaled, lambda rows: rows, log_str)

            if n_data <= EXACT_ZERO_ORDER_MAX_DIM:
                exact_operand = (src_data, seen, safe_w, inv_sigma, log_strength)
                if has_native_support:
                    # The data bound dominates the Gram, so a zero diagonal
                    # excludes that source direction from the determinant ratio.
                    res = proposal_cond(
                        jnp.count_nonzero(seen) <= EXACT_ZERO_ORDER_MAX_DIM,
                        run_supported,
                        run_exact_obs,
                        exact_operand,
                    )
                else:
                    res = run_exact_obs(exact_operand)
                return jnp.where(scale_valid, res, jnp.asarray(jnp.nan, dtype=dtype))

            def run_scored(vals):
                s_data, seen_l, _, inv_sig, log_str, scl, d_vals = vals
                log_p_over_r, logdet_p_minus_r, inv_sqrt_p = diag_terms(
                    d_vals, seen_l, scl, log_str,
                )
                sqrt_r_over_p = jnp.exp(-0.5 * log_p_over_r)
                probes = jnp.asarray(self._probes_f64, dtype=dtype)

                def g_fwd(v: Array) -> Array:
                    x = inv_sqrt_p * v
                    u1 = self._simulator.apply_source_data_forward(x, s_data).astype(dtype) * inv_sig
                    u2 = sqrt_r_over_p * v
                    return jnp.concatenate([u1, u2], axis=0)

                def g_adj(u: Array) -> Array:
                    u1 = u[:n_data]
                    u2 = u[n_data:]
                    v1 = inv_sqrt_p * self._simulator.apply_source_data_adjoint(
                        u1 * inv_sig, s_data,
                    ).astype(dtype)
                    v2 = sqrt_r_over_p * u2
                    return v1 + v2

                corr = probing_gk_slq_trace_log(
                    g_fwd, g_adj, probes, k_zero, n_data + self._n_source,
                )
                return logdet_p_minus_r + corr

            # The augmented operator is a contraction. The recurrence
            # scale sqrt(||Gv||^2 + beta^2) is at most sqrt(2) for
            # orthonormal bases. Require the prior lower bound to
            # exceed both the absolute and relative breakdown scales.
            log_r = log_strength if safe_scale is None else log_strength + 2.0 * jnp.log(safe_scale)
            log_d = jnp.where(seen, jnp.log(jnp.where(seen, d_flat, 1.0)), -jnp.inf)
            sqrt_r_over_p = jnp.exp(-0.5 * jax.nn.softplus(log_d - log_r))
            resolution = max(
                GK_BREAKDOWN_TOL,
                np.sqrt(2.0) * GK_RELATIVE_TOL_FACTOR * jnp.finfo(dtype).eps,
            )
            resolved = scale_valid & jnp.all(sqrt_r_over_p > resolution)
            operand = (src_data, seen, safe_w, inv_sigma, log_strength, safe_scale, d_flat)
            if has_native_support:
                # The data bound dominates the Gram, so a zero diagonal
                # excludes that source direction from the determinant ratio.
                small_support = scale_valid & (jnp.count_nonzero(seen) <= EXACT_ZERO_ORDER_MAX_DIM)
                branch_idx = jnp.where(
                    small_support,
                    jnp.int32(0),
                    jnp.where(resolved, jnp.int32(1), jnp.int32(2)),
                )
                return proposal_switch(
                    branch_idx,
                    (
                        run_supported,
                        run_scored,
                        lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                    ),
                    operand,
                    vectorized_branches=(1, 2),
                )
            return proposal_cond(
                resolved,
                run_scored,
                lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                operand,
            )

        is_z_space = bool(getattr(getattr(source_operator, "spec", None), "z_space", False))
        if is_z_space and safe_w is not None:
            d_in = d_flat * (safe_w * safe_w)
            scl_in = None
        else:
            d_in = d_flat
            scl_in = safe_scale
        _, logdet_p_minus_r, inv_sqrt_p = diag_terms(d_in, d_in > 0, scl_in, log_strength)
        probes = jnp.asarray(self._probes_f64, dtype=dtype)

        def mv_zero(y: Array) -> Array:
            return inv_sqrt_p * source_operator.matvec(inv_sqrt_p * y)

        corr = probing_slq_trace_log(mv_zero, probes, k_zero, sum_mode=True)
        return jnp.where(scale_valid, logdet_p_minus_r + corr, jnp.asarray(jnp.nan, dtype=dtype))

    def _first_order_logdet(
        self, source_operator, reg_data, lam, d_flat, prior_diagonal, *, has_data_factors: bool,
    ) -> Array:
        dtype = d_flat.dtype
        physical_scale = reg_data.scale_factor.astype(dtype)
        inv_sqrt_scale = lax.rsqrt(physical_scale)
        inv_scale, scale_valid = safe_inv_scale(reg_data.scale)
        d_flat_z = d_flat if inv_scale is None else d_flat * (inv_scale.astype(dtype) ** 2)

        cached_prior = None
        if isinstance(prior_diagonal, (jax.Array, np.ndarray)):
            arr = jnp.asarray(prior_diagonal)
            if arr.dtype == dtype and arr.shape == (self._n_source,):
                cached_prior = arr

        if not has_data_factors:
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            relative = d_flat_z / lam
            normalized = relative.reshape(self._n, self._n) / physical_scale
            levels, last, diagonal = factor_first_order_cr(normalized)
            prior_diag = (
                _prior_cr_diagonal(jnp.zeros_like(normalized))
                if cached_prior is None
                else cached_prior
            )
            ratio = matched_pivot_logdet_ratio(diagonal, prior_diag)
            res = ratio + self._curvature_matvec_correction(
                source_operator, lam, (levels, last, inv_sqrt_scale), probes,
                self._cr_to_source, self._cr_to_probe, inv_scale=inv_scale,
            )
            return jnp.where(scale_valid, res, jnp.asarray(jnp.nan, dtype=dtype))

        has_data = jnp.any(d_flat_z != 0)
        safe_lam = jnp.where(has_data, lam, jnp.ones_like(lam))
        relative = jnp.where(has_data, d_flat_z / safe_lam, jnp.zeros_like(d_flat_z))
        normalized = relative.reshape(self._n, self._n) / physical_scale
        all_finite = (
            scale_valid
            & jnp.all(jnp.isfinite(normalized))
            & jnp.isfinite(physical_scale)
            & (physical_scale > 0)
        )

        min_prior = jnp.asarray(self._unit_min_eigenvalue, dtype=dtype)
        near_identity = jnp.max(normalized) <= 0.5 * min_prior

        # Check all_finite before has_data so all-infinite scale returns NaN rather than 0.
        branch_idx = jnp.where(
            ~all_finite,
            jnp.int32(1),
            jnp.where(
                ~has_data,
                jnp.int32(0),
                jnp.where(near_identity, jnp.int32(2), jnp.int32(3)),
            ),
        )

        def run_cr(vals, *, use_complement: bool):
            source, reg, strength, rel, norm, inv_s, prior, w_scale = vals
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            levels, last, diagonal = factor_first_order_cr(norm)
            if prior is None:
                prior = _prior_cr_diagonal(jnp.zeros_like(norm))
            ratio = matched_pivot_logdet_ratio(diagonal, prior)
            factor = (levels, last, inv_s)
            if use_complement:
                corr = self._log_complement_correction(
                    source, strength, rel, factor, probes,
                    self._cr_to_source, self._cr_to_probe, inv_scale=w_scale,
                )
            else:
                corr = self._augmented_gk_correction(
                    source, reg, strength, factor, probes,
                    self._cr_to_source, self._cr_to_probe, inv_scale=w_scale,
                )
            return ratio + corr

        operand = (
            source_operator, reg_data, lam, relative, normalized,
            inv_sqrt_scale, cached_prior, inv_scale,
        )
        return proposal_switch(
            branch_idx,
            (
                lambda _: jnp.zeros((), dtype=dtype),
                lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                lambda vals: run_cr(vals, use_complement=True),
                lambda vals: run_cr(vals, use_complement=False),
            ),
            operand,
            vectorized_branches=(0, 1, 3),
        )

    def _second_order_logdet(
        self, source_operator, reg_data, lam, d_flat, prior_diagonal, *, has_data_factors: bool,
    ) -> Array:
        dtype = d_flat.dtype
        physical_scale = reg_data.scale_factor.astype(dtype)
        inv_sqrt_scale = lax.rsqrt(physical_scale)
        inv_scale, scale_valid = safe_inv_scale(reg_data.scale)
        d_flat_z = d_flat if inv_scale is None else d_flat * (inv_scale.astype(dtype) ** 2)

        cached_bqr_diag = None
        cached_prior_logdet = None
        cached_cr_diag = None
        cached_bqr_inv = None
        if isinstance(prior_diagonal, SecondOrderPriorState):
            if prior_diagonal.bqr_diagonal.dtype == dtype:
                cached_bqr_diag = prior_diagonal.bqr_diagonal
            if prior_diagonal.prior_logdet.dtype == dtype:
                cached_prior_logdet = prior_diagonal.prior_logdet
            if (
                prior_diagonal.cr_diagonal is not None
                and prior_diagonal.cr_diagonal.dtype == dtype
            ):
                cached_cr_diag = prior_diagonal.cr_diagonal
            if (
                prior_diagonal.bqr_inv_factor is not None
                and prior_diagonal.bqr_inv_factor[0].dtype == dtype
            ):
                cached_bqr_inv = prior_diagonal.bqr_inv_factor
        elif isinstance(prior_diagonal, (jax.Array, np.ndarray)):
            arr = jnp.asarray(prior_diagonal)
            if arr.dtype == dtype and arr.shape == (self._n_source,):
                cached_bqr_diag = arr

        if (cached_bqr_diag is None) or (cached_bqr_inv is None) or (cached_prior_logdet is None):
            with jax.ensure_compile_time_eval():
                bqr_diag_np, bqr_inv_np = self._get_unit_bqr_state_np(dtype)
                if cached_bqr_diag is None:
                    cached_bqr_diag = jnp.asarray(bqr_diag_np, dtype=dtype)
                if cached_prior_logdet is None:
                    cached_prior_logdet = jnp.asarray(self._unit_logdet_r_f64, dtype=dtype)
                if cached_cr_diag is None:
                    cr_f64 = self._get_unit_cr_diag_f64()
                    cached_cr_diag = (
                        None if cr_f64 is None else jnp.asarray(cr_f64, dtype=dtype)
                    )
                if cached_bqr_inv is None:
                    cached_bqr_inv = jax.tree.map(
                        lambda a: jnp.asarray(a, dtype=dtype), bqr_inv_np,
                    )

        if not has_data_factors:
            # Kept for curvature-only callers that expose just a matvec.
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            relative = d_flat_z / lam
            normalized = relative.reshape(self._n, self._n) / physical_scale
            factor = factor_2nd_order_bqr(normalized)
            diagonal = bqr_diagonal(factor)
            ratio = matched_pivot_logdet_ratio(diagonal, cached_bqr_diag)
            res = ratio + self._curvature_matvec_correction(
                source_operator, lam, bqr_inverse(factor, inv_sqrt_scale), probes,
                apply_bqr_rinv, apply_bqr_rtinv, inv_scale=inv_scale,
            )
            return jnp.where(scale_valid, res, jnp.asarray(jnp.nan, dtype=dtype))

        has_data = jnp.any(d_flat_z != 0)
        safe_lam = jnp.where(has_data, lam, jnp.ones_like(lam))
        relative = jnp.where(has_data, d_flat_z / safe_lam, jnp.zeros_like(d_flat_z))
        normalized = relative.reshape(self._n, self._n) / physical_scale
        all_finite = (
            scale_valid
            & jnp.all(jnp.isfinite(normalized))
            & jnp.isfinite(physical_scale)
            & (physical_scale > 0)
        )
        valid_nonzero = has_data & all_finite

        min_prior = jnp.asarray(self._unit_min_eigenvalue, dtype=dtype)
        near_identity = jnp.max(normalized) <= 0.5 * min_prior

        post_ok, post_cr_factors = _run_checked_second_order_cr(
            valid_nonzero & ~near_identity, normalized,
        )

        # Check all_finite before has_data so all-infinite scale returns NaN rather than 0.
        branch_idx = jnp.where(
            ~all_finite,
            jnp.int32(1),
            jnp.where(
                ~has_data,
                jnp.int32(0),
                jnp.where(
                    near_identity,
                    jnp.int32(3),
                    jnp.where(post_ok, jnp.int32(2), jnp.int32(4)),
                ),
            ),
        )

        def run_cr_gk(vals):
            (
                source, reg, strength, _, norm, inv_s,
                _, _, prior_ld, cr_prior, cr_factors, w_scale,
            ) = vals
            levels, last, diagonal = cr_factors
            physical = jnp.asarray(self._cr_physical_nodes)
            cr_probes = jnp.asarray(self._cr_probes_f64, dtype=dtype)

            if cr_prior is not None:
                ratio = matched_pivot_logdet_ratio(diagonal, cr_prior, mask=physical)
            else:
                ratio = (
                    2.0 * jnp.sum(
                        jnp.log(jnp.where(physical, diagonal, jnp.asarray(1.0, dtype=dtype)))
                    )
                    - prior_ld
                )

            corr = self._augmented_gk_correction(
                source, reg, strength, (levels, last, inv_s), cr_probes,
                self._cr_to_source, self._cr_to_probe, inv_scale=w_scale,
            )
            return ratio + corr

        def run_near_identity(vals):
            source, _, strength, _, _, inv_s, _, bqr_inv_prior, _, _, _, w_scale = vals
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            inv_factor = (*bqr_inv_prior, inv_s)
            return self._prior_log_one_plus_correction(
                source, strength, inv_factor, probes,
                apply_bqr_rinv, apply_bqr_rtinv, inv_scale=w_scale,
            )

        def run_bqr_gk(vals):
            source, reg, strength, _, norm, inv_s, bqr_prior, _, _, _, _, w_scale = vals
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            factor = factor_2nd_order_bqr(norm)
            diagonal = bqr_diagonal(factor)
            ratio = matched_pivot_logdet_ratio(diagonal, bqr_prior)
            inv_factor = bqr_inverse(factor, inv_s)
            corr = self._augmented_gk_correction(
                source, reg, strength, inv_factor, probes,
                apply_bqr_rinv, apply_bqr_rtinv, inv_scale=w_scale,
            )
            return ratio + corr

        operand = (
            source_operator, reg_data, lam, relative, normalized,
            inv_sqrt_scale, cached_bqr_diag, cached_bqr_inv,
            cached_prior_logdet, cached_cr_diag, post_cr_factors, inv_scale,
        )
        return proposal_switch(
            branch_idx,
            (
                lambda _: jnp.zeros((), dtype=dtype),
                lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                run_cr_gk,
                run_near_identity,
                run_bqr_gk,
            ),
            operand,
            vectorized_branches=(0, 1, 2),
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

    def _curvature_matvec_correction(
        self, source, lam, factor, probes, to_source, to_probe, *, inv_scale=None,
    ) -> Array:
        steps = min(self._n_source, self._lanczos_steps)
        is_z_space = bool(getattr(getattr(source, "spec", None), "z_space", False))

        def mv(v):
            z = to_source(factor, v)
            if is_z_space or inv_scale is None:
                return to_probe(factor, source.matvec(z) / lam)
            s = inv_scale.astype(z.dtype) * z
            out_z = inv_scale.astype(z.dtype) * source.matvec(s)
            return to_probe(factor, out_z / lam)

        return probing_slq_trace_log(mv, probes, steps, sum_mode=True)

    def _augmented_gk_correction(
        self, source, reg, strength, factor, probes, to_source, to_probe, *, inv_scale=None,
    ) -> Array:
        steps = min(self._n_source, self._lanczos_steps)
        data = source.data
        inv_sigma = lax.rsqrt(data.noise_variance.astype(probes.dtype) * strength)
        n_observed = inv_sigma.size
        uniform_reg = RegData(None, reg.scale_factor, None)

        def prior_factor(z):
            return self._reg_builder.apply_factor_free(z[:, None], uniform_reg).ravel()

        prior_adj = jax.linear_transpose(
            prior_factor, jnp.zeros((self._n_source,), dtype=probes.dtype),
        )

        def g_fwd(v):
            z = to_source(factor, v)
            s = z if inv_scale is None else inv_scale.astype(z.dtype) * z
            return jnp.concatenate([
                inv_sigma * self._simulator.apply_source_data_forward(s, data).astype(probes.dtype),
                prior_factor(z),
            ])

        def g_adj(u):
            adj_s = self._simulator.apply_source_data_adjoint(u[:n_observed] * inv_sigma, data).astype(probes.dtype)
            adj_z = adj_s if inv_scale is None else inv_scale.astype(probes.dtype) * adj_s
            return to_probe(factor, adj_z + prior_adj(u[n_observed:])[0])

        return probing_gk_slq_trace_log(
            g_fwd, g_adj, probes, steps, n_observed + self._reg_builder.factor_row_count,
        )

    def _log_complement_correction(
        self, source, strength, relative, factor, probes, to_source, to_probe, *, inv_scale=None,
    ) -> Array:
        steps = min(self._n_source, self._lanczos_steps)
        data = source.data
        inv_sigma = lax.rsqrt(data.noise_variance.astype(probes.dtype) * strength)

        def residual(v):
            z = to_source(factor, v)
            s = z if inv_scale is None else inv_scale.astype(z.dtype) * z
            forward = self._simulator.apply_source_data_forward(s, data).astype(probes.dtype)
            adj_s = self._simulator.apply_source_data_adjoint(
                inv_sigma * (inv_sigma * forward), data,
            ).astype(probes.dtype)
            adj_z = adj_s if inv_scale is None else inv_scale.astype(probes.dtype) * adj_s
            return to_probe(factor, relative * z - adj_z)

        # The prior-dominance bound makes all Ritz values at most 1/2.
        return probing_slq_trace_log(residual, probes, steps, log_complement=True)

    def _prior_log_one_plus_correction(
        self, source, strength, factor, probes, to_source, to_probe, *, inv_scale=None,
    ) -> Array:
        """Compute ``tr(log(I + F_prior^{-1} W A_data W F_prior^{-T}))`` in near-identity."""
        steps = min(self._n_source, self._lanczos_steps)
        data = source.data
        inv_sigma = lax.rsqrt(data.noise_variance.astype(probes.dtype) * strength)

        def neg_data_action(v):
            z = to_source(factor, v)
            s = z if inv_scale is None else inv_scale.astype(z.dtype) * z
            forward = self._simulator.apply_source_data_forward(s, data).astype(probes.dtype)
            adj_s = self._simulator.apply_source_data_adjoint(
                inv_sigma * (inv_sigma * forward), data,
            ).astype(probes.dtype)
            adj_z = adj_s if inv_scale is None else inv_scale.astype(probes.dtype) * adj_s
            return -to_probe(factor, adj_z)

        # With prior dominance, 0 <= K <= 0.5 I so I - (-K) = I + K has
        # eigenvalues in [1, 1.5] and exact log1p precision down to 0.
        return probing_slq_trace_log(neg_data_action, probes, steps, log_complement=True)


__all__ = [
    "ProbingSLQLogdet",
    "SecondOrderPriorState",
    "apply_bqr_rinv",
    "apply_bqr_rtinv",
    "apply_cr_linv",
    "apply_cr_linvT",
    "build_block_tridiag_1st_order",
    "build_block_tridiag_2nd_order",
    "make_2d_probing_vectors",
    "probing_gk_slq_trace_log",
    "probing_slq_trace_log",
]
