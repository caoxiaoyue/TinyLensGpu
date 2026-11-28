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
  the system is above the near-identity regime and passes a scale-free
  backward-error conditioning guard (pairing against exact float64 uniform or
  cached Square-Root Block-QR prior determinants), and automatically falls back
  to matched-pivot Square-Root Block-QR otherwise.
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
from jax.custom_batching import custom_vmap

from ._slq_block_factors import (
    _bqr_diagonal,
    _bqr_inverse,
    _cholesky_with_f32_fallback,
    _compress_row_sqrt,
    _cr_conditioning_err_estimate,
    _cr_factor_zeros,
    _cr_permutation,
    _factor_2nd_order_bqr,
    _factor_cr,
    _factor_first_order_cr,
    _matched_pivot_logdet_ratio,
    _second_order_unit_diag,
    _try_second_order_cr,
    _unit_uniform_prior_stats,
    apply_bqr_rinv,
    apply_bqr_rtinv,
    apply_cr_linv,
    apply_cr_linvT,
    build_block_tridiag_1st_order,
    build_block_tridiag_2nd_order,
)
from ._slq_exact_small import (
    _EXACT_SMALL_GRID_MAX_N,
    _EXACT_ZERO_ORDER_MAX_DIM,
    _compress_ill_conditioned_design,
    _exact_design_logdet,
    _with_projection_gradient,
)
from ._slq_krylov import (
    _GK_BREAKDOWN_TOL,
    _GK_RELATIVE_TOL_FACTOR,
    _e1_log_e1,
    _e1_log_one_minus,
    _e1_log_svd,
    make_2d_probing_vectors,
    probing_gk_slq_trace_log,
    probing_slq_trace_log,
)


_CR_2ND_ORDER_ERR_TOL = 0.03


class SecondOrderPriorState(NamedTuple):
    """Cached dimensionless second-order prior BQR pivots and exact prior logdet."""

    bqr_diagonal: Array
    prior_logdet: Array


def _is_inexact_leaf(x) -> bool:
    if isinstance(x, (float, complex)):
        return True
    dtype = getattr(x, "dtype", None)
    return dtype is not None and jnp.issubdtype(dtype, jnp.inexact)


def _split_inexact_leaves(tree):
    leaves, treedef = jax.tree.flatten(tree)
    is_inexact = tuple(_is_inexact_leaf(x) for x in leaves)
    diff = [x for x, flag in zip(leaves, is_inexact) if flag]
    nondiff = [x for x, flag in zip(leaves, is_inexact) if not flag]
    return diff, nondiff, is_inexact, treedef


def _merge_inexact_leaves(diff, nondiff, is_inexact, treedef):
    it_diff = iter(diff)
    it_nondiff = iter(nondiff)
    leaves = [next(it_diff) if flag else next(it_nondiff) for flag in is_inexact]
    return jax.tree.unflatten(treedef, leaves)


def _batched_switch(index, branches, operand):
    """Vectorize a homogeneous branch chunk and map mixed chunks separately."""
    branches = tuple(branches)

    @custom_vmap
    def select(idx, value):
        return lax.switch(idx, branches, value)

    @select.def_vmap
    def select_batch(size, in_batched, indices, values):
        idx_batched, values_batched = in_batched
        axes = jax.tree.map(lambda batched: 0 if batched else None, values_batched)
        vmapped = tuple(jax.vmap(fn, in_axes=(axes,), axis_size=size) for fn in branches)
        batched_flags, treedef = jax.tree.flatten(values_batched)
        batched_flags = tuple(bool(b) for b in batched_flags)

        def mixed(chunk):
            leaves = jax.tree.leaves(chunk)
            batched_leaves = [x for x, b in zip(leaves, batched_flags) if b]
            unbatched_leaves = [x for x, b in zip(leaves, batched_flags) if not b]

            def body(pair):
                idx_i, batched_i = pair
                it_b = iter(batched_i)
                it_u = iter(unbatched_leaves)
                full_leaves = [next(it_b) if b else next(it_u) for b in batched_flags]
                return lax.switch(idx_i, branches, jax.tree.unflatten(treedef, full_leaves))

            return lax.map(body, (indices, batched_leaves))

        if not idx_batched:
            result = lax.switch(indices, vmapped, values)
        elif size == 0:
            result = vmapped[0](values)
        elif size == 1:
            result = lax.switch(indices[0], vmapped, values)
        else:
            all_same = jnp.all(indices == indices[0])
            result = lax.cond(
                all_same,
                lambda chunk: lax.switch(indices[0], vmapped, chunk),
                mixed,
                values,
            )
        return result, jax.tree.map(lambda _: True, result)

    return select(index, operand)


def _batched_cond(pred, on_true, on_false, operand):
    """Vectorize a homogeneous chunk and dispatch mixed proposals separately."""
    index = jnp.where(pred, jnp.int32(1), jnp.int32(0))
    return _batched_switch(index, (on_false, on_true), operand)


def _split_proposal_leaves(tree):
    leaves, treedef = jax.tree.flatten(tree)
    kinds = []
    diff = []
    nondiff = []
    const = []
    for x in leaves:
        if not isinstance(x, jax.core.Tracer):
            kinds.append(0)
            const.append(x)
        elif _is_inexact_leaf(x):
            kinds.append(1)
            diff.append(x)
        else:
            kinds.append(2)
            nondiff.append(x)
    return diff, nondiff, const, tuple(kinds), treedef


def _merge_proposal_leaves(diff, nondiff, const, kinds, treedef):
    it_const = iter(const)
    it_diff = iter(diff)
    it_nondiff = iter(nondiff)
    leaves = [
        next(it_const) if k == 0 else (next(it_diff) if k == 1 else next(it_nondiff))
        for k in kinds
    ]
    return jax.tree.unflatten(treedef, leaves)


def _proposal_switch(index, branches, operand):
    """Preserve per-proposal multi-way dispatch for scalar scores and their VJP.

    Evaluates ``(value, grad_operand)`` in a single pass inside ``forward`` so
    reverse-mode AD executes the active branch once (without forward
    rematerialization) and keeps ``vmap(grad)`` compilation flat. Concrete
    non-tracer leaves stay closed over so reverse-mode AD never differentiates
    static arrays such as PSF spectra or noise variances.
    """
    branches = tuple(branches)
    diff_init, nondiff_init, const_leaves, kinds, treedef = _split_proposal_leaves(operand)
    nondiff_shapes = tuple(getattr(x, "shape", ()) for x in nondiff_init)

    def make_primal(branch):
        def wrapped(pair):
            diff_l, nondiff_l = pair
            return branch(
                _merge_proposal_leaves(diff_l, nondiff_l, const_leaves, kinds, treedef)
            )

        return wrapped

    def make_val_and_grad(branch):
        def wrapped(pair):
            diff_l, nondiff_l = pair
            if not diff_l:
                val = branch(
                    _merge_proposal_leaves(diff_l, nondiff_l, const_leaves, kinds, treedef)
                )
                return val, []

            def fn_diff(dl):
                return branch(
                    _merge_proposal_leaves(dl, nondiff_l, const_leaves, kinds, treedef)
                )

            val, pullback = jax.vjp(fn_diff, diff_l)
            (grad_diff,) = pullback(jnp.ones_like(val))
            return val, grad_diff

        return wrapped

    primal_branches = tuple(make_primal(branch) for branch in branches)
    grad_branches = tuple(make_val_and_grad(branch) for branch in branches)

    @jax.custom_vjp
    def select(idx, diff_l, nondiff_l):
        return _batched_switch(idx, primal_branches, (diff_l, nondiff_l))

    def forward(idx, diff_l, nondiff_l):
        val, grad_diff = _batched_switch(idx, grad_branches, (diff_l, nondiff_l))
        return val, grad_diff

    def backward(saved, cotangent):
        grad_diff = saved
        scaled_diff = []
        for d in grad_diff:
            g = jnp.asarray(cotangent, dtype=d.dtype)
            scaled_diff.append(jnp.where(g == 0, jnp.zeros_like(d), g * d))
        nondiff_tangents = [
            np.zeros(shape, dtype=jax.dtypes.float0) for shape in nondiff_shapes
        ]
        return None, scaled_diff, nondiff_tangents

    select.defvjp(forward, backward)
    return select(index, diff_init, nondiff_init)


def _proposal_cond(pred, on_true, on_false, operand):
    """Preserve per-proposal dispatch for scores and their reverse-mode derivatives."""
    out_aval = jax.eval_shape(on_true, operand)
    if (
        isinstance(out_aval, jax.ShapeDtypeStruct)
        and out_aval.shape == ()
        and jnp.issubdtype(out_aval.dtype, jnp.inexact)
    ):
        index = jnp.where(pred, jnp.int32(1), jnp.int32(0))
        return _proposal_switch(index, (on_false, on_true), operand)

    out_leaves = jax.tree.leaves(out_aval)
    has_inexact_out = any(
        isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.inexact)
        for leaf in out_leaves
    )
    if not has_inexact_out:
        diff_init, nondiff_init, is_inexact, treedef = _split_inexact_leaves(operand)
        diff_specs = tuple(
            (getattr(x, "shape", ()), getattr(x, "dtype", jnp.result_type(x)))
            for x in diff_init
        )
        nondiff_shapes = tuple(getattr(x, "shape", ()) for x in nondiff_init)

        @jax.custom_vjp
        def select_nondiff(flag, value):
            return _batched_cond(flag, on_true, on_false, value)

        def forward_nondiff(flag, value):
            return _batched_cond(flag, on_true, on_false, value), ()

        def backward_nondiff(saved, cotangent):
            del saved, cotangent
            diff_zeros = [jnp.zeros(shape, dtype=dt) for shape, dt in diff_specs]
            nondiff_zeros = [
                np.zeros(shape, dtype=jax.dtypes.float0) for shape in nondiff_shapes
            ]
            return None, _merge_inexact_leaves(
                diff_zeros, nondiff_zeros, is_inexact, treedef,
            )

        select_nondiff.defvjp(forward_nondiff, backward_nondiff)
        return select_nondiff(pred, operand)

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

        return None, _batched_cond(
            flag, transpose(on_true), transpose(on_false), (value, cotangent),
        )

    select.defvjp(forward, backward)
    return select(pred, operand)


@jax.custom_vjp
def _checked_second_order_cr(d_hat, scale_2d):
    factors = _try_second_order_cr(d_hat, scale_2d)
    levels, last_inv, diagonals = factors
    all_finite = functools.reduce(
        jnp.logical_and,
        (jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(factors)),
        jnp.asarray(True),
    )
    diag_blocks = _second_order_unit_diag(d_hat, scale_2d)
    err_est = _cr_conditioning_err_estimate(levels, last_inv, diag_blocks)
    well_conditioned = jnp.isfinite(err_est) & (
        err_est <= jnp.asarray(_CR_2ND_ORDER_ERR_TOL, dtype=diagonals.dtype)
    )
    ok = all_finite & jnp.all(diagonals > 0) & well_conditioned
    # The unused factor must not inject NaNs into the QR path's pullback.
    safe = jax.tree.map(lambda x: jnp.where(ok, x, jnp.zeros_like(x)), factors)
    return ok, safe


def _checked_second_order_cr_fwd(d_hat, scale_2d):
    result = _checked_second_order_cr(d_hat, scale_2d)
    return result, (d_hat, scale_2d, result[0])


def _checked_second_order_cr_bwd(saved, cotangents):
    d_hat, scale_2d, ok = saved
    g_factors = cotangents[1]
    g_leaves = [g for g in jax.tree.leaves(g_factors) if _is_inexact_leaf(g)]
    has_cotangent = functools.reduce(
        jnp.logical_or,
        (jnp.any(g != 0) for g in g_leaves),
        jnp.asarray(False),
    )

    def valid(inputs):
        d, scale, g = inputs
        return jax.vjp(_try_second_order_cr, d, scale)[1](g)

    return _batched_cond(
        ok & has_cotangent,
        valid,
        lambda xs: jax.tree.map(jnp.zeros_like, xs[:2]),
        (d_hat, scale_2d, g_factors),
    )


_checked_second_order_cr.defvjp(
    _checked_second_order_cr_fwd, _checked_second_order_cr_bwd,
)


@jax.custom_vjp
def _run_checked_second_order_cr(can_run: Array, d_hat: Array, scale_2d: Array | None):
    can_run = jnp.asarray(can_run, dtype=jnp.bool_)
    safe_d = jnp.where(can_run, d_hat, jnp.zeros_like(d_hat))
    safe_scale = (
        None if scale_2d is None
        else jnp.where(can_run, scale_2d, jnp.ones_like(scale_2d))
    )
    return _batched_cond(
        can_run,
        lambda xs: _checked_second_order_cr(xs[0], xs[1]),
        lambda _: (jnp.asarray(False), _cr_factor_zeros(d_hat.shape[0], d_hat.dtype)),
        (safe_d, safe_scale),
    )


def _run_checked_second_order_cr_fwd(can_run: Array, d_hat: Array, scale_2d: Array | None):
    can_run = jnp.asarray(can_run, dtype=jnp.bool_)
    safe_d = jnp.where(can_run, d_hat, jnp.zeros_like(d_hat))
    safe_scale = (
        None if scale_2d is None
        else jnp.where(can_run, scale_2d, jnp.ones_like(scale_2d))
    )
    result = _batched_cond(
        can_run,
        lambda xs: _checked_second_order_cr(xs[0], xs[1]),
        lambda _: (jnp.asarray(False), _cr_factor_zeros(d_hat.shape[0], d_hat.dtype)),
        (safe_d, safe_scale),
    )
    return result, (safe_d, safe_scale, result[0])


def _run_checked_second_order_cr_bwd(saved, cotangents):
    g_d, g_scale = _checked_second_order_cr_bwd(saved, cotangents)
    return None, g_d, g_scale


_run_checked_second_order_cr.defvjp(
    _run_checked_second_order_cr_fwd, _run_checked_second_order_cr_bwd,
)


@jax.jit
def _prior_cr_diagonal(zero_data: Array, scale_2d: Array | None) -> Array:
    return _factor_first_order_cr(zero_data, scale_2d)[2]


@jax.jit
def _prior_bqr_diagonal(zero_data: Array, scale_2d: Array | None) -> Array:
    # Use the same factorization for the prior and preconditioner so when
    # data perturbations round away their individual diagonals still agree.
    return _bqr_diagonal(_factor_2nd_order_bqr(zero_data, scale_2d))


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

    def prepare_prior_state(
        self, scale: Array | None, dtype=None,
    ) -> Array | SecondOrderPriorState | None:
        """Cache dimensionless prior pivots when regularization weights are fixed.

        Returns ``None`` for zero-order or tiny exact grids, a 1D CR pivot
        array for first-order regularization, and a :class:`SecondOrderPriorState`
        (holding exact Square-Root BQR prior pivots and prior logdet) for
        second-order regularization.
        """
        if self._reg_type == "zero-order" or self._use_exact_small:
            return None
        if dtype is None:
            dtype = jnp.result_type(self._noise, scale) if scale is not None else self._noise.dtype
        else:
            dtype = jnp.dtype(dtype)
        zeros = jnp.zeros((self._n, self._n), dtype=dtype)
        scale_2d = None if scale is None else jnp.asarray(scale, dtype=dtype).reshape(self._n, self._n)
        if self._reg_type == "first-order":
            return _prior_cr_diagonal(zeros, scale_2d)
        bqr_diag = _prior_bqr_diagonal(zeros, scale_2d)
        if scale_2d is None:
            prior_logdet = jnp.asarray(self._unit_logdet_r_f64, dtype=dtype)
        else:
            prior_logdet = 2.0 * jnp.sum(jnp.log(bqr_diag))
        return SecondOrderPriorState(bqr_diagonal=bqr_diag, prior_logdet=prior_logdet)

    def prepare_prior_diagonal(
        self, scale: Array | None, dtype=None,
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

        def diag_terms(d_vals, seen_mask, scl, log_str):
            log_r = log_str if scl is None else log_str + jnp.log(scl.astype(dtype))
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
                return jnp.zeros((), dtype=dtype)
            inv_sigma = lax.rsqrt(src_data.noise_variance.astype(dtype))
            has_native_support = (
                hasattr(self._simulator, "apply_source_native_render")
                and hasattr(self._simulator, "apply_source_native_psf")
            )

            def run_supported(vals):
                s_data, seen_l, scl, inv_sig, log_str = vals[:5]
                return self._zero_order_supported_logdet(
                    s_data, seen_l, scl, inv_sig, log_str,
                )

            def run_exact_obs(vals):
                # The zero-order prior is diagonal, so factor the small
                # observation-space determinant at any source-grid size.
                s_data, _, scl, inv_sig, log_str = vals[:5]

                def row(idx):
                    basis = jax.nn.one_hot(idx, n_data, dtype=dtype) * inv_sig[idx]
                    return self._simulator.apply_source_data_adjoint(basis, s_data).astype(dtype)

                design = lax.map(row, jnp.arange(n_data), batch_size=min(16, n_data))
                inv_sqrt_scale = 1.0 if scl is None else lax.rsqrt(scl.astype(dtype))
                return _exact_design_logdet(design, lambda rows: rows * inv_sqrt_scale, log_str)

            if n_data <= _EXACT_ZERO_ORDER_MAX_DIM:
                exact_operand = (src_data, seen, scale, inv_sigma, log_strength)
                if has_native_support:
                    # The data bound dominates the Gram, so a zero diagonal
                    # excludes that source direction from the determinant ratio.
                    return _proposal_cond(
                        jnp.count_nonzero(seen) <= _EXACT_ZERO_ORDER_MAX_DIM,
                        run_supported,
                        run_exact_obs,
                        exact_operand,
                    )
                return run_exact_obs(exact_operand)

            def run_scored(vals):
                s_data, seen_l, scl, inv_sig, log_str, d_vals = vals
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
            log_r = log_strength if scale is None else log_strength + jnp.log(scale.astype(dtype))
            log_d = jnp.where(seen, jnp.log(jnp.where(seen, d_flat, 1.0)), -jnp.inf)
            sqrt_r_over_p = jnp.exp(-0.5 * jax.nn.softplus(log_d - log_r))
            resolution = max(
                _GK_BREAKDOWN_TOL,
                np.sqrt(2.0) * _GK_RELATIVE_TOL_FACTOR * jnp.finfo(dtype).eps,
            )
            resolved = jnp.all(sqrt_r_over_p > resolution)
            operand = (src_data, seen, scale, inv_sigma, log_strength, d_flat)
            if has_native_support:
                # The data bound dominates the Gram, so a zero diagonal
                # excludes that source direction from the determinant ratio.
                small_support = jnp.count_nonzero(seen) <= _EXACT_ZERO_ORDER_MAX_DIM
                branch_idx = jnp.where(
                    small_support,
                    jnp.int32(0),
                    jnp.where(resolved, jnp.int32(1), jnp.int32(2)),
                )
                return _proposal_switch(
                    branch_idx,
                    (
                        run_supported,
                        run_scored,
                        lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                    ),
                    operand,
                )
            return _proposal_cond(
                resolved,
                run_scored,
                lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                operand,
            )

        _, logdet_p_minus_r, inv_sqrt_p = diag_terms(d_flat, seen, scale, log_strength)
        probes = jnp.asarray(self._probes_f64, dtype=dtype)

        def mv_zero(y: Array) -> Array:
            return inv_sqrt_p * source_operator.matvec(inv_sqrt_p * y)

        corr = probing_slq_trace_log(mv_zero, probes, k_zero, sum_mode=True)
        return logdet_p_minus_r + corr

    def _first_order_logdet(
        self, source_operator, reg_data, lam, d_flat, prior_diagonal, *, has_data_factors: bool,
    ) -> Array:
        dtype = d_flat.dtype
        physical_scale = reg_data.scale_factor.astype(dtype)
        inv_sqrt_scale = lax.rsqrt(physical_scale)
        scale = reg_data.scale
        scale_2d = None if scale is None else scale.astype(dtype).reshape(self._n, self._n)

        cached_prior = None
        if isinstance(prior_diagonal, (jax.Array, np.ndarray)):
            arr = jnp.asarray(prior_diagonal)
            if arr.dtype == dtype and arr.shape == (self._n_source,):
                cached_prior = arr

        if not has_data_factors:
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            relative = d_flat / lam
            normalized = relative.reshape(self._n, self._n) / physical_scale
            levels, last, diagonal = _factor_first_order_cr(normalized, scale_2d)
            prior_diag = (
                _prior_cr_diagonal(jnp.zeros_like(normalized), scale_2d)
                if cached_prior is None
                else cached_prior
            )
            ratio = _matched_pivot_logdet_ratio(diagonal, prior_diag)
            return ratio + self._curvature_matvec_correction(
                source_operator, lam, (levels, last, inv_sqrt_scale), probes,
                self._cr_to_source, self._cr_to_probe,
            )

        has_data = jnp.any(d_flat != 0)
        safe_lam = jnp.where(has_data, lam, jnp.ones_like(lam))
        relative = jnp.where(has_data, d_flat / safe_lam, jnp.zeros_like(d_flat))
        normalized = relative.reshape(self._n, self._n) / physical_scale
        all_finite = (
            jnp.all(jnp.isfinite(normalized))
            & jnp.isfinite(physical_scale)
            & (physical_scale > 0)
        )
        if scale_2d is not None:
            all_finite = all_finite & jnp.all(jnp.isfinite(scale_2d)) & jnp.all(scale_2d > 0)

        min_prior = jnp.asarray(self._unit_min_eigenvalue, dtype=dtype)
        if scale_2d is not None:
            min_prior = min_prior * jnp.minimum(1.0, jnp.min(scale_2d))
        near_identity = jnp.max(normalized) <= 0.5 * min_prior

        branch_idx = jnp.where(
            ~has_data,
            jnp.int32(0),
            jnp.where(
                ~all_finite,
                jnp.int32(1),
                jnp.where(near_identity, jnp.int32(2), jnp.int32(3)),
            ),
        )

        def run_cr(vals, *, use_complement: bool):
            source, reg, strength, rel, norm, s2d, inv_s, prior = vals
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            levels, last, diagonal = _factor_first_order_cr(norm, s2d)
            if prior is None:
                prior = _prior_cr_diagonal(jnp.zeros_like(norm), s2d)
            ratio = _matched_pivot_logdet_ratio(diagonal, prior)
            factor = (levels, last, inv_s)
            if use_complement:
                corr = self._log_complement_correction(
                    source, strength, rel, factor, probes,
                    self._cr_to_source, self._cr_to_probe,
                )
            else:
                corr = self._augmented_gk_correction(
                    source, reg, strength, factor, probes,
                    self._cr_to_source, self._cr_to_probe,
                )
            return ratio + corr

        operand = (
            source_operator, reg_data, lam, relative, normalized, scale_2d,
            inv_sqrt_scale, cached_prior,
        )
        return _proposal_switch(
            branch_idx,
            (
                lambda _: jnp.zeros((), dtype=dtype),
                lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                lambda vals: run_cr(vals, use_complement=True),
                lambda vals: run_cr(vals, use_complement=False),
            ),
            operand,
        )

    def _second_order_logdet(
        self, source_operator, reg_data, lam, d_flat, prior_diagonal, *, has_data_factors: bool,
    ) -> Array:
        dtype = d_flat.dtype
        physical_scale = reg_data.scale_factor.astype(dtype)
        inv_sqrt_scale = lax.rsqrt(physical_scale)
        scale = reg_data.scale
        scale_2d = None if scale is None else scale.astype(dtype).reshape(self._n, self._n)

        cached_bqr_diag = None
        cached_prior_logdet = None
        if isinstance(prior_diagonal, SecondOrderPriorState):
            if prior_diagonal.bqr_diagonal.dtype == dtype:
                cached_bqr_diag = prior_diagonal.bqr_diagonal
            if prior_diagonal.prior_logdet.dtype == dtype:
                cached_prior_logdet = prior_diagonal.prior_logdet
        elif isinstance(prior_diagonal, (jax.Array, np.ndarray)):
            # Backward-compatible legacy 1D BQR prior diagonal array.
            arr = jnp.asarray(prior_diagonal)
            if arr.dtype == dtype and arr.shape == (self._n_source,):
                cached_bqr_diag = arr

        if not has_data_factors:
            # Kept for curvature-only callers that expose just a matvec.
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            relative = d_flat / lam
            normalized = relative.reshape(self._n, self._n) / physical_scale
            factor = _factor_2nd_order_bqr(normalized, scale_2d)
            diagonal = _bqr_diagonal(factor)
            prior_bqr = (
                _prior_bqr_diagonal(jnp.zeros_like(normalized), scale_2d)
                if cached_bqr_diag is None
                else cached_bqr_diag
            )
            ratio = _matched_pivot_logdet_ratio(diagonal, prior_bqr)
            return ratio + self._curvature_matvec_correction(
                source_operator, lam, _bqr_inverse(factor, inv_sqrt_scale), probes,
                apply_bqr_rinv, apply_bqr_rtinv,
            )

        has_data = jnp.any(d_flat != 0)
        safe_lam = jnp.where(has_data, lam, jnp.ones_like(lam))
        relative = jnp.where(has_data, d_flat / safe_lam, jnp.zeros_like(d_flat))
        normalized = relative.reshape(self._n, self._n) / physical_scale
        all_finite = (
            jnp.all(jnp.isfinite(normalized))
            & jnp.isfinite(physical_scale)
            & (physical_scale > 0)
        )
        if scale_2d is not None:
            all_finite = all_finite & jnp.all(jnp.isfinite(scale_2d)) & jnp.all(scale_2d > 0)
        valid_nonzero = has_data & all_finite

        min_prior = jnp.asarray(self._unit_min_eigenvalue, dtype=dtype)
        if scale_2d is not None:
            min_prior = min_prior * jnp.minimum(1.0, jnp.min(scale_2d))
        near_identity = jnp.max(normalized) <= 0.5 * min_prior

        # Only run normal-equations CR when data is nonzero, finite, and above
        # the near-identity regime; _checked_second_order_cr also enforces a
        # backward-error conditioning guard so ill-conditioned Float32 systems
        # automatically fall back to matched-pivot Square-Root BQR.
        post_ok, post_cr_factors = _run_checked_second_order_cr(
            valid_nonzero & ~near_identity, normalized, scale_2d,
        )

        branch_idx = jnp.where(
            ~has_data,
            jnp.int32(0),
            jnp.where(
                ~all_finite,
                jnp.int32(1),
                jnp.where(
                    near_identity,
                    jnp.int32(3),
                    jnp.where(post_ok, jnp.int32(2), jnp.int32(4)),
                ),
            ),
        )

        def run_cr_gk(vals):
            source, reg, strength, _, norm, s2d, inv_s, bqr_prior, prior_ld, cr_factors = vals
            levels, last, diagonal = cr_factors
            if prior_ld is not None:
                prior_logdet = prior_ld
            elif s2d is None:
                prior_logdet = jnp.asarray(self._unit_logdet_r_f64, dtype=dtype)
            else:
                if bqr_prior is None:
                    # Moving-mass or dynamic-rho adaptive fits cannot reuse a
                    # cached SecondOrderPriorState, and the unshifted 2nd-order
                    # prior (D = 0, cond ~ n^4) requires square-root BQR in f32.
                    bqr_prior = _prior_bqr_diagonal(jnp.zeros_like(norm), s2d)
                prior_logdet = 2.0 * jnp.sum(jnp.log(bqr_prior))
            physical = jnp.asarray(self._cr_physical_nodes)
            cr_probes = jnp.asarray(self._cr_probes_f64, dtype=dtype)
            ratio = (
                2.0 * jnp.sum(jnp.log(jnp.where(physical, diagonal, jnp.asarray(1.0, dtype=dtype))))
                - prior_logdet
            )
            corr = self._augmented_gk_correction(
                source, reg, strength, (levels, last, inv_s), cr_probes,
                self._cr_to_source, self._cr_to_probe,
            )
            return ratio + corr

        def run_bqr(vals, *, use_complement: bool):
            source, reg, strength, rel, norm, s2d, inv_s, bqr_prior, _, _ = vals
            probes = jnp.asarray(self._probes_f64, dtype=dtype)
            factor = _factor_2nd_order_bqr(norm, s2d)
            diagonal = _bqr_diagonal(factor)
            if bqr_prior is None:
                bqr_prior = _prior_bqr_diagonal(jnp.zeros_like(norm), s2d)
            ratio = _matched_pivot_logdet_ratio(diagonal, bqr_prior)
            inv_factor = _bqr_inverse(factor, inv_s)
            if use_complement:
                corr = self._log_complement_correction(
                    source, strength, rel, inv_factor, probes,
                    apply_bqr_rinv, apply_bqr_rtinv,
                )
            else:
                corr = self._augmented_gk_correction(
                    source, reg, strength, inv_factor, probes,
                    apply_bqr_rinv, apply_bqr_rtinv,
                )
            return ratio + corr

        operand = (
            source_operator, reg_data, lam, relative, normalized, scale_2d,
            inv_sqrt_scale, cached_bqr_diag, cached_prior_logdet, post_cr_factors,
        )
        return _proposal_switch(
            branch_idx,
            (
                lambda _: jnp.zeros((), dtype=dtype),
                lambda _: jnp.asarray(jnp.nan, dtype=dtype),
                run_cr_gk,
                lambda vals: run_bqr(vals, use_complement=True),
                lambda vals: run_bqr(vals, use_complement=False),
            ),
            operand,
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
        self, source, lam, factor, probes, to_source, to_probe,
    ) -> Array:
        steps = min(self._n_source, self._lanczos_steps)

        def mv(v):
            return to_probe(factor, source.matvec(to_source(factor, v)) / lam)

        return probing_slq_trace_log(mv, probes, steps, sum_mode=True)

    def _augmented_gk_correction(
        self, source, reg, strength, factor, probes, to_source, to_probe,
    ) -> Array:
        steps = min(self._n_source, self._lanczos_steps)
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

    def _log_complement_correction(
        self, source, strength, relative, factor, probes, to_source, to_probe,
    ) -> Array:
        steps = min(self._n_source, self._lanczos_steps)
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
