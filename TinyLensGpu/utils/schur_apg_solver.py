"""Schur-APG matrix-free NNLS solver with fixed-active-set implicit differentiation.

Combines four complementary stages using only the existing ``CurvatureOperator``
and preconditioner interfaces (including ``BlockSchurPreconditioner`` and
``GMGPreconditioner``):

- **Stage 0 (0 matvecs)**: Factor-form column-equilibrated QR Lawson-Hanson NNLS
  on the small lens-light Schur complement ``schur_chol`` to eliminate collinear
  multi-component (e.g., MGE) lens-light sign oscillations before the first PCG call.
- **Stage 1 (Masked Block-Schur PCG + Hysteresis Lens Refresh)**: Solves global
  2D source regularization and source/lens cross-coupling with
  ``MaskedBlockSchurPreconditioner`` (exact masked Schur complement via QR,
  1x source-preconditioner solve with all source pixels free). Short-circuits
  immediately when the solution is already non-negative within tolerance.
- **Stage 2 (Preconditioned Active-Set Projected Newton)**: Warm-started
  GMG / Masked-Block-Schur PCG subspace solves with progressive inexact
  tolerances, exact monotone quadratic line search, guarded deadbanded
  active-set updates, and an exact-line-search projected-gradient safeguard on
  stagnation or cycling. Converges rapidly on both first-order and stiff
  second-order (biharmonic) regularization operators.
- **Stage 3 (Optional Guarded Active-Set Polish)**: Warm-started masked
  Block-Schur PCG refinement with flip-damped PDAS source updates,
  anti-cycling Lawson-Hanson lens updates, and Float32-safe PCG tolerance floors
  for tight KKT and first-order implicit differentiation.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import Array, lax

from TinyLensGpu.utils.cg_solver import (
    BlockSchurPreconditioner,
    GMGPreconditioner,
    apply_preconditioner,
    apply_source_preconditioner,
    build_masked_preconditioner,
    preconditioner_diagonal,
)
from TinyLensGpu.utils.curvature_operator import CurvatureOperator


def _is_second_order_gmg(preconditioner) -> bool:
    """Return True when the source preconditioner is a second-order GMG V-cycle."""
    src = (
        preconditioner.source_preconditioner
        if isinstance(preconditioner, BlockSchurPreconditioner)
        else preconditioner
    )
    return (
        isinstance(src, GMGPreconditioner)
        and src.hierarchy.reg_type == "second-order"
    )


class SchurAPGInfo(NamedTuple):
    """Forward diagnostics for :func:`schur_apg_nnls_solve`.

    Raw solves leave ``kkt_violation`` and ``min_active_residual`` as NaN; the
    implicit-gradient wrapper fills both fields.
    """

    n_iter: Array
    n_matvec: Array
    n_precond: Array
    convergence_metric: Array
    converged: Array
    failed: Array
    kkt_violation: Array
    min_active_residual: Array


def _safe_diag_scale(preconditioner, size: int, dtype) -> tuple[Array, Array]:
    """Return ``(safe_diag, inv_sqrt_diag)`` for diagonal equilibration."""
    eps = jnp.finfo(dtype).eps
    diag = preconditioner_diagonal(preconditioner, size).astype(dtype)
    fallback = jnp.asarray(10.0 * eps, dtype) * jnp.maximum(jnp.max(jnp.abs(diag)), 1.0)
    safe_diag = jnp.where(jnp.isfinite(diag) & (diag > 0.0), diag, fallback)
    inv_sqrt = lax.rsqrt(safe_diag)
    return safe_diag, inv_sqrt


_CANCEL_ULP_FACTOR = 8.0


def _kkt_comp_metric(
    x: Array,
    Ax: Array,
    b: Array,
    safe_diag: Array | None = None,
) -> Array:
    """Componentwise normalized KKT metric for non-negative ``x >= 0``.

    Checks ``x > 0`` per component rather than against a global ``max(|x|)``
    threshold so a bright basis cannot mask positive-gradient violations on
    smaller coordinates. When ``safe_diag`` is supplied, subtracts the local
    floating-point cancellation floor ``8 * eps * safe_diag * |x|`` so sub-ULP
    stencil cancellation on stiff second-order operators cannot block
    convergence in Float32 while keeping genuine KKT violations and Float64
    checks strictly tight.
    """
    dtype = b.dtype
    g = Ax - b
    pg = jnp.where(x > 0.0, g, jnp.minimum(g, 0.0))
    abs_pg = jnp.abs(pg)
    if safe_diag is not None:
        eps = jnp.asarray(jnp.finfo(dtype).eps, dtype)
        cancel_floor = jnp.asarray(_CANCEL_ULP_FACTOR, dtype) * eps * safe_diag * jnp.abs(x)
        abs_pg = jnp.maximum(abs_pg - cancel_floor, jnp.asarray(0.0, dtype))
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(Ax), jnp.abs(b)))
    return jnp.max(abs_pg / scale)


def _diag_energy_gap(x: Array, Ax: Array, b: Array, inv_sqrt: Array) -> Array:
    """Equilibrated projected-gradient quadratic energy estimate ``0.5 ||D^{-1/2} pg||_2^2``."""
    g = Ax - b
    pg = jnp.where(x > 0.0, g, jnp.minimum(g, 0.0))
    spg = inv_sqrt * pg
    return jnp.asarray(0.5, b.dtype) * jnp.dot(spg, spg)


def _quad_objective(x: Array, Ax: Array, b: Array) -> Array:
    """Evaluate quadratic objective ``0.5 * x^T A x - b^T x``."""
    dtype = b.dtype
    return jnp.asarray(0.5, dtype) * jnp.dot(x, Ax - jnp.asarray(2.0, dtype) * b)


def _meets_convergence_target(
    metric: Array,
    gap: Array,
    rtol: Array,
    use_gap: bool,
    gap_tol: Array,
) -> Array:
    """Return True iff KKT metric (and optional diagonal energy gap) meet target."""
    ok = jnp.isfinite(metric) & (metric <= rtol)
    if use_gap:
        ok = ok & jnp.isfinite(gap) & (gap <= gap_tol)
    return ok


def _convergence_score(
    metric: Array,
    gap: Array,
    rtol: Array,
    use_gap: bool,
    gap_tol: Array,
    tiny: Array,
) -> Array:
    """Scalar comparison score normalizing KKT metric and optional diagonal gap."""
    if not use_gap:
        return metric
    return jnp.maximum(
        metric / jnp.maximum(rtol, tiny),
        gap / jnp.maximum(gap_tol, tiny),
    )


def _solve_small_spd_nnls_qr(
    schur_chol: Array,
    rhs: Array,
    max_iter: int = 80,
) -> tuple[Array, Array]:
    """Factor-form QR Lawson-Hanson NNLS for ``min_{x >= 0} 0.5 x^T (L L^T) x - rhs^T x``."""
    n_l = schur_chol.shape[0]
    dtype = schur_chol.dtype
    eps = jnp.finfo(dtype).eps

    y = jsl.solve_triangular(schur_chol, rhs, lower=True)
    factor_t = schur_chol.T
    col_scale = jnp.maximum(jnp.linalg.norm(factor_t, axis=0), jnp.asarray(eps, dtype))
    a_hat = factor_t / col_scale[None, :]
    target = jnp.concatenate([y, jnp.zeros(n_l, dtype=dtype)], axis=0)
    y_norm = jnp.maximum(jnp.linalg.norm(y), jnp.asarray(1.0, dtype))

    x0 = jnp.zeros(n_l, dtype=dtype)
    free0 = jnp.zeros(n_l, dtype=bool)

    def solve_face(free_bool: Array) -> Array:
        f = free_bool.astype(dtype)
        stacked = jnp.concatenate([a_hat * f[None, :], jnp.diag(1.0 - f)], axis=0)
        q_mat, r_mat = jnp.linalg.qr(stacked, mode="reduced")
        diag_abs = jnp.abs(jnp.diag(r_mat))
        safe = jnp.all(jnp.isfinite(r_mat)) & (
            jnp.min(diag_abs) > jnp.asarray(100.0 * eps, dtype)
        )
        z_qr = f * jsl.solve_triangular(r_mat, q_mat.T @ target, lower=False)
        stacked_reg = jnp.concatenate(
            [stacked, jnp.asarray(1e-5, dtype) * jnp.diag(f)], axis=0
        )
        target_reg = jnp.concatenate([target, jnp.zeros(n_l, dtype=dtype)], axis=0)
        q_reg, r_reg = jnp.linalg.qr(stacked_reg, mode="reduced")
        z_reg = f * jsl.solve_triangular(r_reg, q_reg.T @ target_reg, lower=False)
        return jnp.where(safe, z_qr, z_reg)

    def outer_cond(st):
        _, _, k, done = st
        return (~done) & (k < max_iter)

    def outer_body(st):
        x, free, k, _ = st
        grad = a_hat.T @ (a_hat @ x - y)
        dual_score = jnp.where(~free, -grad, -jnp.inf)
        best_j = jnp.argmax(dual_score)
        best_val = dual_score[best_j]
        tol = jnp.asarray(100.0 * eps, dtype) * y_norm
        done = best_val <= tol

        def step_add(_):
            free_try = free.at[best_j].set(True)

            def inner_cond(ist):
                _, _, _, ik, inner_done = ist
                return (~inner_done) & (ik < n_l + 2)

            def inner_body(ist):
                xc, fc, _, ik, _ = ist
                z = solve_face(fc)
                min_free = jnp.min(jnp.where(fc, z, jnp.inf))
                feasible = min_free > 0.0

                def do_drop(_):
                    denom = xc - z
                    neg_mask = fc & (z <= 0.0) & (denom > 0.0)
                    ratios = jnp.where(
                        neg_mask, xc / jnp.where(neg_mask, denom, 1.0), jnp.inf
                    )
                    alpha = jnp.clip(jnp.min(ratios), 0.0, 1.0)
                    x_new = jnp.maximum(xc + alpha * (z - xc), 0.0)
                    drop_idx = jnp.argmin(ratios)
                    hit = fc & ((x_new <= 0.0) | (jnp.arange(n_l) == drop_idx))
                    fc_new = fc & (~hit)
                    return (
                        jnp.where(fc_new, x_new, 0.0),
                        fc_new,
                        z,
                        ik + 1,
                        jnp.asarray(False),
                    )

                return lax.cond(
                    feasible,
                    lambda _: (jnp.where(fc, z, 0.0), fc, z, ik + 1, jnp.asarray(True)),
                    do_drop,
                    operand=None,
                )

            x_fin, f_fin, _, _, _ = lax.while_loop(
                inner_cond,
                inner_body,
                (x, free_try, x, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False)),
            )
            return x_fin, f_fin

        x_next, free_next = lax.cond(done, lambda _: (x, free), step_add, operand=None)
        return (x_next, free_next, k + 1, done)

    xf_hat, freef, _, _ = lax.while_loop(
        outer_cond,
        outer_body,
        (x0, free0, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False)),
    )
    return jnp.maximum(xf_hat / col_scale, 0.0), freef.astype(dtype)


def _schur_initial_lens_free_qr(
    preconditioner: BlockSchurPreconditioner,
    b: Array,
) -> tuple[Array, Array]:
    """Compute initial lens free mask and amplitudes via QR Schur-complement NNLS."""
    dtype = b.dtype
    src_chols = preconditioner.source_chols
    src_masks = preconditioner.source_masks
    cross = preconditioner.cross
    schur_chol = preconditioner.schur_chol
    n_source = cross.shape[0]
    bs, bl = b[:n_source], b[n_source:]
    u_s = apply_source_preconditioner(src_chols, src_masks, bs)
    if preconditioner.inv_cross is not None:
        rhs_schur = bl - preconditioner.inv_cross.T @ bs
        xl_init, free_l = _solve_small_spd_nnls_qr(schur_chol, rhs_schur)
        xs_init = jnp.maximum(u_s - preconditioner.inv_cross @ xl_init, 0.0)
    else:
        rhs_schur = bl - cross.T @ u_s
        xl_init, free_l = _solve_small_spd_nnls_qr(schur_chol, rhs_schur)
        xs_init = jnp.maximum(
            apply_source_preconditioner(src_chols, src_masks, bs - cross @ xl_init),
            0.0,
        )
    free_s = jnp.ones(n_source, dtype=dtype)
    return jnp.concatenate([free_s, free_l]), jnp.concatenate([xs_init, xl_init])


def _masked_pcg_solve(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    free: Array,
    x0: Array | None,
    inv_sqrt_diag: Array,
    max_iter: int | Array,
    rtol: Array,
    comp_rtol: Array | None = None,
    diag_gap_tol: float = 0.0,
    atol: float = 1e-12,
    use_exact_schur: bool = True,
    source_all_free: bool = False,
    gmg_clamp_penalty: float = 0.0,
    cache_masked_cross: bool = False,
):
    """Masked PCG on ``A_FF x_F = b_F, x_A = 0`` with exact masked Schur preconditioning."""
    dtype = b.dtype
    masked_precond = build_masked_preconditioner(
        preconditioner,
        free,
        use_exact_schur=use_exact_schur,
        source_all_free=source_all_free,
        gmg_clamp_penalty=gmg_clamp_penalty,
        cache_masked_cross=cache_masked_cross,
    )
    b_f = free * b
    b_scaled = inv_sqrt_diag * b_f
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype)
    diag_est = jnp.asarray(1.0, dtype) / (inv_sqrt_diag * inv_sqrt_diag)

    def _comp_viol_mask(x_vec: Array, r_vec: Array) -> Array:
        cancel_floor = (
            jnp.asarray(_CANCEL_ULP_FACTOR, dtype) * eps * diag_est * jnp.abs(x_vec)
        )
        eff_r = jnp.maximum(jnp.abs(r_vec) - cancel_floor, jnp.asarray(0.0, dtype))
        comp_scale = jnp.maximum(
            1.0, jnp.maximum(jnp.abs(b_f), jnp.abs(b_f - r_vec))
        )
        return (~(eff_r / comp_scale <= comp_rtol)).astype(dtype)

    if x0 is None:
        x_init = jnp.zeros_like(b)
        r0 = b_f
        z0 = free * apply_preconditioner(masked_precond, r0)
        init_rows = [b_f * b_f, b_scaled * b_scaled, r0 * z0]
        if comp_rtol is not None:
            init_rows.append(_comp_viol_mask(x_init, r0))
        init_stats = jnp.sum(jnp.stack(init_rows, axis=0), axis=1)
        b_norm2, b_sc2, rz0 = init_stats[0], init_stats[1], init_stats[2]
        r0_norm2, r0_sc2 = b_norm2, b_sc2
        comp_viol0 = init_stats[3] if comp_rtol is not None else jnp.asarray(0.0, dtype)
        rz_b = jnp.maximum(rz0, jnp.asarray(0.0, dtype))
        is_zero = None
    else:
        x_init = free * x0
        is_zero = jnp.all(x_init == 0.0)
        Ax0 = lax.cond(is_zero, lambda _: jnp.zeros_like(b), operator.matvec, x_init)
        r0 = free * (b - Ax0)
        z0 = free * apply_preconditioner(masked_precond, r0)
        r0_scaled = inv_sqrt_diag * r0
        init_rows = [
            b_f * b_f,
            b_scaled * b_scaled,
            r0 * r0,
            r0_scaled * r0_scaled,
            r0 * z0,
        ]
        if comp_rtol is not None:
            init_rows.append(_comp_viol_mask(x_init, r0))
        init_stats = jnp.sum(jnp.stack(init_rows, axis=0), axis=1)
        b_norm2, b_sc2, r0_norm2, r0_sc2, rz0 = (
            init_stats[0],
            init_stats[1],
            init_stats[2],
            init_stats[3],
            init_stats[4],
        )
        comp_viol0 = init_stats[5] if comp_rtol is not None else jnp.asarray(0.0, dtype)
        rz_zero = jnp.asarray(0.0, rz0.dtype)
        rz_b = lax.cond(
            is_zero,
            lambda _: jnp.maximum(rz0, rz_zero),
            lambda _: jnp.maximum(
                jnp.dot(b_f, free * apply_preconditioner(masked_precond, b_f)),
                rz_zero,
            ),
            operand=None,
        )

    p0 = z0
    tol = rtol * jnp.sqrt(b_norm2) + atol
    scaled_tol = rtol * jnp.sqrt(b_sc2) + atol
    if diag_gap_tol > 0.0:
        scaled_tol = jnp.minimum(
            scaled_tol, jnp.sqrt(jnp.asarray(2.0 * diag_gap_tol, dtype))
        )
    precond_tol = (rtol * rtol) * rz_b + atol * atol

    def is_conv(
        r_norm: Array, scaled_r_norm: Array, rz_val: Array, comp_viol: Array,
    ) -> Array:
        ok = (r_norm <= tol) & (scaled_r_norm <= scaled_tol) & (rz_val <= precond_tol)
        if comp_rtol is not None:
            ok = ok & (comp_viol == 0.0)
        return ok

    init_state = (
        x_init,
        r0,
        z0,
        p0,
        rz0,
        jnp.asarray(0, dtype=jnp.int32),
        is_conv(jnp.sqrt(r0_norm2), jnp.sqrt(r0_sc2), rz0, comp_viol0),
        jnp.asarray(False),
    )

    def cond(state):
        _, _, _, _, _, k, conv, fail = state
        return (~conv) & (~fail) & (k < max_iter)

    def body(state):
        x, r, z, p, rz_old, k, _, _ = state
        Ap = free * operator.matvec(p)
        pAp = jnp.dot(p, Ap)
        broken = (~jnp.isfinite(pAp)) | (pAp <= 0.0)
        safe_pAp = jnp.where(pAp > 0.0, pAp, 1.0)
        alpha = jnp.where(pAp > 0.0, rz_old / safe_pAp, 0.0)
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = free * apply_preconditioner(masked_precond, r_new)

        # Single fused reduction for (r·z, ||r||^2, ||D^{-1/2} r||^2,
        # nonfinite(x), and optional componentwise residual violations).
        r_scaled = inv_sqrt_diag * r_new
        rows = [
            r_new * z_new,
            r_new * r_new,
            r_scaled * r_scaled,
            (~jnp.isfinite(x_new)).astype(dtype),
        ]
        if comp_rtol is not None:
            rows.append(_comp_viol_mask(x_new, r_new))
        stats = jnp.sum(jnp.stack(rows, axis=0), axis=1)
        rz_new, r_norm2_new, r_sc2_new, x_nonfin = (
            stats[0],
            stats[1],
            stats[2],
            stats[3],
        )
        comp_viol_new = stats[4] if comp_rtol is not None else jnp.asarray(0.0, dtype)

        beta = jnp.where(rz_old > 0.0, rz_new / rz_old, 0.0)
        p_new = z_new + beta * p
        r_norm = jnp.sqrt(r_norm2_new)
        scaled_r_norm = jnp.sqrt(r_sc2_new)
        conv = is_conv(r_norm, scaled_r_norm, rz_new, comp_viol_new)
        fail = (
            broken
            | (~jnp.isfinite(rz_new))
            | (~jnp.isfinite(r_norm))
            | (x_nonfin > 0.0)
        )
        return (x_new, r_new, z_new, p_new, rz_new, k + 1, conv, fail)

    x_fin, _, _, _, _, k_fin, conv_fin, fail_fin = lax.while_loop(
        cond, body, init_state
    )
    if is_zero is None:
        n_mv = k_fin
        n_pr = k_fin + jnp.asarray(1, dtype=jnp.int32)
    else:
        n_mv = k_fin + jnp.where(
            is_zero, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
        )
        n_pr = k_fin + jnp.where(
            is_zero, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(2, dtype=jnp.int32)
        )
    return x_fin, k_fin, conv_fin, fail_fin, n_mv, n_pr


def _exact_monotone_step(
    x: Array,
    Ax: Array,
    y: Array,
    Ay: Array,
    y_pos: Array,
    Ay_pos: Array,
    b: Array,
    all_nn: Array,
) -> tuple[Array, Array, Array]:
    """Select the lowest-objective feasible point on ``[x, y_pos]`` and ``[x, y]``.

    Uses zero extra matvecs by reusing ``(Ax, Ay, Ay_pos)`` and accepts a
    feasible Newton iterate ``y`` directly on Float32 objective ties so tight
    KKT refinements are never discarded by rounding noise.
    """
    dtype = b.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    g = Ax - b
    f_cur = _quad_objective(x, Ax, b)
    tol_f = jnp.asarray(16.0, dtype) * eps * jnp.maximum(jnp.abs(f_cur), one)

    # Candidate 1: exact quadratic minimizer on the feasible segment [x, y_pos].
    d1 = y_pos - x
    Ad1 = Ay_pos - Ax
    num1 = -jnp.dot(g, d1)
    den1 = jnp.dot(d1, Ad1)
    f_ypos = _quad_objective(y_pos, Ay_pos, b)
    safe_den1 = jnp.where(den1 > zero, den1, one)
    alpha1 = jnp.where(
        den1 > eps * jnp.maximum(jnp.abs(num1), one),
        jnp.clip(num1 / safe_den1, zero, one),
        jnp.where(f_ypos <= f_cur + tol_f, one, zero),
    )
    take_full1 = (alpha1 >= one) | (all_nn & (f_ypos <= f_cur + tol_f))
    x_c1 = jnp.where(take_full1, y_pos, jnp.maximum(x + alpha1 * d1, zero))
    Ax_c1 = jnp.where(take_full1, Ay_pos, Ax + alpha1 * Ad1)
    f_c1 = jnp.where(take_full1, f_ypos, _quad_objective(x_c1, Ax_c1, b))

    # Candidate 2: exact feasible step along the Newton ray [x, y] (when ~all_nn).
    p = y - x
    Ap = Ay - Ax
    neg = y < zero
    denom_ray = x - y
    safe_denom = jnp.where(neg & (denom_ray > zero), denom_ray, one)
    ratios = jnp.where(
        neg, jnp.where(denom_ray > zero, x / safe_denom, zero), jnp.inf
    )
    alpha_max = jnp.where(all_nn, one, jnp.clip(jnp.min(ratios), zero, one))
    num2 = -jnp.dot(g, p)
    den2 = jnp.dot(p, Ap)
    safe_den2 = jnp.where(den2 > zero, den2, one)
    alpha2 = jnp.where(
        (alpha_max > zero) & (den2 > zero) & (num2 > zero),
        jnp.clip(num2 / safe_den2, zero, alpha_max),
        zero,
    )
    x_c2 = jnp.maximum(x + alpha2 * p, zero)
    Ax_c2 = Ax + alpha2 * Ap
    f_c2 = _quad_objective(x_c2, Ax_c2, b)

    fin1 = jnp.all(jnp.isfinite(x_c1)) & jnp.all(jnp.isfinite(Ax_c1)) & jnp.isfinite(f_c1)
    fin2 = (
        (~all_nn)
        & jnp.all(jnp.isfinite(x_c2))
        & jnp.all(jnp.isfinite(Ax_c2))
        & jnp.isfinite(f_c2)
    )
    f1_eff = jnp.where(fin1, f_c1, jnp.inf)
    f2_eff = jnp.where(fin2, f_c2, jnp.inf)

    use_c2 = (f2_eff < f1_eff) & (f2_eff < f_cur)
    moved1 = jnp.max(jnp.abs(x_c1 - x)) > zero
    accept_c1 = fin1 & (
        (f1_eff < f_cur) | (all_nn & (f1_eff <= f_cur + tol_f) & moved1)
    )
    use_c1 = (~use_c2) & accept_c1
    x_next = jnp.where(use_c2, x_c2, jnp.where(use_c1, x_c1, x))
    Ax_next = jnp.where(use_c2, Ax_c2, jnp.where(use_c1, Ax_c1, Ax))
    improved = use_c1 | use_c2
    return x_next, Ax_next, improved


def _projected_gradient_safeguard_step(
    operator: CurvatureOperator,
    b: Array,
    inv_sqrt: Array,
    x: Array,
    Ax: Array,
) -> tuple[Array, Array, Array]:
    """Execute one exact-line-search equilibrated projected-gradient step."""
    dtype = b.dtype
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    g = Ax - b
    pg_scaled = jnp.where((x > zero) | (g < zero), -(inv_sqrt * g), zero)
    d = inv_sqrt * pg_scaled
    Ad = operator.matvec(d)
    dAd = jnp.dot(d, Ad)
    gd = -jnp.dot(g, d)
    safe_dAd = jnp.where(dAd > zero, dAd, one)
    tau = jnp.where((dAd > zero) & (gd > zero), gd / safe_dAd, zero)
    tau = jnp.clip(tau, zero, jnp.asarray(1e6, dtype))
    y_trial = x + tau * d
    Ay_trial = Ax + tau * Ad
    xt = jnp.maximum(y_trial, zero)
    all_nn = jnp.all(y_trial >= zero)
    Axt = lax.cond(all_nn, lambda _: Ay_trial, operator.matvec, xt)
    mv_used = jnp.where(
        all_nn,
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(2, dtype=jnp.int32),
    )
    x_next, Ax_next, _ = _exact_monotone_step(
        x, Ax, y_trial, Ay_trial, xt, Axt, b, all_nn,
    )
    return x_next, Ax_next, mv_used


def _damp_flip_subset(cand: Array, score: Array, max_count: int, dtype) -> Array:
    """Restrict large simultaneous flip batches to above-average violators in O(n)."""
    zero = jnp.asarray(0.0, dtype)
    n_cand = jnp.sum(cand)
    need_damp = n_cand > max_count
    safe_score = jnp.where(cand, score, zero)
    mean_s = jnp.sum(safe_score) / jnp.maximum(
        n_cand.astype(dtype), jnp.asarray(1.0, dtype)
    )
    worst_idx = jnp.argmax(score)
    damped = cand & ((score >= mean_s) | (jnp.arange(cand.shape[0]) == worst_idx))
    return jnp.where(need_damp, damped, cand)


def _update_active_set_guarded(
    fc: Array,
    xs: Array,
    Axp: Array,
    b: Array,
    inv_sqrt: Array,
    prev_free: Array,
    prev2_free: Array,
    flip_count: Array,
    ns: int,
    has_l: bool,
    target_rtol: Array,
    use_gap: bool,
    gap_tol_arr: Array,
    gp_gap: Array,
    *,
    damp_flips: bool,
    max_source_flip_frac: float = 0.15,
    source_release_frac: float = 0.25,
) -> tuple[Array, Array, Array]:
    """Guarded, deadbanded, anti-cycling active-set update for source and lens blocks.

    Uses primal feasibility of the subspace iterate ``xs`` to drop negative
    coordinates, feasible projected gradients ``Axp - b`` with a Float32-safe
    deadband to release clamped coordinates, coordinated 1-at-a-time
    Lawson-Hanson updates on collinear lens bases, optional flip-fraction
    damping, and period-2/3 cycle breaking.
    """
    dtype = b.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    n = b.shape[0]
    n_l = n - ns
    gp = Axp - b

    fs_c = fc[:ns] > 0.5
    xs_s = xs[:ns]
    gp_s = gp[:ns]
    Axp_s = Axp[:ns]
    b_s = b[:ns]
    inv_sqrt_s = inv_sqrt[:ns]
    flips_s = flip_count[:ns]

    # Source drops: only drop free coordinates violating primal feasibility
    # (never falsely clamp strictly positive x > 0 due to inexact PCG residuals).
    drop_cand_s = fs_c & ((xs_s < zero) | ((xs_s == zero) & (gp_s >= zero)))
    drop_score_s = jnp.where(
        drop_cand_s,
        jnp.where(xs_s < zero, -xs_s / inv_sqrt_s, jnp.maximum(gp_s, zero) * inv_sqrt_s),
        -jnp.inf,
    )

    # Source releases: evaluate dual violation on the feasible projected gradient
    # with a Float32-safe deadband and raised hysteresis on oscillating pixels.
    src_scale = jnp.maximum(one, jnp.maximum(jnp.abs(Axp_s), jnp.abs(b_s)))
    src_dcomp = jnp.where((~fs_c) & (gp_s < zero), -gp_s / src_scale, zero)
    base_rel_tol = jnp.maximum(
        jnp.asarray(source_release_frac, dtype) * target_rtol,
        jnp.asarray(16.0, dtype) * eps,
    )
    osc_rel_tol = jnp.maximum(jnp.asarray(0.9, dtype) * target_rtol, base_rel_tol)
    eff_rel_tol = jnp.where(flips_s >= 2, osc_rel_tol, base_rel_tol)
    rel_kkt_s = (~fs_c) & (gp_s < zero) & (src_dcomp > eff_rel_tol)
    if use_gap:
        src_gap_contrib = jnp.asarray(0.5, dtype) * jnp.where(
            (~fs_c) & (gp_s < zero),
            (gp_s * inv_sqrt_s) ** 2,
            zero,
        )
        src_gap_floor = jnp.asarray(0.25 / max(ns, 1), dtype) * gap_tol_arr
        rel_gap_s = (
            (gp_gap > gap_tol_arr)
            & (~fs_c)
            & (gp_s < zero)
            & (src_gap_contrib > src_gap_floor)
        )
        rel_cand_s = rel_kkt_s | rel_gap_s
    else:
        rel_cand_s = rel_kkt_s
    rel_score_s = jnp.where(rel_cand_s, -gp_s * inv_sqrt_s, -jnp.inf)

    max_src_flips = max(8, int(max_source_flip_frac * ns))
    if damp_flips:
        drop_s = _damp_flip_subset(drop_cand_s, drop_score_s, max_src_flips, dtype)
        rel_s = _damp_flip_subset(rel_cand_s, rel_score_s, max_src_flips, dtype)
    else:
        # In Stage 2, allow undamped full-wave drops and releases (hysteresis on
        # flips_s >= 2 and the period-2/3 cycle breaker prevent oscillation
        # without choking biharmonic boundary peeling).
        drop_s = drop_cand_s
        rel_s = rel_cand_s

    if has_l:
        fl_c = fc[ns:] > 0.5
        xl = xs[ns:]
        gl_p = gp[ns:]
        Axp_l = Axp[ns:]
        b_l = b[ns:]
        inv_sqrt_l = inv_sqrt[ns:]
        flips_l = flip_count[ns:]

        pviol_l = jnp.where(fl_c & (xl < zero), -xl / inv_sqrt_l, -jnp.inf)
        wn = jnp.argmax(pviol_l)
        has_lens_neg = pviol_l[wn] > zero

        lsc = jnp.maximum(one, jnp.maximum(jnp.abs(Axp_l), jnp.abs(b_l)))
        dcomp_l = jnp.where((~fl_c) & (gl_p < zero), -gl_p / lsc, zero)
        base_lens_tol = jnp.maximum(
            jnp.asarray(0.5, dtype) * target_rtol,
            jnp.asarray(16.0, dtype) * eps,
        )
        osc_lens_tol = jnp.maximum(jnp.asarray(0.95, dtype) * target_rtol, base_lens_tol)
        eff_lens_tol = jnp.where(flips_l >= 2, osc_lens_tol, base_lens_tol)
        kkt_cand_l = (~fl_c) & (gl_p < zero) & (dcomp_l > eff_lens_tol)
        dviol_kkt = jnp.where(kkt_cand_l, -gl_p * inv_sqrt_l, -jnp.inf)
        wd_kkt = jnp.argmax(dviol_kkt)
        release_kkt_l = jnp.any(kkt_cand_l)

        dviol_all = jnp.where((~fl_c) & (gl_p < zero), -gl_p * inv_sqrt_l, -jnp.inf)
        wd_gap = jnp.argmax(dviol_all)
        has_neg_gap_l = dviol_all[wd_gap] > zero

        # Hold source releases during a lens drop so collinear MGE bases settle.
        allow_src_rel = ~has_lens_neg
        fs_pre = (fs_c & (~drop_s)) | (allow_src_rel & rel_s)
        src_unchanged_pre = jnp.all(fs_pre == fs_c)

        if use_gap:
            wd_gap_contrib = jnp.asarray(0.5, dtype) * jnp.where(
                has_neg_gap_l, dviol_all[wd_gap] * dviol_all[wd_gap], zero
            )
            lens_gap_release_floor = jnp.asarray(0.25 / max(n_l, 1), dtype) * gap_tol_arr
            release_gap_l = (gp_gap > gap_tol_arr) & has_neg_gap_l & (
                (wd_gap_contrib > lens_gap_release_floor) | src_unchanged_pre
            )
        else:
            release_gap_l = jnp.asarray(False)

        want_lens_rel = (~has_lens_neg) & (release_kkt_l | release_gap_l)

        if n_l > 1:
            # Coordinate multi-basis (MGE) lens releases with source updates to
            # prevent simultaneous full-batch source/MGE active-set oscillation.
            max_lens_dcomp = jnp.max(dcomp_l)
            max_src_drop_kkt = jnp.max(
                jnp.where(drop_s, jnp.abs(gp_s) / src_scale, zero)
            )
            defer_lens_rel = (
                jnp.any(drop_s)
                & (max_lens_dcomp <= jnp.asarray(2.0, dtype) * max_src_drop_kkt)
                & (~release_gap_l)
            )
            do_lens_rel = want_lens_rel & (~defer_lens_rel)
            fs_n = (fs_c & (~drop_s)) | ((allow_src_rel & (~do_lens_rel)) & rel_s)
        else:
            do_lens_rel = want_lens_rel
            fs_n = fs_pre

        fl_n = jnp.where(
            has_lens_neg,
            fl_c.at[wn].set(False),
            jnp.where(
                do_lens_rel & release_kkt_l,
                fl_c.at[wd_kkt].set(True),
                jnp.where(do_lens_rel & release_gap_l, fl_c.at[wd_gap].set(True), fl_c),
            ),
        )
        fn_prop = jnp.concatenate([fs_n.astype(dtype), fl_n.astype(dtype)])
    else:
        fs_n = (fs_c & (~drop_s)) | rel_s
        if use_gap:
            src_stag_gap = jnp.all(fs_n == fs_c) & (gp_gap > gap_tol_arr)
            all_src_dviol = jnp.where((~fs_c) & (gp_s < zero), -gp_s * inv_sqrt_s, -jnp.inf)
            ws_gap = jnp.argmax(all_src_dviol)
            fs_n = jnp.where(
                src_stag_gap & (all_src_dviol[ws_gap] > zero),
                fs_n.at[ws_gap].set(True),
                fs_n,
            )
        fn_prop = fs_n.astype(dtype)

    # Anti-cycling guard: if the proposed mask repeats a mask from 1 or 2 rounds ago,
    # break the cycle with a single-worst-violator Lawson-Hanson update.
    same_as_cur = jnp.all(fn_prop == fc)
    is_cycle = (
        jnp.all(fn_prop == prev_free) | jnp.all(fn_prop == prev2_free)
    ) & (~same_as_cur)

    all_pviol = jnp.where((fc > 0.5) & (xs < zero), -xs / inv_sqrt, -jnp.inf)
    wp_all = jnp.argmax(all_pviol)
    has_pviol_all = all_pviol[wp_all] > zero
    all_scale = jnp.maximum(one, jnp.maximum(jnp.abs(Axp), jnp.abs(b)))
    all_dviol = jnp.where((fc <= 0.5) & (gp < zero), -gp / all_scale, -jnp.inf)
    wd_all = jnp.argmax(all_dviol)
    has_dviol_all = all_dviol[wd_all] > zero

    fn_single = jnp.where(
        has_pviol_all,
        fc.at[wp_all].set(zero),
        jnp.where(has_dviol_all, fc.at[wd_all].set(one), fc),
    )
    # Do not bounce a single non-primal coordinate directly back onto prev_free.
    single_repeats = (~has_pviol_all) & jnp.all(fn_single == prev_free)
    fn_broken = jnp.where(single_repeats, fc, fn_single)
    fn = jnp.where(is_cycle, fn_broken, fn_prop)
    flipped = jnp.abs(fn - fc) > 0.5
    flip_count_next = flip_count + flipped.astype(jnp.int32)
    return fn, flip_count_next, is_cycle


def _eval_zero_budget(
    operator: CurvatureOperator,
    b: Array,
    x0: Array | None,
    safe_diag: Array,
    inv_sqrt: Array,
    rtol_arr: Array,
    use_gap: bool,
    gap_tol_arr: Array,
) -> tuple[Array, SchurAPGInfo]:
    """Evaluate a projected initial iterate without running solver iterations."""
    dtype = b.dtype
    x_zero = (
        jnp.zeros_like(b)
        if x0 is None
        else jnp.maximum(jnp.asarray(x0, dtype=dtype), 0.0)
    )
    Ax_zero = operator.matvec(x_zero)
    m_zero = _kkt_comp_metric(x_zero, Ax_zero, b, safe_diag)
    g_zero = (
        _diag_energy_gap(x_zero, Ax_zero, b, inv_sqrt)
        if use_gap
        else jnp.asarray(0.0, dtype)
    )
    fin = (
        jnp.all(jnp.isfinite(x_zero))
        & jnp.all(jnp.isfinite(Ax_zero))
        & jnp.isfinite(m_zero)
        & ((not use_gap) | jnp.isfinite(g_zero))
    )
    conv0 = fin & _meets_convergence_target(m_zero, g_zero, rtol_arr, use_gap, gap_tol_arr)
    return x_zero, SchurAPGInfo(
        n_iter=jnp.asarray(0, dtype=jnp.int32),
        n_matvec=jnp.asarray(1, dtype=jnp.int32),
        n_precond=jnp.asarray(0, dtype=jnp.int32),
        convergence_metric=m_zero,
        converged=conv0,
        failed=~fin,
        kkt_violation=jnp.asarray(jnp.nan, dtype),
        min_active_residual=jnp.asarray(jnp.nan, dtype),
    )


def _run_stage1_lens_refresh(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    inv_sqrt: Array,
    x1: Array,
    free0: Array,
    ns: int,
    mv1: Array,
    pr1: Array,
    fail1: Array,
    lens_refresh_rounds: int,
    lens_entry_tol: float,
    lens_exit_tol: float,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Stage 1b: 1x-GMG hysteresis lens active-set refresh with anti-cycling guard."""
    dtype = b.dtype
    entry_t = jnp.asarray(lens_entry_tol, dtype)
    exit_t = jnp.asarray(lens_exit_tol, dtype)
    ref_l2 = jnp.asarray(1e-4, dtype)
    ref_comp = jnp.asarray(1e-2, dtype)

    def _lens_check(xc: Array, fc: Array, dual_tol: Array) -> tuple[Array, Array, Array]:
        Axc = operator.matvec(xc)
        gc = Axc - b
        fl = fc[ns:] > 0.5
        xl, gl = xc[ns:], gc[ns:]
        lsc = jnp.maximum(1.0, jnp.maximum(jnp.abs(Axc[ns:]), jnp.abs(b[ns:])))
        pviol = jnp.where(fl & (xl < 0.0), -xl / inv_sqrt[ns:], -jnp.inf)
        wn = jnp.argmax(pviol)
        dcomp = jnp.where((~fl) & (gl < 0.0), -gl / lsc, 0.0)
        dual_cand = (~fl) & (gl < 0.0) & (dcomp > dual_tol)
        dviol = jnp.where(dual_cand, -gl * inv_sqrt[ns:], -jnp.inf)
        wd = jnp.argmax(dviol)
        has_neg = pviol[wn] > 0.0
        has_dual = jnp.any(dual_cand)
        need = has_neg | has_dual
        fl_n = jnp.where(
            has_neg, fl.at[wn].set(False), fl.at[wd].set(True)
        ).astype(dtype)
        fn = jnp.concatenate([jnp.ones(ns, dtype=dtype), fl_n])
        return Axc, need, fn

    Ax1_raw, need0, fn0 = _lens_check(x1, free0, entry_t)
    mv_init = mv1 + jnp.asarray(1, dtype=jnp.int32)
    sentinel_free = -jnp.ones_like(free0)

    def lcond(st):
        _, _, _, _, _, need, r, _, _, fail = st
        return need & (~fail) & (r < lens_refresh_rounds)

    def lbody(st):
        xc, _, fc_cur, _, fn, _, r, mvc, prc, _ = st
        xn, _, _, fl_fail, mvi, pri = _masked_pcg_solve(
            operator,
            b,
            preconditioner,
            fn,
            fn * jnp.maximum(xc, 0.0),
            inv_sqrt,
            max_iter=60,
            rtol=ref_l2,
            comp_rtol=ref_comp,
            use_exact_schur=True,
            source_all_free=True,
        )
        Axn, need_raw, fn_n = _lens_check(xn, fn, exit_t)
        # Stop immediately if the refreshed lens mask repeats the prior mask.
        repeats = jnp.all(fn_n == fc_cur) | jnp.all(fn_n == fn)
        need_n = need_raw & (~repeats)
        return (
            xn,
            Axn,
            fn,
            fc_cur,
            fn_n,
            need_n,
            r + jnp.asarray(1, dtype=jnp.int32),
            mvc + mvi + jnp.asarray(1, dtype=jnp.int32),
            prc + pri,
            fl_fail,
        )

    x1_out, Ax1_fin, free1, _, _, _, _, mv_out, pr_out, fail_out = lax.while_loop(
        lcond,
        lbody,
        (
            x1,
            Ax1_raw,
            free0,
            sentinel_free,
            fn0,
            need0,
            jnp.asarray(0, dtype=jnp.int32),
            mv_init,
            pr1,
            fail1,
        ),
    )
    return x1_out, Ax1_fin, free1, mv_out, pr_out, fail_out


def _run_stage1_initial_solve(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    x0: Array | None,
    inv_sqrt: Array,
    ns: int,
    has_l: bool,
    rtol: float,
    stage1_max_iter: int,
    stage1_rtol: float,
    use_polish: bool,
    lens_refresh_rounds: int,
    lens_entry_tol: float,
    lens_exit_tol: float,
    use_gap: bool,
    gap_tol_arr: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Stage 0 + Stage 1 (+ Stage 1b): QR Schur lens init and Masked Block-Schur PCG."""
    dtype = b.dtype
    n = b.shape[0]
    n_l = n - ns
    rtol_arr = jnp.asarray(rtol, dtype)

    # --- Stage 0: 0-matvec factor-form QR Schur-LH lens active-set init ---
    if has_l:
        free0, x0_init = _schur_initial_lens_free_qr(preconditioner, b)
        if x0 is not None:
            x0_pos = jnp.maximum(jnp.asarray(x0, dtype=dtype), 0.0)
            has_src = jnp.any(x0_pos[:ns] > 0.0)
            xs_use = jnp.where(has_src, x0_pos[:ns], x0_init[:ns])
            x0_init = jnp.concatenate([xs_use, x0_init[ns:]])
    else:
        free0 = jnp.ones(n, dtype=dtype)
        x0_init = (
            None
            if x0 is None
            else jnp.maximum(jnp.asarray(x0, dtype=dtype), 0.0)
        )

    # --- Stage 1: Masked Block-Schur PCG on (all source, schur lens) ---
    s1_l2_val = stage1_rtol if use_polish else min(stage1_rtol, rtol)
    s1_comp_val = 1e-2 if use_polish else min(0.5 * rtol, 1e-2)
    s1_l2 = jnp.asarray(s1_l2_val, dtype)
    s1_comp = jnp.asarray(s1_comp_val, dtype)
    x1, k1, _, fail1, mv1, pr1 = _masked_pcg_solve(
        operator,
        b,
        preconditioner,
        free0,
        x0_init,
        inv_sqrt,
        max_iter=stage1_max_iter,
        rtol=s1_l2,
        comp_rtol=s1_comp,
        use_exact_schur=True,
        source_all_free=True,
    )

    # --- Stage 1b: 1x-GMG hysteresis lens refresh for multi-component lenses ---
    if has_l and lens_refresh_rounds > 0 and n_l > 1:
        x1, Ax1_fin, free1, mv1, pr1, fail1 = _run_stage1_lens_refresh(
            operator,
            b,
            preconditioner,
            inv_sqrt,
            x1,
            free0,
            ns,
            mv1,
            pr1,
            fail1,
            lens_refresh_rounds=lens_refresh_rounds,
            lens_entry_tol=lens_entry_tol,
            lens_exit_tol=lens_exit_tol,
        )
    else:
        Ax1_fin = None
        free1 = free0

    x1_pos = jnp.maximum(x1, 0.0)
    if Ax1_fin is not None:
        all_nn = jnp.min(x1) >= 0.0
        Ax1 = lax.cond(all_nn, lambda _: Ax1_fin, operator.matvec, x1_pos)
        mv1 = mv1 + jnp.where(
            all_nn, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
        )
    else:
        Ax1 = operator.matvec(x1_pos)
        mv1 = mv1 + jnp.asarray(1, dtype=jnp.int32)

    safe_diag = jnp.asarray(1.0, dtype) / (inv_sqrt * inv_sqrt)
    m1 = _kkt_comp_metric(x1_pos, Ax1, b, safe_diag)
    g1 = (
        _diag_energy_gap(x1_pos, Ax1, b, inv_sqrt)
        if use_gap
        else jnp.asarray(0.0, dtype)
    )
    done1 = (~fail1) & _meets_convergence_target(m1, g1, rtol_arr, use_gap, gap_tol_arr)
    return x1, x1_pos, Ax1, free1, k1, mv1, pr1, m1, g1, done1, fail1


def _run_stage2_active_set_newton(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    inv_sqrt: Array,
    x1: Array,
    x1_pos: Array,
    Ax1: Array,
    free1: Array,
    ns: int,
    has_l: bool,
    max_iter: int,
    rtol: Array,
    diag_gap_tol: float = 0.0,
    stage1_max_iter: int = 160,
    max_source_flip_frac: float = 0.15,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Stage 2: GMG / Masked-Block-Schur preconditioned active-set projected Newton.

    Alternates warm-started inexact Masked-Block-Schur PCG subspace solves
    (with Dirichlet-penalized GMG on clamped 2nd-order masks and cached
    1x-GMG masked cross solves), exact monotone quadratic line search,
    guarded deadbanded active-set updates, and an exact-line-search
    projected-gradient safeguard on stagnation/cycling. Counts total inner
    PCG/PG steps directly against ``max_iter``.
    """
    dtype = b.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    n = b.shape[0]
    n_l = n - ns
    use_gap = diag_gap_tol > 0.0
    gap_tol_arr = jnp.asarray(diag_gap_tol, dtype)
    safe_diag = one / (inv_sqrt * inv_sqrt)
    gmg_pen = 2.0 if _is_second_order_gmg(preconditioner) else 0.0
    cache_mc = has_l and ((n_l <= 4) or (gmg_pen > 0.0))

    # Feasible ray rescaling guarantees objective <= f(0) and <= f(x1_pos).
    curv = jnp.dot(x1_pos, Ax1)
    drv = jnp.dot(b, x1_pos)
    ray = jnp.clip(drv / jnp.maximum(curv, eps), zero, one)
    ray = jnp.where(jnp.isfinite(ray) & (curv > zero), ray, zero)
    x_s = ray * x1_pos
    Ax_s = ray * Ax1

    m1 = _kkt_comp_metric(x1_pos, Ax1, b, safe_diag)
    g1 = _diag_energy_gap(x1_pos, Ax1, b, inv_sqrt) if use_gap else zero
    m_s = _kkt_comp_metric(x_s, Ax_s, b, safe_diag)
    g_s = _diag_energy_gap(x_s, Ax_s, b, inv_sqrt) if use_gap else zero

    ok1 = _meets_convergence_target(m1, g1, rtol, use_gap, gap_tol_arr)
    oks = _meets_convergence_target(m_s, g_s, rtol, use_gap, gap_tol_arr)
    s1_better = (
        jnp.isfinite(m1)
        & ((not use_gap) | jnp.isfinite(g1))
        & (
            (ok1 & (~oks))
            | (
                (ok1 == oks)
                & (
                    _convergence_score(m1, g1, rtol, use_gap, gap_tol_arr, tiny)
                    < _convergence_score(m_s, g_s, rtol, use_gap, gap_tol_arr, tiny)
                )
            )
        )
    )
    best_x0 = jnp.where(s1_better, x1_pos, x_s)
    best_Ax0 = jnp.where(s1_better, Ax1, Ax_s)
    best_m0 = jnp.where(s1_better, m1, m_s)
    best_g0 = jnp.where(s1_better, g1, g_s)
    c0 = _meets_convergence_target(best_m0, best_g0, rtol, use_gap, gap_tol_arr)

    # Build initial working mask from Stage 1 signs. On 2nd-order ringing,
    # outer sidelobe pixels that were only negative due to inner sidelobes
    # already have negative feasible gradient (Ax1 - b < 0) once inner
    # sidelobes are clipped; keeping them free saves multiple peeling rounds
    # at zero extra matvecs.
    sentinel_free = -jnp.ones(n, dtype=dtype)
    zero_flips = jnp.zeros(n, dtype=jnp.int32)
    has_x1_neg = jnp.min(x1) < zero

    pos_s = x1[:ns] > zero
    g1_src = (Ax1 - b)[:ns]
    sc1_src = jnp.maximum(one, jnp.maximum(jnp.abs(Ax1[:ns]), jnp.abs(b[:ns])))
    init_rel_tol = jnp.maximum(jnp.asarray(0.25, dtype) * rtol, jnp.asarray(16.0, dtype) * eps)
    unclamped_ring = (g1_src < zero) & (-g1_src / sc1_src > init_rel_tol)
    fs_smart = pos_s | unclamped_ring
    # Always clamp at least the negative pixels when fs_smart would stay all-free.
    fs_neg_base = jnp.where(jnp.all(fs_smart) & (jnp.min(x1[:ns]) < zero), pos_s, fs_smart)
    g_s_src = (Ax_s - b)[:ns]
    neg_grad_s = g_s_src < zero
    fs_from_x1 = jnp.where(
        jnp.any(pos_s),
        fs_neg_base,
        jnp.where(jnp.any(neg_grad_s), neg_grad_s, jnp.ones(ns, dtype=bool)),
    )
    if has_l:
        fl1 = free1[ns:] > 0.5
        xl1 = x1[ns:]
        pviol_l1 = jnp.where(fl1 & (xl1 < zero), -xl1 / inv_sqrt[ns:], -jnp.inf)
        wn1 = jnp.argmax(pviol_l1)
        fl_from_x1 = jnp.where(pviol_l1[wn1] > zero, fl1.at[wn1].set(False), fl1)
        free_neg_init = jnp.concatenate(
            [fs_from_x1.astype(dtype), fl_from_x1.astype(dtype)]
        )
    else:
        free_neg_init = fs_from_x1.astype(dtype)

    free_nn_init, _, _ = _update_active_set_guarded(
        free1,
        x1,
        Ax_s,
        b,
        inv_sqrt,
        sentinel_free,
        sentinel_free,
        zero_flips,
        ns,
        has_l,
        rtol,
        use_gap,
        gap_tol_arr,
        g_s,
        damp_flips=False,
        max_source_flip_frac=max_source_flip_frac,
    )
    free_start = jnp.where(has_x1_neg, free_neg_init, free_nn_init)
    init_n_flips = jnp.sum(jnp.abs(free_start - free1) > 0.5).astype(jnp.int32)

    max_rounds = min(max_iter, 80)
    sub_pcg_cap = min(max_iter, max(stage1_max_iter, 160))
    is_second_order = gmg_pen > 0.0
    peel_cap = min(max_iter, 6 if n_l <= 4 else 10)
    settle_cap = min(max_iter, 14 if n_l <= 4 else 22)
    min_l2 = jnp.minimum(
        rtol,
        jnp.maximum(jnp.asarray(0.2, dtype) * rtol, jnp.asarray(32.0, dtype) * eps),
    )
    max_l2 = jnp.maximum(min_l2, jnp.minimum(jnp.asarray(2e-3, dtype), rtol))
    peel_l2 = jnp.maximum(min_l2, jnp.asarray(2e-2, dtype))
    min_comp = jnp.minimum(jnp.asarray(0.5, dtype) * rtol, jnp.asarray(1e-2, dtype))
    max_comp = jnp.maximum(min_comp, jnp.asarray(2e-2, dtype))
    peel_comp = jnp.asarray(1.0, dtype)

    init_st = (
        x_s,
        Ax_s,
        free_start,
        free1,
        sentinel_free,
        zero_flips,
        init_n_flips,
        best_x0,
        best_Ax0,
        free1,
        best_m0,
        best_g0,
        m_s,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        c0,
        jnp.asarray(False),
        jnp.asarray(False),
    )

    def cond(st):
        _, _, _, _, _, _, _, _, _, _, _, _, _, rnd, k_tot, _, _, _, conv, stalled, fail = st
        return (
            (~conv)
            & (~stalled)
            & (~fail)
            & (rnd < max_rounds)
            & (k_tot < max_iter)
        )

    def body(st):
        (
            xc,
            Axc,
            fc,
            prev_free,
            prev2_free,
            flip_count,
            prev_n_flips,
            best_x,
            best_Ax,
            best_free,
            best_m,
            best_g,
            m_cur,
            rnd,
            k_tot,
            mv_tot,
            pr_tot,
            consec_stag,
            _,
            _,
            _,
        ) = st

        rem = jnp.maximum(
            jnp.asarray(max_iter, dtype=jnp.int32) - k_tot,
            jnp.asarray(0, dtype=jnp.int32),
        )
        # 3-tier coarse-to-fine inexact Newton on stiff 2nd-order operators
        # (and very large 1st-order active-set waves): cheap 6-10 iter solves
        # while peeling large waves, moderate settling solves when 1..16 pixels
        # flip, and full tight PCG once the active set stabilizes.
        peel_thresh = jnp.asarray(16 if is_second_order else 64, dtype=jnp.int32)
        peel_phase = prev_n_flips > peel_thresh
        settle_phase = (
            (prev_n_flips > jnp.asarray(0, dtype=jnp.int32))
            & (~peel_phase)
            & jnp.asarray(is_second_order)
        )
        cap_this = jnp.where(
            peel_phase,
            jnp.asarray(peel_cap, dtype=jnp.int32),
            jnp.where(
                settle_phase,
                jnp.asarray(settle_cap, dtype=jnp.int32),
                jnp.asarray(sub_pcg_cap, dtype=jnp.int32),
            ),
        )
        sub_budget = jnp.minimum(cap_this, rem)
        eff_l2 = jnp.where(
            peel_phase,
            peel_l2,
            jnp.where(
                settle_phase,
                max_l2,
                jnp.clip(jnp.asarray(0.05, dtype) * m_cur, min_l2, max_l2),
            ),
        )
        eff_comp = jnp.where(
            peel_phase,
            peel_comp,
            jnp.where(
                settle_phase,
                min_comp,
                jnp.clip(jnp.asarray(0.25, dtype) * m_cur, min_comp, max_comp),
            ),
        )

        y, k_sub, _, _, mv_sub, pr_sub = _masked_pcg_solve(
            operator,
            b,
            preconditioner,
            fc,
            fc * xc,
            inv_sqrt,
            max_iter=sub_budget,
            rtol=eff_l2,
            comp_rtol=eff_comp,
            diag_gap_tol=diag_gap_tol,
            use_exact_schur=True,
            gmg_clamp_penalty=gmg_pen,
            cache_masked_cross=cache_mc,
        )

        y_fin = jnp.all(jnp.isfinite(y))
        Ay = lax.cond(y_fin, operator.matvec, lambda _: Axc, y)
        y_pos = jnp.where(y_fin, jnp.maximum(y, zero), xc)
        all_nn = y_fin & (jnp.min(y) >= zero)
        Ay_pos = lax.cond(all_nn | (~y_fin), lambda _: Ay, operator.matvec, y_pos)
        mv_eval = jnp.where(
            y_fin,
            jnp.where(
                all_nn,
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(2, dtype=jnp.int32),
            ),
            jnp.asarray(0, dtype=jnp.int32),
        )

        x_step, Ax_step, improved = _exact_monotone_step(
            xc, Axc, y, Ay, y_pos, Ay_pos, b, all_nn,
        )
        m_yp = _kkt_comp_metric(y_pos, Ay_pos, b, safe_diag)
        g_yp = _diag_energy_gap(y_pos, Ay_pos, b, inv_sqrt) if use_gap else zero
        m_st = _kkt_comp_metric(x_step, Ax_step, b, safe_diag)
        g_st = _diag_energy_gap(x_step, Ax_step, b, inv_sqrt) if use_gap else zero

        # Prefer whichever of (y_pos, x_step) achieves a better KKT/gap score for best_x.
        yp_fin = y_fin & jnp.isfinite(m_yp) & ((not use_gap) | jnp.isfinite(g_yp))
        st_fin = (
            jnp.all(jnp.isfinite(x_step))
            & jnp.isfinite(m_st)
            & ((not use_gap) | jnp.isfinite(g_st))
        )
        yp_ok = yp_fin & _meets_convergence_target(m_yp, g_yp, rtol, use_gap, gap_tol_arr)
        st_ok = st_fin & _meets_convergence_target(m_st, g_st, rtol, use_gap, gap_tol_arr)
        use_yp_cand = yp_fin & (
            (~st_fin)
            | (yp_ok & (~st_ok))
            | (
                (yp_ok == st_ok)
                & (
                    _convergence_score(m_yp, g_yp, rtol, use_gap, gap_tol_arr, tiny)
                    < _convergence_score(m_st, g_st, rtol, use_gap, gap_tol_arr, tiny)
                )
            )
        )
        cand_x = jnp.where(use_yp_cand, y_pos, x_step)
        cand_Ax = jnp.where(use_yp_cand, Ay_pos, Ax_step)
        cand_m = jnp.where(use_yp_cand, m_yp, m_st)
        cand_g = jnp.where(use_yp_cand, g_yp, g_st)
        cand_fin = jnp.where(use_yp_cand, yp_fin, st_fin)
        cand_ok = jnp.where(use_yp_cand, yp_ok, st_ok)

        fn_raw, flip_count_n, is_cycle = _update_active_set_guarded(
            fc,
            jnp.where(y_fin, y, xc),
            jnp.where(y_fin, Ay_pos, Axc),
            b,
            inv_sqrt,
            prev_free,
            prev2_free,
            flip_count,
            ns,
            has_l,
            rtol,
            use_gap,
            gap_tol_arr,
            g_yp,
            damp_flips=False,
            max_source_flip_frac=max_source_flip_frac,
        )
        cand_free = jnp.where(all_nn, fc, fn_raw)

        best_ok = _meets_convergence_target(best_m, best_g, rtol, use_gap, gap_tol_arr)
        better = cand_fin & (
            (cand_ok & (~best_ok))
            | (
                (cand_ok == best_ok)
                & (
                    _convergence_score(cand_m, cand_g, rtol, use_gap, gap_tol_arr, tiny)
                    < _convergence_score(best_m, best_g, rtol, use_gap, gap_tol_arr, tiny)
                )
            )
        )
        best_x_n = jnp.where(better, cand_x, best_x)
        best_Ax_n = jnp.where(better, cand_Ax, best_Ax)
        best_free_n = jnp.where(better, cand_free, best_free)
        best_m_n = jnp.where(better, cand_m, best_m)
        best_g_n = jnp.where(better, cand_g, best_g)
        conv_now = _meets_convergence_target(
            best_m_n, best_g_n, rtol, use_gap, gap_tol_arr
        )

        # Exact-line-search projected-gradient safeguard ONLY on stagnation or cycling.
        k_sub_used = jnp.maximum(k_sub, jnp.asarray(1, dtype=jnp.int32))
        rem_after = rem - k_sub_used
        mask_unchanged = jnp.all(fn_raw == fc)
        need_pg = (
            (~conv_now)
            & (rem_after > 0)
            & ((~y_fin) | ((~improved) & (mask_unchanged | is_cycle)))
        )

        def _do_pg(args):
            xp_in, Axp_in = args
            return _projected_gradient_safeguard_step(
                operator, b, inv_sqrt, xp_in, Axp_in,
            )

        x_next, Ax_next, mv_pg = lax.cond(
            need_pg,
            _do_pg,
            lambda args: (args[0], args[1], jnp.asarray(0, dtype=jnp.int32)),
            (x_step, Ax_step),
        )
        m_pg = _kkt_comp_metric(x_next, Ax_next, b, safe_diag)
        g_pg = _diag_energy_gap(x_next, Ax_next, b, inv_sqrt) if use_gap else zero
        pg_fin = (
            need_pg
            & jnp.all(jnp.isfinite(x_next))
            & jnp.isfinite(m_pg)
            & ((not use_gap) | jnp.isfinite(g_pg))
        )
        pg_ok = pg_fin & _meets_convergence_target(m_pg, g_pg, rtol, use_gap, gap_tol_arr)
        best_ok2 = conv_now
        pg_better = pg_fin & (
            (pg_ok & (~best_ok2))
            | (
                (pg_ok == best_ok2)
                & (
                    _convergence_score(m_pg, g_pg, rtol, use_gap, gap_tol_arr, tiny)
                    < _convergence_score(best_m_n, best_g_n, rtol, use_gap, gap_tol_arr, tiny)
                )
            )
        )
        # Refresh mask from PG iterate when PG safeguard ran.
        g_next = Ax_next - b
        scale_next = jnp.maximum(one, jnp.maximum(jnp.abs(Ax_next), jnp.abs(b)))
        pg_rel_tol = jnp.maximum(jnp.asarray(0.25, dtype) * rtol, jnp.asarray(16.0, dtype) * eps)
        fn_pg = (
            (x_next > zero)
            | ((x_next == zero) & (g_next < zero) & (-g_next / scale_next > pg_rel_tol))
        ).astype(dtype)
        fn_n = jnp.where(need_pg, fn_pg, fn_raw)
        n_flips_n = jnp.sum(jnp.abs(fn_n - fc) > 0.5).astype(jnp.int32)

        best_x_n = jnp.where(pg_better, x_next, best_x_n)
        best_Ax_n = jnp.where(pg_better, Ax_next, best_Ax_n)
        best_free_n = jnp.where(pg_better, fn_pg, best_free_n)
        best_m_n = jnp.where(pg_better, m_pg, best_m_n)
        best_g_n = jnp.where(pg_better, g_pg, best_g_n)
        conv_n = _meets_convergence_target(best_m_n, best_g_n, rtol, use_gap, gap_tol_arr)

        made_progress = improved | better | pg_better | (~jnp.all(fn_n == fc))
        consec_stag_n = jnp.where(
            made_progress,
            jnp.asarray(0, dtype=jnp.int32),
            consec_stag + jnp.asarray(1, dtype=jnp.int32),
        )
        stalled_n = consec_stag_n >= jnp.asarray(6, dtype=jnp.int32)
        fail_n = (~jnp.all(jnp.isfinite(x_next))) | (~jnp.isfinite(best_m_n))
        pg_iter = jnp.where(
            need_pg,
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

        return (
            x_next,
            Ax_next,
            fn_n,
            fc,
            prev_free,
            flip_count_n,
            n_flips_n,
            best_x_n,
            best_Ax_n,
            best_free_n,
            best_m_n,
            best_g_n,
            jnp.where(need_pg, m_pg, m_st),
            rnd + jnp.asarray(1, dtype=jnp.int32),
            k_tot + k_sub_used + pg_iter,
            mv_tot + mv_sub + mv_eval + mv_pg,
            pr_tot + pr_sub,
            consec_stag_n,
            conv_n,
            stalled_n,
            fail_n,
        )

    (
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        best_xf,
        best_Axf,
        best_free_f,
        best_mf,
        best_gf,
        _,
        _,
        k_tot_f,
        mv_tot_f,
        pr_tot_f,
        _,
        _,
        _,
        fail_f,
    ) = lax.while_loop(cond, body, init_st)

    fin = (
        jnp.all(jnp.isfinite(best_xf))
        & jnp.all(jnp.isfinite(best_Axf))
        & jnp.isfinite(best_mf)
        & ((not use_gap) | jnp.isfinite(best_gf))
    )
    failed_out = (~fin) | fail_f
    conv_out = (~failed_out) & _meets_convergence_target(
        best_mf, best_gf, rtol, use_gap, gap_tol_arr
    )
    return (
        best_xf,
        best_Axf,
        best_free_f,
        k_tot_f,
        mv_tot_f,
        pr_tot_f,
        best_mf,
        best_gf,
        conv_out,
        failed_out,
    )


def _run_stage3_polish(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    inv_sqrt: Array,
    x2: Array,
    Ax2: Array,
    free2: Array,
    m2: Array,
    g2: Array,
    ns: int,
    has_l: bool,
    rtol: float,
    diag_gap_tol: float,
    polish_max_rounds: int,
    polish_pcg_max_iter: int,
    polish_rtol: float,
    polish_max_flip_frac: float = 0.25,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Stage 3: Guarded active-set Masked-Block-Schur PCG polish for tight KKT."""
    dtype = b.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    n = b.shape[0]
    n_l = n - ns
    rtol_arr = jnp.asarray(rtol, dtype)
    use_gap = diag_gap_tol > 0.0
    gap_tol_arr = jnp.asarray(diag_gap_tol, dtype)
    safe_diag = one / (inv_sqrt * inv_sqrt)
    gmg_pen = 2.0 if _is_second_order_gmg(preconditioner) else 0.0
    cache_mc = has_l and ((n_l <= 4) or (gmg_pen > 0.0))

    # Preserve Stage 2's working active set cleanly so source-all-free masks keep
    # the 1x-GMG branch until/unless a polish step actually clamps a source pixel.
    if has_l:
        fl0 = free2[ns:]
        fl0 = jnp.where(
            jnp.any(fl0 > 0.5),
            fl0,
            (x2[ns:] > zero).astype(dtype),
        )
        f0 = jnp.concatenate([free2[:ns], fl0])
    else:
        f0 = free2

    # Float32-safe L2 tolerance floor prevents PCG from chasing unreachable 1e-12
    # preconditioned norms into roundoff breakdown while preserving tight Float64
    # and explicit rtol < 64*eps requests.
    pol_l2 = jnp.minimum(
        rtol_arr,
        jnp.maximum(
            jnp.asarray(polish_rtol, dtype),
            jnp.asarray(64.0, dtype) * eps,
        ),
    )
    pol_comp = jnp.minimum(jnp.asarray(0.5, dtype) * rtol_arr, jnp.asarray(1e-2, dtype))
    sentinel_free = -jnp.ones(n, dtype=dtype)
    zero_flips = jnp.zeros(n, dtype=jnp.int32)

    def pcond(pst):
        _, _, _, _, _, _, _, _, _, pk, _, _, consec_same, pconv, pfail = pst
        return (
            (~pconv)
            & (~pfail)
            & (pk < polish_max_rounds)
            & (consec_same < jnp.asarray(2, dtype=jnp.int32))
        )

    def pbody(pst):
        (
            xc,
            Axc,
            fc,
            prev_free,
            prev2_free,
            flip_count,
            best_x,
            best_m,
            best_g,
            pk,
            pmv,
            ppr,
            consec_same,
            _,
            _,
        ) = pst
        xs, _, _, _, mvi, pri = _masked_pcg_solve(
            operator,
            b,
            preconditioner,
            fc,
            fc * xc,
            inv_sqrt,
            max_iter=polish_pcg_max_iter,
            rtol=pol_l2,
            comp_rtol=pol_comp,
            diag_gap_tol=diag_gap_tol,
            use_exact_schur=True,
            gmg_clamp_penalty=gmg_pen,
            cache_masked_cross=cache_mc,
        )
        xs_fin = jnp.all(jnp.isfinite(xs))
        Axs = lax.cond(xs_fin, operator.matvec, lambda _: Axc, xs)
        xp = jnp.where(xs_fin, jnp.maximum(xs, zero), xc)
        ann = xs_fin & (jnp.min(xs) >= zero)
        Axp = lax.cond(ann | (~xs_fin), lambda _: Axs, operator.matvec, xp)
        mve = jnp.where(
            xs_fin,
            jnp.where(
                ann,
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(2, dtype=jnp.int32),
            ),
            jnp.asarray(0, dtype=jnp.int32),
        )
        mp = _kkt_comp_metric(xp, Axp, b, safe_diag)
        gp = _diag_energy_gap(xp, Axp, b, inv_sqrt) if use_gap else zero

        # Evaluate candidate finiteness directly on (xp, Axp) rather than aborting
        # on benign Float32 PCG pAp<=0 roundoff when xp itself satisfies KKT.
        x_fin = xs_fin & jnp.all(jnp.isfinite(xp)) & jnp.all(jnp.isfinite(Axp))
        cand_fin = x_fin & jnp.isfinite(mp) & ((not use_gap) | jnp.isfinite(gp))
        cand_ok = cand_fin & _meets_convergence_target(
            mp, gp, rtol_arr, use_gap, gap_tol_arr
        )
        best_ok = _meets_convergence_target(
            best_m, best_g, rtol_arr, use_gap, gap_tol_arr
        )
        better = cand_fin & (
            (cand_ok & (~best_ok))
            | (
                (cand_ok == best_ok)
                & (
                    _convergence_score(mp, gp, rtol_arr, use_gap, gap_tol_arr, tiny)
                    < _convergence_score(best_m, best_g, rtol_arr, use_gap, gap_tol_arr, tiny)
                )
            )
        )
        best_x_n = jnp.where(better, xp, best_x)
        best_m_n = jnp.where(better, mp, best_m)
        best_g_n = jnp.where(better, gp, best_g)

        fn_raw, flip_count_n, is_cycle = _update_active_set_guarded(
            fc,
            jnp.where(xs_fin, xs, xc),
            Axp,
            b,
            inv_sqrt,
            prev_free,
            prev2_free,
            flip_count,
            ns,
            has_l,
            rtol_arr,
            use_gap,
            gap_tol_arr,
            gp,
            damp_flips=True,
            max_source_flip_frac=polish_max_flip_frac,
        )

        # Safeguard against stagnation or active-set cycling in polish.
        mask_unchanged = jnp.all(fn_raw == fc)
        need_pg = (~cand_ok) & x_fin & (mask_unchanged | is_cycle)

        def _do_pg(args):
            return _projected_gradient_safeguard_step(
                operator, b, inv_sqrt, args[0], args[1],
            )

        x_next, Ax_next, mv_pg = lax.cond(
            need_pg,
            _do_pg,
            lambda args: (args[0], args[1], jnp.asarray(0, dtype=jnp.int32)),
            (xp, Axp),
        )
        m_pg = _kkt_comp_metric(x_next, Ax_next, b, safe_diag)
        g_pg = _diag_energy_gap(x_next, Ax_next, b, inv_sqrt) if use_gap else zero
        pg_fin = (
            need_pg
            & jnp.all(jnp.isfinite(x_next))
            & jnp.isfinite(m_pg)
            & ((not use_gap) | jnp.isfinite(g_pg))
        )
        pg_ok = pg_fin & _meets_convergence_target(
            m_pg, g_pg, rtol_arr, use_gap, gap_tol_arr
        )
        best_ok2 = _meets_convergence_target(
            best_m_n, best_g_n, rtol_arr, use_gap, gap_tol_arr
        )
        pg_better = pg_fin & (
            (pg_ok & (~best_ok2))
            | (
                (pg_ok == best_ok2)
                & (
                    _convergence_score(m_pg, g_pg, rtol_arr, use_gap, gap_tol_arr, tiny)
                    < _convergence_score(best_m_n, best_g_n, rtol_arr, use_gap, gap_tol_arr, tiny)
                )
            )
        )
        best_x_n = jnp.where(pg_better, x_next, best_x_n)
        best_m_n = jnp.where(pg_better, m_pg, best_m_n)
        best_g_n = jnp.where(pg_better, g_pg, best_g_n)
        pconv = cand_ok | pg_ok

        # On unchanged-mask PG nudge, refresh source mask gently if PG freed/clamped.
        g_next = Ax_next - b
        scale_next = jnp.maximum(one, jnp.maximum(jnp.abs(Ax_next), jnp.abs(b)))
        pg_rel_tol = jnp.maximum(
            jnp.asarray(0.25, dtype) * rtol_arr, jnp.asarray(16.0, dtype) * eps
        )
        fs_pg = (
            (x_next[:ns] > zero)
            | (
                (x_next[:ns] == zero)
                & (g_next[:ns] < zero)
                & (-g_next[:ns] / scale_next[:ns] > pg_rel_tol)
            )
        ).astype(dtype)
        fn_pg = (
            jnp.concatenate([fs_pg, fn_raw[ns:]])
            if has_l
            else fs_pg
        )
        fn_n = jnp.where(need_pg & mask_unchanged, fn_pg, fn_raw)

        same_and_stuck = jnp.all(fn_n == fc) & (~better) & (~pg_better)
        consec_same_n = jnp.where(
            same_and_stuck,
            consec_same + jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

        return (
            x_next,
            Ax_next,
            fn_n,
            fc,
            prev_free,
            flip_count_n,
            best_x_n,
            best_m_n,
            best_g_n,
            pk + jnp.asarray(1, dtype=jnp.int32),
            pmv + mvi + mve + mv_pg,
            ppr + pri,
            consec_same_n,
            pconv,
            ~x_fin,
        )

    _, _, _, _, _, _, bx, bm, bg, pkf, mvp, prp, _, _, _ = lax.while_loop(
        pcond,
        pbody,
        (
            x2,
            Ax2,
            f0,
            sentinel_free,
            sentinel_free,
            zero_flips,
            x2,
            m2,
            g2,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(False),
            jnp.asarray(False),
        ),
    )
    return bx, bm, bg, pkf, mvp, prp


@partial(
    jax.jit,
    static_argnames=(
        "rtol",
        "stage1_max_iter",
        "stage1_rtol",
        "max_iter",
        "lens_refresh_rounds",
        "lens_entry_tol",
        "lens_exit_tol",
        "diag_gap_tol",
        "polish",
        "polish_trigger",
        "polish_max_rounds",
        "polish_pcg_max_iter",
        "polish_rtol",
        "grow_factor",
        "grow_every",
        "check_every",
    ),
)
def schur_apg_nnls_solve(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    x0: Array | None = None,
    max_iter: int = 600,
    rtol: float = 5e-3,
    stage1_max_iter: int = 160,
    stage1_rtol: float = 1e-4,
    lens_refresh_rounds: int = 8,
    lens_entry_tol: float = 5e-3,
    lens_exit_tol: float = 2e-4,
    diag_gap_tol: float = 0.0,
    polish: bool | None = None,
    polish_trigger: float = 2e-3,
    polish_max_rounds: int = 10,
    polish_pcg_max_iter: int = 200,
    polish_rtol: float = 1e-6,
    grow_factor: float = 1.12,
    grow_every: int = 3,
    check_every: int = 5,
) -> tuple[Array, SchurAPGInfo]:
    """Solve ``min_{x >= 0} 0.5 x^T A x - b^T x`` using Schur-APG.

    When ``polish`` is ``None`` (default), Stage-3 active-set polishing is
    enabled automatically whenever ``rtol <= 1e-4`` (tight KKT / ``jax.grad``
    regimes) and disabled for coarser sampling tolerances.
    """
    del grow_factor, grow_every, check_every
    b = jnp.asarray(b)
    dtype = b.dtype
    n = b.shape[0]
    safe_diag, inv_sqrt = _safe_diag_scale(preconditioner, n, dtype)
    rtol_arr = jnp.asarray(rtol, dtype)
    use_polish = (rtol <= 1e-4) if polish is None else bool(polish)
    use_gap = diag_gap_tol > 0.0
    gap_tol_arr = jnp.asarray(diag_gap_tol, dtype)

    if max_iter <= 0:
        return _eval_zero_budget(
            operator, b, x0, safe_diag, inv_sqrt, rtol_arr, use_gap, gap_tol_arr,
        )

    has_l = isinstance(preconditioner, BlockSchurPreconditioner)
    ns = preconditioner.cross.shape[0] if has_l else n

    x1, x1_pos, Ax1, free1, k1, mv1, pr1, m1, g1, done1, fail1 = _run_stage1_initial_solve(
        operator,
        b,
        preconditioner,
        x0,
        inv_sqrt,
        ns=ns,
        has_l=has_l,
        rtol=rtol,
        stage1_max_iter=stage1_max_iter,
        stage1_rtol=stage1_rtol,
        use_polish=use_polish,
        lens_refresh_rounds=lens_refresh_rounds,
        lens_entry_tol=lens_entry_tol,
        lens_exit_tol=lens_exit_tol,
        use_gap=use_gap,
        gap_tol_arr=gap_tol_arr,
    )

    def fast_return(_):
        return x1_pos, SchurAPGInfo(
            n_iter=k1,
            n_matvec=mv1,
            n_precond=pr1,
            convergence_metric=m1,
            converged=done1,
            failed=fail1 | (~jnp.isfinite(m1)),
            kkt_violation=jnp.asarray(jnp.nan, dtype),
            min_active_residual=jnp.asarray(jnp.nan, dtype),
        )

    def run_stage2_and_3(_):
        s2_target = jnp.asarray(
            max(rtol, polish_trigger) if use_polish else rtol, dtype
        )
        s2_gap = 0.0 if use_polish else diag_gap_tol
        x2, Ax2, free2, k2, mv2, pr2, m2, g2_s2, conv2, fail2 = (
            _run_stage2_active_set_newton(
                operator,
                b,
                preconditioner,
                inv_sqrt,
                x1,
                x1_pos,
                Ax1,
                free1,
                ns=ns,
                has_l=has_l,
                max_iter=max_iter,
                rtol=s2_target,
                diag_gap_tol=s2_gap,
                stage1_max_iter=stage1_max_iter,
            )
        )
        mv_tot = mv1 + mv2
        pr_tot = pr1 + pr2

        if not use_polish:
            fin = (
                jnp.all(jnp.isfinite(x2))
                & jnp.isfinite(m2)
                & ((not use_gap) | jnp.isfinite(g2_s2))
            )
            failed = (~fin) | fail2
            conv = (~failed) & conv2
            return x2, SchurAPGInfo(
                n_iter=k2,
                n_matvec=mv_tot,
                n_precond=pr_tot,
                convergence_metric=m2,
                converged=conv,
                failed=failed,
                kkt_violation=jnp.asarray(jnp.nan, dtype),
                min_active_residual=jnp.asarray(jnp.nan, dtype),
            )

        g2 = (
            _diag_energy_gap(x2, Ax2, b, inv_sqrt)
            if use_gap
            else jnp.asarray(0.0, dtype)
        )
        need_p = (~fail2) & (~_meets_convergence_target(m2, g2, rtol_arr, use_gap, gap_tol_arr))

        sol_f, met_f, gap_f, pk_f, mv_p, pr_p = lax.cond(
            need_p,
            lambda _: _run_stage3_polish(
                operator,
                b,
                preconditioner,
                inv_sqrt,
                x2,
                Ax2,
                free2,
                m2,
                g2,
                ns=ns,
                has_l=has_l,
                rtol=rtol,
                diag_gap_tol=diag_gap_tol,
                polish_max_rounds=polish_max_rounds,
                polish_pcg_max_iter=polish_pcg_max_iter,
                polish_rtol=polish_rtol,
            ),
            lambda _: (
                x2,
                m2,
                g2,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            ),
            operand=None,
        )
        fin = (
            jnp.all(jnp.isfinite(sol_f))
            & jnp.isfinite(met_f)
            & ((not use_gap) | jnp.isfinite(gap_f))
        )
        failed = (~fin) | fail2
        conv = (~failed) & _meets_convergence_target(
            met_f, gap_f, rtol_arr, use_gap, gap_tol_arr
        )
        return sol_f, SchurAPGInfo(
            n_iter=k2 + pk_f,
            n_matvec=mv_tot + mv_p,
            n_precond=pr_tot + pr_p,
            convergence_metric=met_f,
            converged=conv,
            failed=failed,
            kkt_violation=jnp.asarray(jnp.nan, dtype),
            min_active_residual=jnp.asarray(jnp.nan, dtype),
        )

    return lax.cond(done1, fast_return, run_stage2_and_3, operand=None)


def _checked_cotangent(leaf, valid):
    if leaf.dtype == jax.dtypes.float0:
        return leaf
    return jnp.where(valid, leaf, jnp.full_like(leaf, jnp.nan))


def schur_apg_nnls_solve_with_implicit_grad(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    x0: Array | None = None,
    *,
    active_tol: float = 1e-8,
    kkt_rel_tol: float = 1e-4,
    kkt_abs_tol: float = 1e-8,
    comp_rel_tol: float = 1e-4,
    comp_abs_tol: float = 1e-8,
    backward_pcg_max_iter: int = 800,
    backward_pcg_rtol: float = 1e-6,
    backward_pcg_atol: float = 1e-12,
    use_exact_schur_adjoint: bool = True,
    **kwargs,
) -> tuple[Array, SchurAPGInfo]:
    """Schur-APG with a first-order, fixed-active-set implicit reverse derivative.

    Preserves the exact KKT, strict-complementarity, and NaN-on-invalid-gradient
    contract of :func:`pnpg_nnls_solve_with_implicit_grad`, while solving the
    backward masked adjoint system with :class:`MaskedBlockSchurPreconditioner`.
    """
    if x0 is not None:
        x0 = lax.stop_gradient(x0)

    def forward(op, rhs, initial, precond):
        x, info = schur_apg_nnls_solve(op, rhs, precond, x0=initial, **kwargs)
        Ax = op.matvec(x)
        residual = Ax - rhs
        free = x > active_tol
        safe_diag, _ = _safe_diag_scale(precond, x.shape[0], x.dtype)
        eps_f = jnp.asarray(jnp.finfo(x.dtype).eps, x.dtype)
        cancel_floor = (
            jnp.asarray(_CANCEL_ULP_FACTOR, x.dtype)
            * eps_f
            * safe_diag
            * jnp.abs(x)
        )
        stationarity_error = jnp.max(
            jnp.where(
                free,
                jnp.maximum(jnp.abs(residual) - cancel_floor, jnp.asarray(0.0, x.dtype)),
                jnp.asarray(0.0, x.dtype),
            )
        )
        kkt_error = jnp.where(free, jnp.abs(residual), jnp.maximum(-residual, 0.0))
        eff_kkt_error = jnp.maximum(kkt_error - cancel_floor, jnp.asarray(0.0, x.dtype))
        scale = 1.0 + jnp.abs(rhs) + jnp.abs(Ax)
        violation = jnp.max(eff_kkt_error / scale)
        min_active = jnp.min(jnp.where(free, jnp.inf, residual))
        margin = (
            comp_abs_tol
            + comp_rel_tol * jnp.maximum(jnp.abs(rhs), jnp.abs(Ax))
            + stationarity_error
        )
        strict_ok = jnp.all(free | (residual > margin))
        kkt_ok = jnp.all(eff_kkt_error <= kkt_abs_tol + kkt_rel_tol * scale)
        valid = (
            info.converged
            & (~info.failed)
            & kkt_ok
            & strict_ok
            & jnp.all(jnp.isfinite(x))
        )
        info = info._replace(kkt_violation=violation, min_active_residual=min_active)
        return (x, info), (op, x, precond, free.astype(x.dtype), valid)

    @jax.custom_vjp
    def solve(op, rhs, initial, precond):
        return forward(op, rhs, initial, precond)[0]

    def backward(saved, cotangents):
        op, x, precond, free, forward_valid = saved
        g_x, _ = cotangents
        _, inv_sqrt = _safe_diag_scale(precond, x.shape[0], x.dtype)
        gmg_pen = 2.0 if _is_second_order_gmg(precond) else 0.0
        has_l = isinstance(precond, BlockSchurPreconditioner)
        n_l = (x.shape[0] - precond.cross.shape[0]) if has_l else 0
        cache_mc = has_l and ((n_l <= 4) or (gmg_pen > 0.0))
        adjoint, _, adj_conv, adj_fail, _, _ = _masked_pcg_solve(
            op,
            free * g_x,
            precond,
            free,
            None,
            inv_sqrt,
            max_iter=backward_pcg_max_iter,
            rtol=jnp.asarray(backward_pcg_rtol, x.dtype),
            comp_rtol=None,
            atol=backward_pcg_atol,
            use_exact_schur=use_exact_schur_adjoint,
            gmg_clamp_penalty=gmg_pen,
            cache_masked_cross=cache_mc,
        )
        valid = (
            forward_valid
            & adj_conv
            & (~adj_fail)
            & jnp.all(jnp.isfinite(adjoint))
        )
        adjoint = free * adjoint
        _, pullback = jax.vjp(lambda operator: operator.matvec(x), op)
        g_op = pullback(-adjoint)[0]
        g_op = jax.tree_util.tree_map(lambda v: _checked_cotangent(v, valid), g_op)
        g_b = _checked_cotangent(adjoint, valid)
        return g_op, g_b, None, None

    solve.defvjp(forward, backward)
    return solve(operator, b, x0, preconditioner)


__all__ = [
    "SchurAPGInfo",
    "schur_apg_nnls_solve",
    "schur_apg_nnls_solve_with_implicit_grad",
]
