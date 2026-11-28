"""Schur-APG matrix-free NNLS solver with fixed-active-set implicit differentiation.

Combines four complementary stages using only the existing ``CurvatureOperator``
and preconditioner interfaces (including ``BlockSchurPreconditioner``):

- **Stage 0 (0 matvecs)**: Factor-form column-equilibrated QR Lawson-Hanson NNLS
  on the small lens-light Schur complement ``schur_chol`` to eliminate collinear
  multi-component (e.g., MGE) lens-light sign oscillations before the first PCG call.
- **Stage 1 (Masked Block-Schur PCG)**: Solves global 2D source regularization and
  source/lens cross-coupling with ``MaskedBlockSchurPreconditioner`` (exact masked
  Schur complement via QR). Short-circuits immediately when the solution is already
  non-negative within tolerance. For multi-component lens light in non-polish mode,
  a hysteresis lens active-set refresh repairs spectrally damped Stage-0 masks
  under weak regularization without adding overhead to well-conditioned regimes.
- **Stage 2 (Flat Adaptive Projected Nesterov with Gradient Restart)**: Zero power
  iterations (1-matvec local Rayleigh step estimate) and flattened backtracking
  inside a single ``lax.while_loop`` to avoid ``jax.vmap`` chunk stalls.
- **Stage 3 (Optional Active-Set Polish)**: Warm-started masked Block-Schur PCG
  refinement (source PDAS + anti-cycling Lawson-Hanson lens updates) for tight KKT
  and first-order implicit differentiation.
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
    apply_preconditioner,
    apply_source_preconditioner,
    build_masked_preconditioner,
    preconditioner_diagonal,
)
from TinyLensGpu.utils.curvature_operator import CurvatureOperator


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


def _kkt_comp_metric(x: Array, Ax: Array, b: Array) -> Array:
    """Componentwise normalized KKT metric for non-negative ``x >= 0``.

    Checks ``x > 0`` per component rather than against a global ``max(|x|)``
    threshold so a bright basis cannot mask positive-gradient violations on
    smaller coordinates.
    """
    g = Ax - b
    pg = jnp.where(x > 0.0, g, jnp.minimum(g, 0.0))
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(Ax), jnp.abs(b)))
    return jnp.max(jnp.abs(pg) / scale)


def _diag_energy_gap(x: Array, Ax: Array, b: Array, inv_sqrt: Array) -> Array:
    """Equilibrated projected-gradient quadratic energy estimate ``0.5 ||D^{-1/2} pg||_2^2``."""
    g = Ax - b
    pg = jnp.where(x > 0.0, g, jnp.minimum(g, 0.0))
    spg = inv_sqrt * pg
    return jnp.asarray(0.5, b.dtype) * jnp.dot(spg, spg)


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
    max_iter: int,
    rtol: Array,
    comp_rtol: Array | None = None,
    diag_gap_tol: float = 0.0,
    atol: float = 1e-12,
    use_exact_schur: bool = True,
    source_all_free: bool = False,
):
    """Masked PCG on ``A_FF x_F = b_F, x_A = 0`` with exact masked Schur preconditioning."""
    dtype = b.dtype
    masked_precond = build_masked_preconditioner(
        preconditioner,
        free,
        use_exact_schur=use_exact_schur,
        source_all_free=source_all_free,
    )
    b_f = free * b
    b_scaled = inv_sqrt_diag * b_f

    def _comp_viol_mask(r_vec: Array) -> Array:
        comp_scale = jnp.maximum(
            1.0, jnp.maximum(jnp.abs(b_f), jnp.abs(b_f - r_vec))
        )
        return (~(jnp.abs(r_vec) / comp_scale <= comp_rtol)).astype(dtype)

    if x0 is None:
        x_init = jnp.zeros_like(b)
        r0 = b_f
        z0 = free * apply_preconditioner(masked_precond, r0)
        init_rows = [b_f * b_f, b_scaled * b_scaled, r0 * z0]
        if comp_rtol is not None:
            init_rows.append(_comp_viol_mask(r0))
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
            init_rows.append(_comp_viol_mask(r0))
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
            rows.append(_comp_viol_mask(r_new))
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


def _flat_adaptive_pnpg_stage2(
    operator: CurvatureOperator,
    b: Array,
    inv_sqrt: Array,
    x_init: Array,
    Ax_init: Array,
    max_iter: int,
    rtol: Array,
    diag_gap_tol: float = 0.0,
    grow_factor: float = 1.12,
    grow_every: int = 3,
    check_every: int = 5,
    refresh_every: int = 50,
    max_consecutive_rejects: int = 20,
):
    """Flat (zero nested ``while_loop``s) adaptive projected Nesterov with restart."""
    dtype = b.dtype
    eps = jnp.finfo(dtype).eps
    scaled_b = inv_sqrt * b
    use_gap = diag_gap_tol > 0.0
    gap_tol_arr = jnp.asarray(diag_gap_tol, dtype)

    def scaled_A(v: Array) -> Array:
        return inv_sqrt * operator.matvec(inv_sqrt * v)

    def check_metrics(sol: Array, Asol: Array) -> tuple[Array, Array]:
        metric = _kkt_comp_metric(sol, Asol, b)
        if not use_gap:
            return metric, jnp.isfinite(metric) & (metric <= rtol)
        dgap = _diag_energy_gap(sol, Asol, b, inv_sqrt)
        ok = (
            jnp.isfinite(metric)
            & jnp.isfinite(dgap)
            & (metric <= rtol)
            & (dgap <= gap_tol_arr)
        )
        return metric, ok

    x0 = jnp.maximum(x_init, 0.0)
    sx0 = x0 / inv_sqrt
    sAx0 = inv_sqrt * Ax_init
    _, c0 = check_metrics(x0, Ax_init)

    g0 = sAx0 - scaled_b
    d0 = jnp.where(sx0 > 0.0, -g0, jnp.maximum(-g0, 0.0))
    Ad0 = scaled_A(d0)
    dAd0 = jnp.dot(d0, Ad0)
    dd0 = jnp.dot(d0, d0)
    step0 = jnp.where(dAd0 > 0.0, dd0 / dAd0, 1.0)
    step0 = jnp.clip(step0, jnp.asarray(1e-6, dtype), jnp.asarray(1e6, dtype))

    init_st = (
        sx0,
        sx0,
        sAx0,
        sAx0,
        jnp.asarray(1.0, dtype),
        step0,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
        c0,
        jnp.asarray(False),
    )
    max_total_steps = max_iter + max_iter // 2 + 40

    def cond(st):
        _, _, _, _, _, _, k_acc, k_tot, _, _, conv, fail = st
        return (~conv) & (~fail) & (k_acc < max_iter) & (k_tot < max_total_steps)

    def body(st):
        x, y, Ax, Ay, mom, step, k_acc, k_tot, consec_rej, n_mv, _, _ = st
        grad = Ay - scaled_b

        try_grow = (consec_rej == 0) & (k_acc > 0) & ((k_acc % grow_every) == 0)
        step_try = jnp.where(
            try_grow,
            jnp.minimum(step * jnp.asarray(grow_factor, dtype), jnp.asarray(1e6, dtype)),
            step,
        )

        tx = jnp.maximum(y - step_try * grad, 0.0)
        tAx = scaled_A(tx)
        disp = tx - y
        dcurv = jnp.dot(disp, tAx - Ay)
        mcurv = jnp.dot(disp, disp) / step_try
        rtol_r = jnp.asarray(100.0 * eps, dtype) * jnp.maximum(jnp.abs(mcurv), 1.0)
        fin = (
            jnp.all(jnp.isfinite(tx))
            & jnp.all(jnp.isfinite(tAx))
            & jnp.isfinite(dcurv)
        )
        acc = fin & (dcurv <= mcurv + rtol_r)

        mom_cand = 0.5 * (1.0 + jnp.sqrt(1.0 + 4.0 * mom * mom))
        beta = (mom - 1.0) / mom_cand
        ay = tx + beta * (tx - x)
        aAy = tAx + beta * (tAx - Ax)
        restart = jnp.dot(y - tx, tx - x) > 0.0
        y_acc = jnp.where(restart, tx, ay)
        Ay_acc = jnp.where(restart, tAx, aAy)
        mom_acc = jnp.where(restart, jnp.asarray(1.0, dtype), mom_cand)

        x_n = jnp.where(acc, tx, x)
        Ax_n = jnp.where(acc, tAx, Ax)
        y_n = jnp.where(acc, y_acc, y)
        Ay_n = jnp.where(acc, Ay_acc, Ay)
        mom_n = jnp.where(acc, mom_acc, mom)
        step_n = jnp.where(acc, step_try, 0.5 * step_try)
        k_acc_n = k_acc + jnp.where(
            acc, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        )
        consec_n = jnp.where(
            acc, jnp.asarray(0, dtype=jnp.int32), consec_rej + 1
        )

        do_ref = acc & (~restart) & ((k_acc_n % refresh_every) == 0)
        Ay_n = lax.cond(do_ref, scaled_A, lambda _: Ay_n, y_n)
        mv_add = jnp.where(
            do_ref, jnp.asarray(2, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
        )

        do_chk = acc & ((k_acc_n % check_every) == 0)
        sol = jnp.maximum(inv_sqrt * x_n, 0.0)
        Asol = Ax_n / inv_sqrt
        metric, ok = check_metrics(sol, Asol)
        fail = (
            (consec_n >= max_consecutive_rejects)
            | (~jnp.all(jnp.isfinite(x_n)))
            | (~jnp.isfinite(metric))
        )
        conv = do_chk & (~fail) & ok
        return (
            x_n,
            y_n,
            Ax_n,
            Ay_n,
            mom_n,
            step_n,
            k_acc_n,
            k_tot + 1,
            consec_n,
            n_mv + mv_add,
            conv,
            fail,
        )

    xf, _, _, _, _, _, k_acc_f, _, _, mvf, _, failf = lax.while_loop(
        cond, body, init_st
    )
    sol = jnp.maximum(inv_sqrt * xf, 0.0)
    Asol = operator.matvec(sol)
    mf, ok_ex = check_metrics(sol, Asol)
    conv_ex = (~failf) & ok_ex
    return sol, Asol, k_acc_f, mvf + 1, mf, conv_ex, failf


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
    b = jnp.asarray(b)
    dtype = b.dtype
    eps = jnp.finfo(dtype).eps
    n = b.shape[0]
    safe_diag, inv_sqrt = _safe_diag_scale(preconditioner, n, dtype)
    rtol_arr = jnp.asarray(rtol, dtype)
    use_polish = (rtol <= 1e-4) if polish is None else bool(polish)
    use_gap = diag_gap_tol > 0.0
    gap_tol_arr = jnp.asarray(diag_gap_tol, dtype)

    def meets_target(m_val: Array, g_val: Array) -> Array:
        ok = jnp.isfinite(m_val) & (m_val <= rtol_arr)
        if use_gap:
            ok = ok & jnp.isfinite(g_val) & (g_val <= gap_tol_arr)
        return ok

    # Zero iteration budget: evaluate the projected initial vector without iterating.
    if max_iter <= 0:
        x_zero = (
            jnp.zeros_like(b)
            if x0 is None
            else jnp.maximum(jnp.asarray(x0, dtype=dtype), 0.0)
        )
        Ax_zero = operator.matvec(x_zero)
        m_zero = _kkt_comp_metric(x_zero, Ax_zero, b)
        g_zero = _diag_energy_gap(x_zero, Ax_zero, b, inv_sqrt) if use_gap else jnp.asarray(0.0, dtype)
        fin = (
            jnp.all(jnp.isfinite(x_zero))
            & jnp.all(jnp.isfinite(Ax_zero))
            & jnp.isfinite(m_zero)
            & ((not use_gap) | jnp.isfinite(g_zero))
        )
        conv0 = fin & meets_target(m_zero, g_zero)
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

    has_l = isinstance(preconditioner, BlockSchurPreconditioner)
    ns = preconditioner.cross.shape[0] if has_l else n
    n_l = n - ns

    # --- Stage 0: 0-matvec factor-form QR Schur-LH lens active-set init ---
    if has_l:
        free0, x0_init = _schur_initial_lens_free_qr(preconditioner, b)
        if x0 is not None:
            x0_pos = jnp.maximum(jnp.asarray(x0, dtype=dtype), 0.0)
            # Keep user-supplied source initial guess while preserving QR-Schur lens init.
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

    # --- Stage 1b: Hysteresis lens refresh (multi-component lens, non-polish mode) ---
    if has_l and (not use_polish) and lens_refresh_rounds > 0 and n_l > 1:
        entry_t = jnp.asarray(lens_entry_tol, dtype)
        exit_t = jnp.asarray(lens_exit_tol, dtype)
        ref_l2 = jnp.asarray(1e-4, dtype)
        ref_comp = jnp.asarray(1e-2, dtype)

        def _lens_check(xc, fc, dual_tol):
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
        mv1 = mv1 + 1

        def lcond(st):
            _, _, _, _, need, r, _, _, fail = st
            return need & (~fail) & (r < lens_refresh_rounds)

        def lbody(st):
            xc, _, _, fn, _, r, mvc, prc, _ = st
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
            Axn, need_n, fn_n = _lens_check(xn, fn, exit_t)
            return (xn, Axn, fn, fn_n, need_n, r + 1, mvc + mvi + 1, prc + pri, fl_fail)

        x1, Ax1_fin, free1, _, _, _, mv1, pr1, fail1 = lax.while_loop(
            lcond,
            lbody,
            (
                x1,
                Ax1_raw,
                free0,
                fn0,
                need0,
                jnp.asarray(0, dtype=jnp.int32),
                mv1,
                pr1,
                fail1,
            ),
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
        mv1 = mv1 + 1

    m1 = _kkt_comp_metric(x1_pos, Ax1, b)
    g1 = _diag_energy_gap(x1_pos, Ax1, b, inv_sqrt) if use_gap else jnp.asarray(0.0, dtype)
    done1 = (~fail1) & meets_target(m1, g1)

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
        curv = jnp.dot(x1_pos, Ax1)
        drv = jnp.dot(b, x1_pos)
        ray = jnp.clip(drv / jnp.maximum(curv, eps), 0.0, 1.0)
        ray = jnp.where(jnp.isfinite(ray) & (curv > 0.0), ray, 0.0)
        x_s = ray * x1_pos
        Ax_s = ray * Ax1

        s2_target = jnp.asarray(
            max(rtol, polish_trigger) if use_polish else rtol, dtype
        )
        s2_gap = 0.0 if use_polish else diag_gap_tol
        x2, Ax2, k2, mv2, m2, conv2, fail2 = _flat_adaptive_pnpg_stage2(
            operator,
            b,
            inv_sqrt,
            x_s,
            Ax_s,
            max_iter=max_iter,
            rtol=s2_target,
            diag_gap_tol=s2_gap,
            grow_factor=grow_factor,
            grow_every=grow_every,
            check_every=check_every,
        )
        mv_tot = mv1 + mv2
        pr_tot = pr1

        if not use_polish:
            fin = jnp.all(jnp.isfinite(x2)) & jnp.isfinite(m2)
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

        # --- Stage 3: Clean QR-Schur Active-Set Polish (tight KKT / jax.grad) ---
        g2 = _diag_energy_gap(x2, Ax2, b, inv_sqrt) if use_gap else jnp.asarray(0.0, dtype)
        need_p = (~fail2) & (~meets_target(m2, g2))

        def do_polish(_):
            if has_l:
                xl2 = x2[ns:]
                l_thresh = jnp.asarray(1e-4, dtype) * jnp.maximum(jnp.max(xl2), 1.0)
                fl0 = (
                    (xl2 > l_thresh) | ((free1[ns:] > 0.5) & (xl2 > 0.0))
                ).astype(dtype)
                fl0 = jnp.where(jnp.any(fl0 > 0.5), fl0, free1[ns:])
                f0 = jnp.concatenate([(x2[:ns] > 0.0).astype(dtype), fl0])
            else:
                f0 = (x2 > 0.0).astype(dtype)

            pol_l2 = jnp.asarray(min(polish_rtol, rtol), dtype)
            pol_comp = jnp.asarray(min(0.5 * rtol, 1e-2), dtype)
            tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype)
            lens_gap_release_floor = jnp.asarray(0.25 / max(n_l, 1), dtype) * gap_tol_arr

            def _score(m_val: Array, g_val: Array) -> Array:
                if not use_gap:
                    return m_val
                return jnp.maximum(
                    m_val / jnp.maximum(rtol_arr, tiny),
                    g_val / jnp.maximum(gap_tol_arr, tiny),
                )

            def pcond(pst):
                _, _, _, _, _, pk, _, _, pconv, pfail = pst
                return (~pconv) & (~pfail) & (pk < polish_max_rounds)

            def pbody(pst):
                xc, fc, best_x, best_m, best_g, pk, pmv, ppr, _, _ = pst
                xs, _, _, pf, mvi, pri = _masked_pcg_solve(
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
                )
                Axs = operator.matvec(xs)
                gs = Axs - b
                xp = jnp.maximum(xs, 0.0)
                ann = jnp.min(xs) >= 0.0
                Axp = lax.cond(ann, lambda _: Axs, operator.matvec, xp)
                mve = jnp.where(
                    ann,
                    jnp.asarray(1, dtype=jnp.int32),
                    jnp.asarray(2, dtype=jnp.int32),
                )
                mp = _kkt_comp_metric(xp, Axp, b)
                gp = _diag_energy_gap(xp, Axp, b, inv_sqrt) if use_gap else jnp.asarray(0.0, dtype)

                cand_fin = (~pf) & jnp.isfinite(mp) & ((not use_gap) | jnp.isfinite(gp))
                cand_ok = (~pf) & meets_target(mp, gp)
                best_ok = meets_target(best_m, best_g)
                better = cand_fin & (
                    (cand_ok & (~best_ok))
                    | ((cand_ok == best_ok) & (_score(mp, gp) < _score(best_m, best_g)))
                )
                best_x_n = jnp.where(better, xp, best_x)
                best_m_n = jnp.where(better, mp, best_m)
                best_g_n = jnp.where(better, gp, best_g)
                pconv = cand_ok

                fs_n = (~((gs[:ns] - safe_diag[:ns] * xs[:ns]) > 0.0)).astype(dtype)
                if has_l:
                    fl_c = fc[ns:] > 0.5
                    xl, gl = xs[ns:], gs[ns:]
                    pviol = jnp.where(fl_c & (xl < 0.0), -xl / inv_sqrt[ns:], -jnp.inf)
                    wn = jnp.argmax(pviol)
                    dviol = jnp.where(
                        (~fl_c) & (gl < 0.0), -gl * inv_sqrt[ns:], -jnp.inf
                    )
                    wd_gap = jnp.argmax(dviol)
                    lsc = jnp.maximum(
                        1.0, jnp.maximum(jnp.abs(Axs[ns:]), jnp.abs(b[ns:]))
                    )
                    dcomp = jnp.where((~fl_c) & (gl < 0.0), -gl / lsc, 0.0)
                    kkt_cand = (~fl_c) & (gl < 0.0) & (dcomp > jnp.asarray(0.5 * rtol, dtype))
                    dviol_kkt = jnp.where(kkt_cand, -gl * inv_sqrt[ns:], -jnp.inf)
                    wd_kkt = jnp.argmax(dviol_kkt)
                    release_kkt = jnp.any(kkt_cand)
                    if use_gap:
                        src_unchanged = jnp.all(fs_n == fc[:ns])
                        has_neg_gap = dviol[wd_gap] > 0.0
                        wd_gap_contrib = jnp.asarray(0.5, dtype) * jnp.where(
                            has_neg_gap,
                            dviol[wd_gap] * dviol[wd_gap],
                            jnp.asarray(0.0, dtype),
                        )
                        release_gap = (gp > gap_tol_arr) & has_neg_gap & (
                            (wd_gap_contrib > lens_gap_release_floor) | src_unchanged
                        )
                    else:
                        release_gap = jnp.asarray(False)
                    fl_n = jnp.where(
                        pviol[wn] > 0.0,
                        fl_c.at[wn].set(False),
                        jnp.where(
                            release_kkt,
                            fl_c.at[wd_kkt].set(True),
                            jnp.where(release_gap, fl_c.at[wd_gap].set(True), fl_c),
                        ),
                    ).astype(dtype)
                    fn = jnp.concatenate([fs_n, fl_n])
                else:
                    fn = fs_n

                return (
                    xp,
                    fn,
                    best_x_n,
                    best_m_n,
                    best_g_n,
                    pk + 1,
                    pmv + mvi + mve,
                    ppr + pri,
                    pconv,
                    pf,
                )

            _, _, bx, bm, bg, pkf, mvp, prp, _, _ = lax.while_loop(
                pcond,
                pbody,
                (
                    x2,
                    f0,
                    x2,
                    m2,
                    g2,
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.asarray(False),
                    jnp.asarray(False),
                ),
            )
            return bx, bm, bg, pkf, mvp, prp

        sol_f, met_f, gap_f, pk_f, mv_p, pr_p = lax.cond(
            need_p,
            do_polish,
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
        conv = (~failed) & meets_target(met_f, gap_f)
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
        stationarity_error = jnp.max(jnp.where(free, jnp.abs(residual), 0.0))
        kkt_error = jnp.where(free, jnp.abs(residual), jnp.maximum(-residual, 0.0))
        scale = 1.0 + jnp.abs(rhs) + jnp.abs(Ax)
        violation = jnp.max(kkt_error / scale)
        min_active = jnp.min(jnp.where(free, jnp.inf, residual))
        margin = (
            comp_abs_tol
            + comp_rel_tol * jnp.maximum(jnp.abs(rhs), jnp.abs(Ax))
            + stationarity_error
        )
        strict_ok = jnp.all(free | (residual > margin))
        kkt_ok = jnp.all(kkt_error <= kkt_abs_tol + kkt_rel_tol * scale)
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
