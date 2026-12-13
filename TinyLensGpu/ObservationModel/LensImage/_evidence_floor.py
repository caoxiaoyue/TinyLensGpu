"""Evidence-floor validation, early coarse pruning, residual certification, and scoring.

Extracted from :mod:`pixelized_image_model_operator` so the source-only
second-order SLQ pruning logic, its tracer-safe custom VJP, and the shared
floor validator used by :mod:`TinyLensGpu.Inference.build_likelihood` live in
one focused module.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from TinyLensGpu.utils.inversion.regularization import RegData
from ._inversion_score import penalize_invalid_evidence

from ._jax_dispatch import (
    batched_cond,
    merge_proposal_leaves,
    proposal_cond,
    split_proposal_leaves,
    stop_gradient_inexact,
)
from ._pixelized_regularization import safe_inv_scale
from ._slq_block_factors import unit_uniform_prior_stats


def validate_evidence_floor_model(model) -> None:
    """Ensure ``model`` supports ``evidence_floor`` pruning."""
    if (
        getattr(model, "evidence_logdet", None) != "slq"
        or getattr(model, "reg_type", None) != "second-order"
        or getattr(model, "has_lens_light", True)
    ):
        raise ValueError("evidence_floor requires source-only second-order SLQ")


def validate_evidence_floor_value(
    evidence_floor: Array | float,
    *,
    allow_tracer: bool = True,
) -> float | Array:
    """Validate that ``evidence_floor`` is a finite real scalar (or real scalar tracer).

    When ``allow_tracer=False`` (e.g., ``make_likelihood``), concrete inputs are
    normalized and returned as a Python ``float``.
    """
    if isinstance(evidence_floor, jax.core.Tracer):
        if not allow_tracer:
            raise ValueError("evidence_floor must be finite")
        if (
            evidence_floor.ndim != 0
            or evidence_floor.dtype == jnp.bool_
            or not (
                jnp.issubdtype(evidence_floor.dtype, jnp.floating)
                or jnp.issubdtype(evidence_floor.dtype, jnp.integer)
            )
        ):
            raise ValueError("evidence_floor must be finite")
        return evidence_floor

    if isinstance(evidence_floor, (bool, np.bool_)):
        raise ValueError("evidence_floor must be finite")
    floor_arr = np.asarray(evidence_floor)
    if floor_arr.ndim != 0 or floor_arr.dtype == np.bool_:
        raise ValueError("evidence_floor must be finite")
    try:
        is_real = bool(
            np.issubdtype(floor_arr.dtype, np.floating)
            or np.issubdtype(floor_arr.dtype, np.integer)
            or jnp.issubdtype(floor_arr.dtype, jnp.floating)
        )
    except TypeError:
        is_real = False
    if not is_real or not bool(np.isfinite(floor_arr)):
        raise ValueError("evidence_floor must be finite")
    if not allow_tracer:
        return float(floor_arr.item())
    return evidence_floor


def validate_evidence_floor(
    model,
    evidence_floor: Array | float,
    *,
    allow_tracer: bool = True,
) -> float | Array:
    """Validate both model compatibility and scalar finiteness for ``evidence_floor``."""
    validate_evidence_floor_model(model)
    return validate_evidence_floor_value(evidence_floor, allow_tracer=allow_tracer)


def _is_symbolic_zero(cotangent) -> bool:
    return isinstance(cotangent, jax.custom_derivatives.SymbolicZero)


def _materialize_cotangent(cotangent):
    if _is_symbolic_zero(cotangent):
        aval = cotangent.aval
        return jnp.zeros(aval.shape, dtype=aval.dtype)
    return cotangent


def _second_order_lower_bound(n, bbox, reg_data, geometry, weighting):
    """Conservative lower eigenvalue bound for the unit scaled precision.

    On each horizontal line, subtract the linear interpolant of the two
    endpoint values. The remainder is a sum of slope jumps times Dirichlet
    Green functions bounded by the line length L. Cauchy-Schwarz against
    the curvature weights A*b_y/b_x and the two unit endpoint anchors
    bounds each squared value by (1 + L³/(A*min b_y)) times line energy.
    Summing over nodes costs a factor n. Vertical and slope anchors can
    only increase the energy.
    """
    if geometry == "pixel":
        _, bound = unit_uniform_prior_stats(n, "second-order")
    else:
        length = bbox[1] - bbox[0]
        height = bbox[3] - bbox[2]
        grid = getattr(bbox, "grid", None)
        dy = height / (n - 1) if grid is None else jnp.min(jnp.diff(grid.y_axis))
        bound = 1 / (n * (1 + 2 * length**2 / (height * dy)))
    if weighting == "derivative" and reg_data.scale is not None:
        # The smallest row weight is at least min(d)^2, while changing
        # from s to z = D s costs at most max(d)^2 in squared norm.
        d = reg_data.scale
        bound *= (jnp.min(d) / jnp.max(d)) ** 2
    return bound


def compute_coarse_evidence_bound(
    source_n: int,
    lambda_reg: Array,
    reg_data: RegData,
    d_lfull: Array,
    data_1d: Array,
    noise_1d: Array,
    logdet_C: Array,
    floor: Array,
    unit_min_eig=None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute the pre-solve coarse Gaussian evidence upper bound in ``z``-space.

    Returns ``(coarse_low, valid, prior, normalizer, roundoff, slack)``.
    Does not require building a preconditioner or solving the linear system.
    """
    if unit_min_eig is None:
        _, unit_min_eig = unit_uniform_prior_stats(int(source_n), "second-order")
    prior = lambda_reg * unit_min_eig
    inv_scale, scale_valid = safe_inv_scale(reg_data.scale)
    d_lfull_z = (
        d_lfull
        if inv_scale is None
        else (inv_scale * inv_scale).astype(d_lfull.dtype) * d_lfull
    )
    data_bound = jnp.max(d_lfull_z)
    whitened_energy = jnp.sum((data_1d / noise_1d) ** 2)
    normalizer = -0.5 * (data_1d.size * jnp.log(2.0 * jnp.pi) + logdet_C)
    # The marginal covariance in white coordinates is bounded above by
    # (1 + data_bound/prior) I. Its log determinant relative to I is >= 0.
    upper = normalizer - 0.5 * whitened_energy * (prior / (prior + data_bound))
    roundoff = 32.0 * jnp.finfo(upper.dtype).eps
    slack = roundoff * (
        jnp.abs(normalizer) + whitened_energy + jnp.abs(floor)
    )
    valid = (
        scale_valid & (prior > 0) & (data_bound >= 0) & jnp.isfinite(prior + data_bound)
    )
    coarse_low = valid & jnp.isfinite(upper + slack) & (upper + slack < floor)
    return coarse_low, valid, prior, normalizer, roundoff, slack


def certify_residual_evidence_floor(
    z_source: Array,
    source_operator,
    source_rhs: Array | None,
    valid: Array,
    prior: Array,
    normalizer: Array,
    fit_score: Array,
    floor: Array,
    roundoff: Array,
    slack: Array,
    data_1d: Array,
    noise_1d: Array,
    apply_source_data_adjoint,
) -> Array:
    """Certify post-solve in ``z``-space that a source-only Gaussian score is below ``floor``."""
    fit_with_norm = normalizer + fit_score + slack
    check_residual = valid & jnp.isfinite(fit_with_norm) & (fit_with_norm < floor)

    def certify(inputs):
        z, curvature, rhs_s, pr, fit_norm, fl, rnd = inputs
        if rhs_s is None:
            rhs_s = apply_source_data_adjoint(
                data_1d / noise_1d**2, curvature.data,
            )
        inv_scale = curvature.data.regularization.inv_scale
        if inv_scale is None and curvature.data.regularization.scale is not None:
            inv_scale, _ = safe_inv_scale(curvature.data.regularization.scale)
        rhs = rhs_s if inv_scale is None else inv_scale.astype(rhs_s.dtype) * rhs_s
        ax = curvature.matvec(z)
        residual = jnp.linalg.norm(rhs - ax)
        residual = residual + rnd * (jnp.linalg.norm(rhs) + jnp.linalg.norm(ax))
        # The optimum can improve the conditional energy by at most
        # r.T @ H_z^-1 @ r / 2 <= ||r||^2 / (2 * prior).
        upper = fit_norm + 0.5 * (residual / jnp.sqrt(pr)) ** 2
        return jnp.isfinite(upper) & (upper < fl)

    return proposal_cond(
        check_residual,
        certify,
        lambda _: jnp.asarray(False),
        stop_gradient_inexact(
            (z_source, source_operator, source_rhs, prior, fit_with_norm, floor, roundoff)
        ),
    )


def solve_and_certify_evidence_floor(
    *,
    source_n: int,
    n_source: int,
    data_1d: Array,
    noise_1d: Array,
    logdet_C: Array,
    bbox: tuple,
    lambda_reg: Array,
    reg_data: RegData,
    op_data,
    source_rhs: Array | None,
    d_lfull: Array,
    evidence_floor: Array | float,
    precond_aux: tuple,
    build_preconditioner,
    build_source_operator,
    solve_source,
    forward_model,
    reg_matvec,
    apply_source_data_adjoint,
    geometry,
    weighting,
):
    """Check coarse floor before solving, then solve and certify with gated VJP.

    Proposals certified low by ``coarse_low`` skip preconditioner assembly,
    ``solve_source``, and forward rendering entirely, returning zero source/model
    arrays and a skipped ``solver_info`` (``n_iter=0``, ``converged=False``,
    ``failed=False``) with zero derivative. Proposals that enter the solve are
    then checked against the post-solve residual certificate; certified-low
    proposals skip both the solver backward VJP and SLQ log-determinant.
    """
    solve_args = (bbox, lambda_reg, reg_data, op_data, source_rhs)
    diff_init, nondiff_init, static_vals, kinds, treedef = split_proposal_leaves(
        solve_args
    )
    diff_specs = tuple((x.shape, x.dtype) for x in diff_init)
    nondiff_shapes = tuple(x.shape for x in nondiff_init)

    aux_args = stop_gradient_inexact(
        (d_lfull, jnp.asarray(evidence_floor), precond_aux)
    )
    aux_diff, aux_nondiff, aux_static, aux_kinds, aux_treedef = split_proposal_leaves(
        aux_args
    )
    aux_diff_specs = tuple((x.shape, x.dtype) for x in aux_diff)
    aux_nondiff_shapes = tuple(x.shape for x in aux_nondiff)

    def unpack_solve(diff_l, nondiff_l):
        return merge_proposal_leaves(
            diff_l, nondiff_l, static_vals, kinds, treedef,
        )

    def unpack_aux(ad_l, an_l):
        return merge_proposal_leaves(
            ad_l, an_l, aux_static, aux_kinds, aux_treedef,
        )

    def compute_coarse(diff_l, nondiff_l, ad_l, an_l):
        box, lam, r_data, _, _ = unpack_solve(diff_l, nondiff_l)
        d_lf, floor_val, _ = unpack_aux(ad_l, an_l)
        lam_sg, r_data_sg, d_lf_sg, floor_sg = stop_gradient_inexact(
            (lam, r_data, d_lf, floor_val)
        )
        return compute_coarse_evidence_bound(
            source_n,
            lam_sg,
            r_data_sg,
            d_lf_sg,
            data_1d,
            noise_1d,
            logdet_C,
            floor_sg,
            _second_order_lower_bound(
                source_n, stop_gradient_inexact(box), r_data_sg, geometry, weighting,
            ),
        )

    def run_solve_and_fit(diff_l, nondiff_l, ad_l, an_l):
        b_box, lam, r_data, op_d, s_rhs = unpack_solve(diff_l, nondiff_l)
        d_lf, _, p_aux = unpack_aux(ad_l, an_l)
        precond = build_preconditioner(
            *stop_gradient_inexact((b_box, lam, r_data, op_d, d_lf, p_aux))
        )
        src_op = build_source_operator(b_box, lam, r_data, op_d)
        solved = solve_source(
            b_box, lam, r_data, precond, op_d, s_rhs, src_op,
        )
        if len(solved) == 3:
            linear_params, solver_info, z_source = solved
        else:
            linear_params, solver_info = solved
            source_s = linear_params[:n_source]
            if r_data.scale is not None:
                safe_s = jnp.where(
                    jnp.isfinite(r_data.scale) & (r_data.scale > 0),
                    r_data.scale,
                    jnp.ones_like(r_data.scale),
                )
                z_source = safe_s.astype(source_s.dtype) * source_s
            else:
                z_source = source_s
        source = linear_params[:n_source]
        model_source = forward_model(source, b_box, op_d)
        e_d = 0.5 * jnp.sum(((data_1d - model_source) / noise_1d) ** 2)
        e_s = 0.5 * jnp.dot(z_source, reg_matvec(z_source, r_data))
        fit_score = -e_d - lam * e_s
        return (linear_params, model_source, fit_score), (solver_info, src_op, z_source)

    ((linear_aval, model_aval, fit_aval), (info_aval, _, _)) = jax.eval_shape(
        run_solve_and_fit, diff_init, nondiff_init, aux_diff, aux_nondiff,
    )

    def make_skipped_outputs():
        zero_linear = jnp.zeros(linear_aval.shape, dtype=linear_aval.dtype)
        zero_model = jnp.zeros(model_aval.shape, dtype=model_aval.dtype)
        zero_fit = jnp.zeros(fit_aval.shape, dtype=fit_aval.dtype)
        skipped_info = jax.tree.map(
            lambda aval: jnp.zeros(aval.shape, dtype=aval.dtype), info_aval,
        )
        return zero_linear, zero_model, zero_fit, skipped_info, jnp.asarray(True)

    def run_primal(diff_l, nondiff_l, ad_l, an_l):
        coarse_low, valid, prior, normalizer, roundoff, slack = compute_coarse(
            diff_l, nondiff_l, ad_l, an_l,
        )

        def solve_branch(args):
            dl, nl, adl, anl, vld, pr, norm, rnd, slk = args
            (linear_params, model_source, fit_score), (solver_info, src_op, z_source) = (
                run_solve_and_fit(dl, nl, adl, anl)
            )
            _, _, _, _, s_rhs = unpack_solve(dl, nl)
            _, floor_val, _ = unpack_aux(adl, anl)
            certified_low = certify_residual_evidence_floor(
                z_source,
                src_op,
                s_rhs,
                vld,
                pr,
                norm,
                fit_score,
                floor_val,
                rnd,
                slk,
                data_1d,
                noise_1d,
                apply_source_data_adjoint,
            )
            return linear_params, model_source, fit_score, solver_info, certified_low

        return batched_cond(
            coarse_low,
            lambda _: make_skipped_outputs(),
            solve_branch,
            (diff_l, nondiff_l, ad_l, an_l, valid, prior, normalizer, roundoff, slack),
        )

    @jax.custom_vjp
    def solve_and_certify(diff_l, nondiff_l, ad_l, an_l):
        return run_primal(diff_l, nondiff_l, ad_l, an_l)

    def _unwrap_primals(tree):
        return jax.tree.map(
            lambda p: (
                p.value
                if isinstance(p, jax.custom_derivatives.CustomVJPPrimal)
                else p
            ),
            tree,
        )

    def fwd(diff_l, nondiff_l, ad_l, an_l):
        diff_l, nondiff_l, ad_l, an_l = _unwrap_primals(
            (diff_l, nondiff_l, ad_l, an_l)
        )
        if not diff_l:
            out = run_primal(diff_l, nondiff_l, ad_l, an_l)
            return out, (jnp.asarray(True), None, None, None, None, None)

        coarse_low, valid, prior, normalizer, roundoff, slack = compute_coarse(
            diff_l, nondiff_l, ad_l, an_l,
        )

        def skip_branch(_):
            zero_grads = [jnp.zeros(shape, dtype=dt) for shape, dt in diff_specs]
            return (*make_skipped_outputs(), zero_grads)

        def solve_branch(args):
            dl, nl, adl, anl, vld, pr, norm, rnd, slk = args
            (linear_params, model_source, fit_score), pb_solve, (solver_info, src_op, z_source) = (
                jax.vjp(
                    lambda d_in: run_solve_and_fit(d_in, nl, adl, anl),
                    dl,
                    has_aux=True,
                )
            )
            _, _, _, _, s_rhs = unpack_solve(dl, nl)
            _, floor_val, _ = unpack_aux(adl, anl)
            certified_low = certify_residual_evidence_floor(
                z_source,
                src_op,
                s_rhs,
                vld,
                pr,
                norm,
                fit_score,
                floor_val,
                rnd,
                slk,
                data_1d,
                noise_1d,
                apply_source_data_adjoint,
            )

            def compute_fit_grad(pb):
                (grads,) = pb(
                    (
                        jnp.zeros(linear_aval.shape, dtype=linear_aval.dtype),
                        jnp.zeros(model_aval.shape, dtype=model_aval.dtype),
                        jnp.ones(fit_aval.shape, dtype=fit_aval.dtype),
                    )
                )
                return [
                    jnp.asarray(g, dtype=dt)
                    for g, (_, dt) in zip(grads, diff_specs)
                ]

            grad_fit_diff = batched_cond(
                certified_low,
                lambda _: [jnp.zeros(shape, dtype=dt) for shape, dt in diff_specs],
                compute_fit_grad,
                pb_solve,
            )
            return (
                linear_params,
                model_source,
                fit_score,
                solver_info,
                certified_low,
                grad_fit_diff,
            )

        (
            linear_params,
            model_source,
            fit_score,
            solver_info,
            certified_low,
            grad_fit_diff,
        ) = batched_cond(
            coarse_low,
            skip_branch,
            solve_branch,
            (diff_l, nondiff_l, ad_l, an_l, valid, prior, normalizer, roundoff, slack),
        )
        return (
            (linear_params, model_source, fit_score, solver_info, certified_low),
            (coarse_low, grad_fit_diff, diff_l, nondiff_l, ad_l, an_l),
        )

    def bwd(saved, cotangents):
        coarse_low, grad_fit_diff, diff_l, nondiff_l, ad_l, an_l = saved
        g_linear, g_model, g_fit, _, _ = cotangents
        nondiff_zeros = [
            np.zeros(shape, dtype=jax.dtypes.float0) for shape in nondiff_shapes
        ]
        ad_zeros = [jnp.zeros(shape, dtype=dt) for shape, dt in aux_diff_specs]
        an_zeros = [
            np.zeros(shape, dtype=jax.dtypes.float0) for shape in aux_nondiff_shapes
        ]
        if grad_fit_diff is None:
            return [], nondiff_zeros, ad_zeros, an_zeros

        if _is_symbolic_zero(g_linear) and _is_symbolic_zero(g_model):
            if _is_symbolic_zero(g_fit):
                g_diff = [jnp.zeros(shape, dtype=dt) for shape, dt in diff_specs]
            else:
                g_diff = [
                    jnp.where(
                        coarse_low | (jnp.asarray(g_fit, dtype=dt) == 0),
                        jnp.zeros(shape, dtype=dt),
                        jnp.asarray(g_fit, dtype=dt) * g,
                    )
                    for g, (shape, dt) in zip(grad_fit_diff, diff_specs)
                ]
            return g_diff, nondiff_zeros, ad_zeros, an_zeros

        g_linear_arr = _materialize_cotangent(g_linear)
        g_model_arr = _materialize_cotangent(g_model)
        g_fit_arr = _materialize_cotangent(g_fit)
        has_recon_cotangent = jnp.any(g_linear_arr != 0) | jnp.any(g_model_arr != 0)

        def scale_fit_grad(args):
            c_low, gf, g_list = args
            return [
                jnp.where(
                    c_low | (jnp.asarray(gf, dtype=dt) == 0),
                    jnp.zeros(shape, dtype=dt),
                    jnp.asarray(gf, dtype=dt) * g,
                )
                for g, (shape, dt) in zip(g_list, diff_specs)
            ]

        def recon_vjp(args):
            dl, nl, adl, anl, gl, gm, gf, _, _ = args
            _, pb_solve, _ = jax.vjp(
                lambda d_in: run_solve_and_fit(d_in, nl, adl, anl),
                dl,
                has_aux=True,
            )
            (grads,) = pb_solve((gl, gm, gf))
            return [jnp.asarray(g, dtype=dt) for g, (_, dt) in zip(grads, diff_specs)]

        g_diff = batched_cond(
            (~coarse_low) & has_recon_cotangent,
            recon_vjp,
            lambda args: scale_fit_grad((args[7], args[6], args[8])),
            (
                diff_l,
                nondiff_l,
                ad_l,
                an_l,
                g_linear_arr,
                g_model_arr,
                g_fit_arr,
                coarse_low,
                grad_fit_diff,
            ),
        )
        return g_diff, nondiff_zeros, ad_zeros, an_zeros

    solve_and_certify.defvjp(fwd, bwd, symbolic_zeros=True)
    return solve_and_certify(diff_init, nondiff_init, aux_diff, aux_nondiff)


def score_with_evidence_floor(
    *,
    certified_low: Array,
    solver_converged: Array,
    fit_score: Array,
    position_penalty: Array | None,
    n_data: int,
    logdet_C: Array,
    op_data,
    bbox: tuple,
    reg_data: RegData,
    lambda_reg: Array,
    d_lfull: Array,
    log_lambda: Array,
    build_source_operator,
    slq_logdet,
    get_prior_state,
    source_slq_terms,
) -> tuple[Array, Array]:
    """Evaluate single-dispatch SLQ evidence or floor penalty with AD contracts.

    Returns ``(log_evidence, evidence_valid)``.
    """
    term_inputs = (
        op_data, bbox, reg_data, lambda_reg, d_lfull, log_lambda,
    )
    dtype_terms = [
        fit_score, jnp.asarray(2.0 * jnp.pi), logdet_C,
        d_lfull, lambda_reg, log_lambda, bbox[0],
    ]
    if position_penalty is not None:
        dtype_terms.append(position_penalty)
    score_dtype = jnp.result_type(*dtype_terms)

    def score_unpruned(packed):
        inputs, base_fit, pos_penalty = packed
        op_d, b_box, r_data, lam, d_lf, log_lam = inputs
        src_op = build_source_operator(b_box, lam, r_data, op_d)
        if r_data.scaled_bands is not None:
            ratio = source_slq_terms(src_op, op_d, b_box, d_lf).ratio
        else:
            prior_dtype = jnp.result_type(d_lf, lam, b_box[0])
            ratio = slq_logdet(
                src_op,
                op_d,
                b_box,
                r_data,
                lam,
                d_lf,
                prior_diagonal=get_prior_state(prior_dtype),
                log_lambda=log_lam,
            )
        score = (
            base_fit
            - 0.5 * ratio
            - 0.5 * n_data * jnp.log(2.0 * jnp.pi)
            - 0.5 * logdet_C
        )
        if pos_penalty is not None:
            score = score + pos_penalty
        return score.astype(score_dtype)

    # Single dispatch: certified low proposals skip SLQ and yield
    # a constant penalty with zero derivative, while unpruned
    # proposals return the raw score so evidence_valid reflects
    # raw finiteness before invalid-evidence penalization.
    raw_score = proposal_cond(
        certified_low,
        lambda _: jnp.full((), -1.0e10, dtype=score_dtype),
        score_unpruned,
        (term_inputs, fit_score, position_penalty),
    )
    _, scale_valid = safe_inv_scale(reg_data.scale)
    raw_valid = solver_converged & scale_valid & jnp.isfinite(raw_score)
    evidence_valid = raw_valid & ~certified_low
    penalty = jnp.full_like(raw_score, -1.0e10)
    if position_penalty is not None:
        primary_penalty = penalty + position_penalty
        penalty = jnp.where(
            ~solver_converged & jnp.isfinite(primary_penalty),
            primary_penalty, penalty,
        )
    log_evidence = penalize_invalid_evidence(
        raw_score, certified_low | raw_valid, penalty,
    )
    return log_evidence, evidence_valid


__all__ = [
    "certify_residual_evidence_floor",
    "compute_coarse_evidence_bound",
    "score_with_evidence_floor",
    "solve_and_certify_evidence_floor",
    "validate_evidence_floor",
    "validate_evidence_floor_model",
    "validate_evidence_floor_value",
]
