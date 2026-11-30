"""Krylov quadrature and signed sublattice probing for 2D SLQ log-determinants.

Provides reorthogonalized Lanczos quadrature for ``tr(log(M))`` and
``tr(log(I - M))``, unsquared Golub-Kahan bidiagonalization quadrature for
``tr(log(G^T G))``, and their singularity-free Daleckii-Krein custom VJPs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ._jax_dispatch import is_inexact_leaf

GK_BREAKDOWN_TOL = 1e-12
GK_RELATIVE_TOL_FACTOR = 4.0


def _reduce_probe_tangent(leaf):
    """Sum inexact per-probe cotangents; collapse non-inexact/float0 leaves."""
    if is_inexact_leaf(leaf):
        return jnp.sum(leaf, axis=0)
    if hasattr(leaf, "shape"):
        return np.zeros(leaf.shape[1:], dtype=jax.dtypes.float0)
    return leaf


def _evaluate_probing_trace_log(
    one_probe,
    probes: Array,
    lanczos_steps: int,
    *,
    sum_mode: bool = True,
) -> Array:
    """Evaluate probes in parallel via ``vmap`` forward and checkpointed ``lax.map`` VJP.

    Hoists all closed-over JAX tracers (including non-inexact ``int``/``bool``
    index tracers under ``vmap``) into explicit ``custom_vjp`` arguments so
    forward evaluation retains only the inputs required for recomputation
    instead of per-probe Krylov basis tensors, while reverse-mode AD recomputes
    per-probe VJPs in bounded checkpointed chunks.
    """
    probes_arr = jnp.asarray(probes)
    k = int(lanczos_steps)
    n_probes = probes_arr.shape[0]
    bwd_batch = 2 if k >= 24 else 4

    closed_jaxpr = jax.make_jaxpr(one_probe)(
        jax.ShapeDtypeStruct(probes_arr.shape[1:], probes_arr.dtype)
    )
    jaxpr = closed_jaxpr.jaxpr
    consts = closed_jaxpr.consts
    traced_mask = tuple(isinstance(c, jax.core.Tracer) for c in consts)
    traced_consts = tuple(c for c, is_t in zip(consts, traced_mask) if is_t)
    static_consts = tuple(c for c, is_t in zip(consts, traced_mask) if not is_t)

    def eval_one(z: Array, dyn_consts) -> Array:
        it_d = iter(dyn_consts)
        it_s = iter(static_consts)
        all_consts = [next(it_d) if is_t else next(it_s) for is_t in traced_mask]
        return jax.core.eval_jaxpr(jaxpr, all_consts, z)[0]

    @jax.custom_vjp
    def _run(probes_in: Array, dyn_consts) -> Array:
        ests = jax.vmap(lambda z: eval_one(z, dyn_consts))(probes_in)
        return jnp.sum(ests) if sum_mode else jnp.mean(ests)

    def _fwd(probes_in: Array, dyn_consts):
        return _run(probes_in, dyn_consts), (probes_in, dyn_consts)

    def _bwd(res, g):
        probes_in, dyn_consts = res
        g_scaled = g if sum_mode else g / jnp.asarray(n_probes, dtype=g.dtype)

        def probe_vjp(z: Array):
            _, pullback = jax.vjp(eval_one, z, dyn_consts)
            return pullback(g_scaled)

        gz, gconsts = lax.map(
            jax.checkpoint(probe_vjp), probes_in, batch_size=bwd_batch,
        )
        return gz, jax.tree.map(_reduce_probe_tangent, gconsts)

    _run.defvjp(_fwd, _bwd)
    return _run(probes_arr, traced_consts)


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


def _flush_subnormals(T: Array) -> Array:
    """Flush subnormal entries to zero to avoid GPU cuSOLVER ``eigh`` NaNs."""
    tiny = jnp.asarray(jnp.finfo(T.dtype).tiny, dtype=T.dtype)
    return jnp.where(jnp.abs(T) < tiny, jnp.zeros_like(T), T)


@jax.custom_vjp
def e1_log_e1(T: Array) -> Array:
    """Compute ``e_1^T log(T) e_1`` for symmetric ``T`` with singularity-free VJP.

    Standard ``eigh`` reverse-mode differentiation divides by ``lambda_i - lambda_j``
    and yields NaN when Lanczos produces repeated eigenvalues. Using the
    Daleckii-Krein divided-difference Fréchet derivative keeps
    ``e_1^T log(T) e_1`` smoothly differentiable everywhere.
    """
    evals, evecs = jnp.linalg.eigh(_flush_subnormals(T))
    floor = jnp.asarray(1e-12, dtype=T.dtype)
    evals_safe = jnp.maximum(evals, floor)
    u = evecs[0, :]
    return jnp.sum((u * u) * jnp.log(evals_safe))


def _e1_log_e1_fwd(T: Array):
    evals, evecs = jnp.linalg.eigh(_flush_subnormals(T))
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


e1_log_e1.defvjp(_e1_log_e1_fwd, _e1_log_e1_bwd)


@jax.custom_vjp
def e1_log_one_minus(T: Array) -> Array:
    """First-vector quadrature of ``log(I - T)`` for a small residual operator."""
    return _e1_log_one_minus_fwd(T)[0]


def _e1_log_one_minus_fwd(T: Array):
    eigenvalues, vectors = jnp.linalg.eigh(_flush_subnormals(T))
    weights = vectors[0, :] ** 2
    return jnp.sum(weights * jnp.log1p(-eigenvalues)), (eigenvalues, vectors)


def _e1_log_one_minus_bwd(res, g):
    eigenvalues, vectors = res
    dtype = eigenvalues.dtype
    tol = jnp.sqrt(jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype))
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    remaining = one - eigenvalues
    ri = remaining[:, None]
    rj = remaining[None, :]
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    scale = jnp.maximum(jnp.maximum(jnp.abs(ri), jnp.abs(rj)), tiny)
    close = jnp.abs(gaps) <= tol * scale
    safe_gaps = jnp.where(close, one, gaps)

    near_ratio = (ri >= 0.5 * rj) & (ri <= 2.0 * rj)
    use_rel = near_ratio & ~close
    safe_rel = jnp.where(use_rel, -gaps, zero) / jnp.where(use_rel, rj, one)
    use_log = ~near_ratio & ~close
    safe_ri = jnp.where(use_log, ri, one)
    safe_rj = jnp.where(use_log, rj, one)
    log_diff = jnp.where(near_ratio, jnp.log1p(safe_rel), jnp.log(safe_ri) - jnp.log(safe_rj))
    # Divided differences of log(1 - x), with symmetric midpoint limit at
    # repeated or nearly-repeated roots to prevent 0/0 gradient blowup.
    slopes = jnp.where(close, -2.0 / (ri + rj), log_diff / safe_gaps)
    first = vectors[0, :]
    weighted = slopes * (first[:, None] * first[None, :])
    gradient = vectors @ weighted @ vectors.T
    return (g * 0.5 * (gradient + gradient.T),)


e1_log_one_minus.defvjp(_e1_log_one_minus_fwd, _e1_log_one_minus_bwd)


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
    Executes all probes in parallel via ``jax.vmap`` in forward evaluation and
    decouples reverse-mode AD through checkpointed ``lax.map`` recomputation.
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
        log_value = e1_log_one_minus(T) if log_complement else e1_log_e1(T)
        return (nrm**2) * log_value

    return _evaluate_probing_trace_log(one_probe, probes, k, sum_mode=sum_mode)


def _log_svd_quadrature(s: Array, v0: Array) -> Array:
    zero = s == 0
    weights = v0 * v0
    value = 2.0 * jnp.sum(weights * jnp.log(jnp.where(zero, 1.0, s)))
    # A true zero in the probe's spectral measure has no finite logarithm.
    # Allow the evidence validity check to reject it instead of clipping it.
    return jnp.where(jnp.any(zero & (weights > 0)), -jnp.inf, value)


@jax.custom_vjp
def e1_log_svd(B: Array) -> Array:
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


e1_log_svd.defvjp(_e1_log_svd_fwd, _e1_log_svd_bwd)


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
    Executes all probes in parallel via ``jax.vmap`` during forward evaluation
    without storing full Krylov basis tensors in VJP residuals, and decouples
    reverse-mode AD via a custom VJP that recomputes per-probe derivatives
    inside checkpointed ``lax.map`` chunks (``batch_size=2`` for ``k >= 24``,
    ``4`` otherwise).
    """
    k = int(lanczos_steps)
    n_vec = probes.shape[-1]
    dtype = probes.dtype
    absolute_tol_sq = jnp.asarray(GK_BREAKDOWN_TOL**2, dtype=dtype)
    relative_tol_sq = jnp.asarray(
        (GK_RELATIVE_TOL_FACTOR * jnp.finfo(dtype).eps) ** 2, dtype=dtype,
    )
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
        return (nrm**2) * e1_log_svd(B)

    return _evaluate_probing_trace_log(one_probe, probes, k, sum_mode=sum_mode)


__all__ = [
    "GK_BREAKDOWN_TOL",
    "GK_RELATIVE_TOL_FACTOR",
    "e1_log_e1",
    "e1_log_one_minus",
    "e1_log_svd",
    "make_2d_probing_vectors",
    "probing_gk_slq_trace_log",
    "probing_slq_trace_log",
]
