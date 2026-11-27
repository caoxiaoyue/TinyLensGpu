"""Preconditioned Conjugate Gradient solver (JAX / matrix-free).

Implements standard PCG with a Cholesky-factorized preconditioner.
Designed to work inside a ``jax.jit`` context (e.g., from ``make_likelihood``).

The curvature operator is a JAX PyTree whose numerical data are traced
normally while its kernel and topology remain static JIT metadata.
"""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import Array, lax

from TinyLensGpu.utils.curvature_operator import CurvatureOperator


class BlockSchurPreconditioner(NamedTuple):
    """Cholesky data for an arrowhead source/lens-light preconditioner."""
    source_chols: Array | list[Array]
    source_masks: Array | list[Array]
    cross: Array
    schur_chol: Array


class MaskedPreconditioner(NamedTuple):
    """Apply a base inverse on free variables and identity on active ones."""
    base: Any
    mask: Array


class MaskedBlockSchurPreconditioner(NamedTuple):
    """SPD masked Block-Schur preconditioner with exact masked Schur complement.

    For ``P = [[B, C], [C^T, L]]`` with Schur complement ``S = L - C^T B^{-1} C``,
    restricting the lens block to ``free_l`` builds the exact submatrix factor
    ``sub_schur_chol`` of ``S_{F_l, F_l}`` via column-equilibrated QR directly on
    ``schur_chol`` without forming ``S = L_S L_S^T``. This avoids collinearity
    distortion of ``(S^{-1})_{F_l, F_l}`` on multi-component MGE systems while
    remaining guaranteed SPD on the free subspace by congruence.
    """

    source_chols: Array | list[Array]
    source_masks: Array | list[Array]
    cross: Array
    sub_schur_chol: Array
    free_s: Array
    free_l: Array


def build_masked_preconditioner(
    preconditioner,
    free: Array,
    use_exact_schur: bool = True,
):
    """Build an SPD preconditioner restricted to the free mask ``free`` (0/1 float)."""
    if use_exact_schur and isinstance(preconditioner, BlockSchurPreconditioner):
        source_chols, source_masks, cross, schur_chol = preconditioner
        n_source = cross.shape[0]
        free_s = free[:n_source]
        free_l = free[n_source:]
        dtype = schur_chol.dtype
        eps = jnp.finfo(dtype).eps

        # Column-equilibrated QR of [L_S^T diag(free_l) diag(c)^{-1}; diag(1 - free_l)]
        # yields R_tilde^T R_tilde with sub_chol = diag(c) R_tilde^T satisfying
        # sub_chol @ sub_chol.T = diag(free_l) S diag(free_l) + diag(1 - free_l).
        factor_t = schur_chol.T
        col_norms = jnp.linalg.norm(factor_t, axis=0)
        safe_scale = jnp.where(
            (free_l > 0.5) & (col_norms > 0.0),
            col_norms,
            jnp.asarray(1.0, dtype=dtype),
        )
        scaled_top = factor_t * (free_l / safe_scale)[None, :]
        stacked = jnp.concatenate([scaled_top, jnp.diag(1.0 - free_l)], axis=0)
        _, r_tilde = jnp.linalg.qr(stacked, mode="reduced")
        signs = jnp.where(
            jnp.diag(r_tilde) >= 0.0,
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(-1.0, dtype=dtype),
        )
        r_tilde = signs[:, None] * r_tilde
        diag_r = jnp.diag(r_tilde)
        floor = jnp.asarray(100.0 * eps, dtype=dtype)
        r_tilde = r_tilde + jnp.diag(jnp.maximum(floor - diag_r, 0.0))
        sub_chol = safe_scale[:, None] * r_tilde.T
        return MaskedBlockSchurPreconditioner(
            source_chols=source_chols,
            source_masks=source_masks,
            cross=cross,
            sub_schur_chol=sub_chol,
            free_s=free_s,
            free_l=free_l,
        )
    return MaskedPreconditioner(preconditioner, free)


class PrincipalBlockPreconditioner(NamedTuple):
    """Bounded padded principal blocks on disjoint global coordinates.

    Invalid slots have identity Cholesky rows and contribute zero to the
    physical vector. Scatter-add prevents their safe padding indices from
    overwriting a real coordinate. Optional inverse lower factors speed repeated
    applications; original Cholesky factors still define the diagonal. The
    three-argument constructor retains the triangular-solve application.
    """

    chols: Array
    indices: Array
    valid: Array
    inverse_chols: Array | None = None


def _chol_solve(chol: Array, rhs: Array) -> Array:
    """Solve ``chol @ chol.T @ x = rhs`` for a lower Cholesky factor."""
    work = jsl.solve_triangular(chol, rhs, lower=True)
    return jsl.solve_triangular(chol.T, work, lower=False)


def solve_source_blocks(
    block_chols: Array | list[Array],
    block_masks: Array | list[Array],
    rhs: Array,
) -> Array:
    """Apply a stacked or ragged block-diagonal source preconditioner."""
    if isinstance(block_chols, (list, tuple)):
        result = jnp.zeros_like(rhs)
        for chol, mask in zip(block_chols, block_masks):
            result = result.at[mask].set(_chol_solve(chol, rhs[mask]))
        return result

    def _solve_one(chol: Array, rhs_block: Array) -> Array:
        return _chol_solve(chol, rhs_block)

    rhs_blocks = rhs[block_masks]
    solved = jax.vmap(_solve_one)(block_chols, rhs_blocks)
    return jnp.zeros_like(rhs).at[block_masks].set(solved)


def apply_preconditioner(preconditioner, rhs: Array) -> Array:
    """Apply any preconditioner representation accepted by :func:`pcg_solve`.

    Keeping this operation separate lets bound-constrained solvers reuse the
    same block-Schur curvature approximation on a masked free-variable space.
    The Python type dispatch happens while tracing; all numerical work remains
    in JAX arrays and is accelerator compatible.
    """
    if isinstance(preconditioner, MaskedPreconditioner):
        base, mask = preconditioner
        return (
            mask * apply_preconditioner(base, mask * rhs)
            + (1.0 - mask) * rhs
        )

    if isinstance(preconditioner, MaskedBlockSchurPreconditioner):
        source_chols, source_masks, cross, sub_chol, free_s, free_l = preconditioner
        n_source = cross.shape[0]
        rhs_source = rhs[:n_source]
        rhs_lens = rhs[n_source:]
        u_s = free_s * solve_source_blocks(
            source_chols, source_masks, free_s * rhs_source,
        )
        schur_rhs = free_l * (rhs_lens - cross.T @ u_s)
        z_l = free_l * _chol_solve(sub_chol, schur_rhs)
        z_s = free_s * solve_source_blocks(
            source_chols, source_masks, free_s * (rhs_source - cross @ z_l),
        )
        out_s = z_s + (1.0 - free_s) * rhs_source
        out_l = z_l + (1.0 - free_l) * rhs_lens
        return jnp.concatenate([out_s, out_l])

    if isinstance(preconditioner, PrincipalBlockPreconditioner):
        chols, indices, valid, inverses = preconditioner
        blocks = rhs[indices] * valid
        if inverses is None:
            solved = jax.vmap(_chol_solve)(chols, blocks)
        else:
            # Inverse *lower factors* are prepared once, not a full system
            # inverse. Repeated small triangular vector solves are costly on
            # GPU; these bounded matvecs apply the same SPD preconditioner.
            work = jnp.einsum("bij,bj->bi", inverses, blocks, precision="highest")
            solved = jnp.einsum("bji,bj->bi", inverses, work, precision="highest")
        return jnp.zeros_like(rhs).at[indices].add(solved * valid)

    if isinstance(preconditioner, BlockSchurPreconditioner):
        source_chols, source_masks, cross, schur_chol = preconditioner
        n_source = cross.shape[0]
        rhs_source = rhs[:n_source]
        rhs_lens = rhs[n_source:]
        source_inverse_rhs = solve_source_blocks(
            source_chols, source_masks, rhs_source,
        )
        schur_rhs = rhs_lens - cross.T @ source_inverse_rhs
        lens_solution = _chol_solve(schur_chol, schur_rhs)
        source_solution = solve_source_blocks(
            source_chols, source_masks,
            rhs_source - cross @ lens_solution,
        )
        return jnp.concatenate([source_solution, lens_solution])

    if isinstance(preconditioner, tuple):
        block_chols, block_masks = preconditioner
        return solve_source_blocks(block_chols, block_masks, rhs)

    return _chol_solve(preconditioner, rhs)


def preconditioner_diagonal(preconditioner, size: int) -> Array:
    """Recover the diagonal of the SPD matrix represented by a preconditioner."""
    if isinstance(preconditioner, PrincipalBlockPreconditioner):
        chols, indices, valid = (
            preconditioner.chols,
            preconditioner.indices,
            preconditioner.valid,
        )
        return jnp.zeros(size, dtype=chols.dtype).at[indices].add(
            jnp.sum(chols**2, axis=2) * valid
        )

    if isinstance(preconditioner, BlockSchurPreconditioner):
        source_chols, source_masks, cross, schur_chol = preconditioner
        if isinstance(source_chols, (list, tuple)):
            source_diagonal = jnp.zeros(
                cross.shape[0], dtype=source_chols[0].dtype
            )
            for chol, mask in zip(source_chols, source_masks):
                source_diagonal = source_diagonal.at[mask].set(
                    jnp.sum(chol ** 2, axis=1)
                )
        else:
            source_diagonal_blocks = jnp.sum(source_chols ** 2, axis=2)
            source_diagonal = jnp.zeros(
                cross.shape[0], dtype=source_chols.dtype
            ).at[source_masks].set(source_diagonal_blocks)
        inverse_cross = jax.vmap(
            lambda column: solve_source_blocks(
                source_chols, source_masks, column,
            ),
            in_axes=1,
            out_axes=1,
        )(cross)
        schur_diagonal = jnp.sum(schur_chol ** 2, axis=1)
        lens_diagonal = schur_diagonal + jnp.sum(cross * inverse_cross, axis=0)
        return jnp.concatenate([source_diagonal, lens_diagonal])

    if isinstance(preconditioner, tuple):
        block_chols, block_masks = preconditioner
        diagonal = jnp.zeros(size, dtype=block_chols[0].dtype)
        if not isinstance(block_chols, (list, tuple)):
            return diagonal.at[block_masks].set(jnp.sum(block_chols ** 2, axis=2))
        for chol, mask in zip(block_chols, block_masks):
            diagonal = diagonal.at[mask].set(jnp.sum(chol ** 2, axis=1))
        return diagonal

    return jnp.sum(preconditioner ** 2, axis=1)


def _equilibration_diagonal(preconditioner, size: int) -> Array:
    """Diagonal scaling weights for equilibrated PCG residual checks.

    For :class:`MaskedPreconditioner`, ``apply_preconditioner`` applies
    ``M P^{-1} M + (I - M)`` while the masked system solved by adjoint PCG is
    ``M A M + (I - M)``. Returning ``mask * diag(base) + (1 - mask)`` matches
    the diagonal scale of ``M A M + (I - M)`` without forming the dense Schur
    complement ``((P^{-1})_{FF})^{-1}``.
    """
    if isinstance(preconditioner, MaskedPreconditioner):
        base, mask = preconditioner
        return mask * _equilibration_diagonal(base, size) + (1.0 - mask)
    if isinstance(preconditioner, MaskedBlockSchurPreconditioner):
        source_chols, source_masks, cross, sub_chol, free_s, free_l = preconditioner
        mask = jnp.concatenate([free_s, free_l])
        base = BlockSchurPreconditioner(source_chols, source_masks, cross, sub_chol)
        return mask * preconditioner_diagonal(base, size) + (1.0 - mask)
    return preconditioner_diagonal(preconditioner, size)


class PCGState(NamedTuple):
    """Carry state for the PCG while_loop."""
    x: Array
    r: Array
    z: Array
    p: Array
    rz_old: Array
    k: Array
    converged: Array
    failed: Array


class PCGInfo(NamedTuple):
    """Convergence diagnostics returned by :func:`pcg_solve`."""
    n_iter: Array
    residual_norm: Array
    converged: Array   # True if residual_norm <= tol
    failed: Array      # True iff solver aborted (e.g. non-positive curvature)


@partial(jax.jit, static_argnames=("max_iter", "rtol", "atol"))
def pcg_solve(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    x0: Array | None = None,
    max_iter: int = 400,
    rtol: float = 1e-5,
    atol: float = 1e-12,
) -> tuple[Array, PCGInfo]:
    r"""Solve ``A @ x = b`` with preconditioned conjugate gradient.

    Parameters
    ----------
    operator : CurvatureOperator
        Matrix-free curvature. Solvers depend only on its ``matvec`` interface
        and do not inspect source-only or joint operator data.
    b : Array, shape ``(N,)``
    preconditioner : Array, tuple, or PrincipalBlockPreconditioner
        Either a dense Cholesky lower factor ``P_chol_lower`` of shape
        ``(N, N)`` (legacy), or a block-diagonal tuple
        ``(block_chols, block_masks)`` where ``block_chols[i]`` is the
        Cholesky factor for the i-th block and ``block_masks[i]`` holds
        the global flat source indices belonging to that block.  If all
        blocks share a size, these may be stacked arrays with shapes
        ``(n_blocks, b, b)`` and ``(n_blocks, b)``.
        ``PrincipalBlockPreconditioner`` additionally supports padded bounded
        blocks with an explicit validity mask and safe scatter-add.
    x0, max_iter, rtol, atol : optional

    Returns
    -------
    tuple[Array, PCGInfo]
    """
    b = jnp.asarray(b)
    N = b.shape[0]
    dtype = b.dtype

    x = jnp.zeros(N, dtype=dtype) if x0 is None else jnp.asarray(x0, dtype=dtype)

    def _A_vec(s: Array) -> Array:
        return operator.matvec(s)

    r = b - _A_vec(x)
    z = apply_preconditioner(preconditioner, r)
    p = z
    rz_old = jnp.dot(r, z)

    tol = rtol * jnp.linalg.norm(b) + atol

    # Also check diagonally equilibrated (D^{-1/2}) and preconditioned (P^{-1})
    # residual norms so high-curvature blocks (e.g. bright unit lens-light bases)
    # cannot mask large source-plane residuals and halt PCG on a steep objective
    # slope.
    diag_p = _equilibration_diagonal(preconditioner, N).astype(dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    inv_sqrt_diag = jnp.where(
        jnp.isfinite(diag_p) & (diag_p > 0.0),
        lax.rsqrt(jnp.maximum(diag_p, tiny)),
        jnp.ones_like(diag_p),
    )
    scaled_tol = rtol * jnp.linalg.norm(inv_sqrt_diag * b) + atol

    rz_b = (
        rz_old
        if x0 is None
        else jnp.dot(b, apply_preconditioner(preconditioner, b))
    )
    precond_tol = (rtol * rtol) * jnp.maximum(rz_b, 0.0) + atol * atol

    def _is_converged(r_vec: Array, r_norm: Array, rz_val: Array) -> Array:
        scaled_r_norm = jnp.linalg.norm(inv_sqrt_diag * r_vec)
        return (
            (r_norm <= tol)
            & (scaled_r_norm <= scaled_tol)
            & (rz_val <= precond_tol)
        )

    init_r_norm = jnp.linalg.norm(r)
    init_state = PCGState(
        x=x, r=r, z=z, p=p, rz_old=rz_old,
        k=jnp.array(0, dtype=jnp.int32),
        converged=_is_converged(r, init_r_norm, rz_old),
        failed=jnp.array(False, dtype=bool),
    )

    def cond_fn(state: PCGState) -> Array:
        return (~state.converged) & (~state.failed) & (state.k < max_iter)

    def body_fn(state: PCGState) -> PCGState:
        Ap = _A_vec(state.p)
        pAp = jnp.dot(state.p, Ap)

        # Non-positive curvature → system is not SPD (numerical breakdown).
        # Conventional CG theory guarantees pAp > 0 for a true SPD operator;
        # a non-positive value signals that further iterations are futile.
        broken = (~jnp.isfinite(pAp)) | (pAp <= 0)

        safe_pAp = jnp.where(pAp > 0, pAp, 1.0)
        alpha = jnp.where(pAp > 0, state.rz_old / safe_pAp, 0.0)

        x_new = state.x + alpha * state.p
        r_new = state.r - alpha * Ap

        z_new = apply_preconditioner(preconditioner, r_new)
        rz_new = jnp.dot(r_new, z_new)

        beta = jnp.where(state.rz_old > 0, rz_new / state.rz_old, 0.0)
        p_new = z_new + beta * state.p

        r_norm = jnp.linalg.norm(r_new)
        converged = _is_converged(r_new, r_norm, rz_new)
        failed = (
            broken
            | (~jnp.isfinite(r_norm))
            | (~jnp.isfinite(rz_new))
        )

        return PCGState(
            x=x_new, r=r_new, z=z_new, p=p_new, rz_old=rz_new,
            k=state.k + 1, converged=converged, failed=failed,
        )

    final_state = lax.while_loop(cond_fn, body_fn, init_state)

    info = PCGInfo(
        n_iter=final_state.k,
        residual_norm=jnp.linalg.norm(final_state.r),
        converged=final_state.converged,
        failed=final_state.failed,
    )
    return final_state.x, info


@jax.custom_vjp
def _check_solve_gradient(x: Array, converged: Array) -> Array:
    """Identity in the primal; reject every cotangent after a failed solve."""
    return x


def _check_solve_gradient_fwd(x, converged):
    return x, converged


def _check_solve_gradient_bwd(converged, cotangent):
    return jnp.where(converged, cotangent, jnp.full_like(cotangent, jnp.nan)), None


_check_solve_gradient.defvjp(_check_solve_gradient_fwd, _check_solve_gradient_bwd)


def pcg_solve_with_implicit_grad(
    operator: CurvatureOperator,
    b: Array,
    preconditioner,
    x0: Array | None = None,
    max_iter: int = 400,
    rtol: float = 1e-5,
    atol: float = 1e-12,
    *,
    backward_max_iter: int | None = None,
    backward_rtol: float | None = None,
    backward_atol: float = 1e-12,
) -> tuple[Array, PCGInfo]:
    """Solve an SPD system with implicit derivatives of its converged solution.

    The forward iterations and diagnostics match :func:`pcg_solve`. Numerical
    preconditioning and the initial guess do not enter the solution derivative.
    The transpose solve has an independent budget and always starts from zero.
    A failed forward or adjoint solve yields NaN gradients, including with
    respect to b alone, while leaving the forward result unchanged. Only
    first-order reverse-mode differentiation is supported by this wrapper.
    """
    if backward_max_iter is None:
        backward_max_iter = max(2 * max_iter, 100)
    if backward_rtol is None:
        backward_rtol = min(rtol, 1e-7)

    def solve(matvec, rhs):
        return pcg_solve(
            operator, rhs, preconditioner, x0=x0,
            max_iter=max_iter, rtol=rtol, atol=atol,
        )

    def transpose_solve(matvec, rhs):
        x, info = pcg_solve(
            operator, rhs, preconditioner, max_iter=backward_max_iter,
            rtol=backward_rtol, atol=backward_atol,
        )
        valid = info.converged & (~info.failed) & jnp.all(jnp.isfinite(x))
        return jnp.where(valid, x, jnp.full_like(x, jnp.nan)), info

    x, info = lax.custom_linear_solve(
        operator.matvec, b, solve, transpose_solve=transpose_solve,
        symmetric=True, has_aux=True,
    )
    valid = info.converged & (~info.failed) & jnp.all(jnp.isfinite(x))
    return _check_solve_gradient(x, valid), info


__all__ = [
    "pcg_solve_with_implicit_grad", "MaskedPreconditioner",
    "MaskedBlockSchurPreconditioner", "build_masked_preconditioner",
    "pcg_solve", "PCGInfo", "PCGState", "BlockSchurPreconditioner",
    "solve_source_blocks", "apply_preconditioner", "preconditioner_diagonal",
    "PrincipalBlockPreconditioner",
]
