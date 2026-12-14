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
from TinyLensGpu.utils.gmg_preconditioner import GMGPreconditioner, apply_gmg


class JacobiPreconditioner(NamedTuple):
    """Diagonal of the system in solver coordinates."""

    diagonal: Array


class SourceBlockDiagPreconditioner(NamedTuple):
    """Stacked or ragged block-diagonal Cholesky preconditioner for source nodes."""

    block_chols: Array | list[Array]
    block_masks: Array | list[Array]


class FastBlockDiagPreconditioner(NamedTuple):
    """Uniform stacked block-diagonal preconditioner with pre-inverted ``L^{-1}``."""

    block_chols: Array
    block_linvs: Array
    block_masks: Array


def _resolve_source_preconditioner(source_chols, source_masks):
    """Normalize a Block-Schur source slot into a standalone preconditioner."""
    if source_masks is None:
        return source_chols
    return SourceBlockDiagPreconditioner(source_chols, source_masks)


class BlockSchurPreconditioner(NamedTuple):
    """Cholesky or general-source data for an arrowhead source/lens preconditioner.

    ``source_masks is None`` signals a general source preconditioner (such as
    :class:`GMGPreconditioner` or :class:`FastBlockDiagPreconditioner`) stored
    in ``source_chols``. Optional ``inv_cross`` (``B^{-1} C``) and
    ``schur_linv`` (``L_S^{-1}``) enable single-solve SPD Schur application.
    """
    source_chols: Any
    source_masks: Array | list[Array] | None
    cross: Array
    schur_chol: Array
    inv_cross: Array | None = None
    schur_linv: Array | None = None

    @property
    def source_preconditioner(self):
        """Return the standalone source preconditioner for the ``B`` block."""
        return _resolve_source_preconditioner(self.source_chols, self.source_masks)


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

    When ``inv_cross`` (``B^{-1} C``) is cached and all source coordinates are
    free (statically via ``free_s=None`` or dynamically via ``all(free_s > 0.5)``),
    :func:`apply_preconditioner` uses the single-solve SPD Schur identity and
    invokes the source preconditioner only once per application.
    """

    source_chols: Any
    source_masks: Array | list[Array] | None
    cross: Array
    sub_schur_chol: Array
    free_s: Array | None
    free_l: Array
    sub_schur_linv: Array | None = None
    inv_cross: Array | None = None
    masked_inv_cross: Array | None = None

    @property
    def source_preconditioner(self):
        """Return the standalone source preconditioner for the ``B`` block."""
        return _resolve_source_preconditioner(self.source_chols, self.source_masks)


def build_dirichlet_masked_gmg(
    gmg: GMGPreconditioner,
    free_s: Array,
    penalty_mult: float = 2.0,
) -> GMGPreconditioner:
    """Rebuild a GMG V-cycle with Dirichlet diagonal damping on clamped source pixels.

    On stiff second-order (biharmonic) operators, applying an unmasked GMG
    inverse to a masked subspace retains smooth Neumann modes across clamped
    pixels, causing ``(M_s B^{-1} M_s) A_{FF}`` to lose spectral equivalence.
    Adding ``penalty_mult * diag(B)`` on clamped pixels suppresses that leakage
    while keeping the V-cycle strictly symmetric SPD and avoiding coarse-grid
    over-damping.
    """
    hier = gmg.hierarchy
    if hier.reg_type == "zero-order" or penalty_mult <= 0.0:
        return gmg

    all_free_s = jnp.all(free_s > 0.5)

    def _rebuild(_):
        dtype = gmg.Ds[0].dtype
        n = hier.n
        n_levels = len(hier.sizes)
        mats = hier.arrays_for_dtype(dtype)
        P1ds = mats["P1ds"]
        r_diags_unit = mats["r_diags_unit"]
        eye_c = mats["eye_c"]
        eps_floor = jnp.asarray(1e-30, dtype=dtype)
        pen = jnp.asarray(penalty_mult, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        f2d = free_s.reshape(n, n)
        diag0_2d = gmg.diag_flat.reshape(n, n).astype(dtype)
        if gmg.inv_node_scale is not None:
            w_2d = gmg.inv_node_scale.reshape(n, n).astype(dtype)
            diag0_2d = diag0_2d * (w_2d * w_2d)
        D_cur = jnp.where(f2d > 0.5, gmg.Ds[0], gmg.Ds[0] + pen * diag0_2d)

        if gmg.scaled_bands is not None:
            return gmg.with_damped_data(D_cur)

        Ds_new = []
        inv_diags_new = []
        for idx in range(n_levels):
            r_diag_l = gmg.lam_sfs[idx] * r_diags_unit[idx]
            Ds_new.append(D_cur)
            inv_diags_new.append(one / jnp.maximum(D_cur + r_diag_l, eps_floor))
            if idx < n_levels - 1:
                P = P1ds[idx]
                if hier.prolong_order > 1:
                    Q = jnp.abs(P) * jnp.sum(jnp.abs(P), axis=1, keepdims=True)
                else:
                    Q = P
                D_cur = jnp.matmul(
                    jnp.matmul(Q.T, D_cur, precision="highest"),
                    Q,
                    precision="highest",
                )

        A_c = jnp.diag(Ds_new[-1].ravel()) + gmg.lam_sfs[-1] * mats["Rc_unit"]
        A_c = jnp.asarray(0.5, dtype=dtype) * (A_c + A_c.T)
        jitter = jnp.asarray(1e-6, dtype=dtype) * jnp.maximum(
            jnp.mean(jnp.abs(jnp.diag(A_c))), jnp.asarray(1e-8, dtype=dtype)
        )
        L_c = jnp.linalg.cholesky(A_c + jitter * eye_c)
        L_c_inv = jsl.solve_triangular(L_c, eye_c, lower=True)
        return GMGPreconditioner(
            Ds=tuple(Ds_new),
            inv_diags=tuple(inv_diags_new),
            lam_sfs=gmg.lam_sfs,
            coarse_linv=L_c_inv,
            inv_node_scale=gmg.inv_node_scale,
            diag_flat=gmg.diag_flat,
            hierarchy=hier,
            nu=gmg.nu,
        )

    return lax.cond(all_free_s, lambda _: gmg, _rebuild, operand=None)


def prepare_schur_factor_inverse(chol: Array) -> Array | None:
    """Cache the inverse lower factor for scalar or Float64 Schur blocks."""
    # Float32 joint fits with collinear lens bases are sensitive to rounding
    # in the preconditioner. Keep triangular solves for multi-basis blocks.
    if chol.shape[0] > 1 and chol.dtype != jnp.float64:
        return None
    eye = jnp.eye(chol.shape[0], dtype=chol.dtype)
    return jsl.solve_triangular(chol, eye, lower=True)


def build_masked_preconditioner(
    preconditioner,
    free: Array,
    use_exact_schur: bool = True,
    *,
    source_all_free: bool = False,
    gmg_clamp_penalty: float = 0.0,
    cache_masked_cross: bool = False,
):
    """Build an SPD preconditioner restricted to the free mask ``free`` (0/1 float)."""
    if use_exact_schur and isinstance(preconditioner, BlockSchurPreconditioner):
        source_chols = preconditioner.source_chols
        source_masks = preconditioner.source_masks
        cross = preconditioner.cross
        schur_chol = preconditioner.schur_chol
        n_source = cross.shape[0]
        free_s = None if source_all_free else free[:n_source]
        free_l = free[n_source:]
        dtype = schur_chol.dtype
        eps = jnp.finfo(dtype).eps

        if (
            gmg_clamp_penalty > 0.0
            and free_s is not None
            and source_masks is None
            and isinstance(source_chols, GMGPreconditioner)
        ):
            source_chols = build_dirichlet_masked_gmg(
                source_chols, free_s, penalty_mult=gmg_clamp_penalty,
            )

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

        masked_inv_cross = None
        if cache_masked_cross and free_s is not None:
            all_free_s = jnp.all(free_s > 0.5)
            has_free_l = jnp.any(free_l > 0.5)

            def _compute_masked_cross(_):
                return (
                    free_s[:, None]
                    * jax.vmap(
                        lambda col: apply_source_preconditioner(
                            source_chols, source_masks, free_s * col,
                        ),
                        in_axes=1,
                        out_axes=1,
                    )(cross)
                ).astype(cross.dtype)

            if preconditioner.inv_cross is not None:
                masked_inv_cross = lax.cond(
                    all_free_s,
                    lambda _: preconditioner.inv_cross,
                    lambda _: lax.cond(
                        has_free_l,
                        _compute_masked_cross,
                        lambda _: jnp.zeros_like(cross),
                        operand=None,
                    ),
                    operand=None,
                )
            else:
                masked_inv_cross = lax.cond(
                    has_free_l,
                    _compute_masked_cross,
                    lambda _: jnp.zeros_like(cross),
                    operand=None,
                )

        return MaskedBlockSchurPreconditioner(
            source_chols=source_chols,
            source_masks=source_masks,
            cross=cross,
            sub_schur_chol=sub_chol,
            free_s=free_s,
            free_l=free_l,
            sub_schur_linv=prepare_schur_factor_inverse(sub_chol),
            inv_cross=preconditioner.inv_cross,
            masked_inv_cross=masked_inv_cross,
        )
    if gmg_clamp_penalty > 0.0 and isinstance(preconditioner, GMGPreconditioner):
        preconditioner = build_dirichlet_masked_gmg(
            preconditioner, free, penalty_mult=gmg_clamp_penalty,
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


def _chol_solve(chol: Array, rhs: Array, *, inverse_chol: Array | None = None) -> Array:
    """Solve with a lower Cholesky factor, using its cached inverse when available."""
    if inverse_chol is not None:
        work = jnp.matmul(inverse_chol, rhs, precision="highest")
        return jnp.matmul(inverse_chol.T, work, precision="highest")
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


def apply_source_preconditioner(source_chols, source_masks, rhs: Array) -> Array:
    """Apply the source preconditioner component of a Block-Schur preconditioner."""
    return apply_preconditioner(
        _resolve_source_preconditioner(source_chols, source_masks), rhs,
    )


def _block_diag_diagonal(
    block_chols: Array | list[Array],
    block_masks: Array | list[Array],
    size: int,
) -> Array:
    """Recover the diagonal of a stacked or ragged block-diagonal Cholesky factor."""
    if isinstance(block_chols, (list, tuple)):
        diagonal = jnp.zeros(size, dtype=block_chols[0].dtype)
        for chol, mask in zip(block_chols, block_masks):
            diagonal = diagonal.at[mask].set(jnp.sum(chol**2, axis=1))
        return diagonal
    return jnp.zeros(size, dtype=block_chols.dtype).at[block_masks].set(
        jnp.sum(block_chols**2, axis=2)
    )


def apply_preconditioner(preconditioner, rhs: Array) -> Array:
    """Apply any preconditioner representation accepted by :func:`pcg_solve`.

    Keeping this operation separate lets bound-constrained solvers reuse the
    same block-Schur curvature approximation on a masked free-variable space.
    The Python type dispatch happens while tracing; all numerical work remains
    in JAX arrays and is accelerator compatible.
    """
    if isinstance(preconditioner, JacobiPreconditioner):
        return rhs / preconditioner.diagonal

    if isinstance(preconditioner, GMGPreconditioner):
        return apply_gmg(preconditioner, rhs)

    if isinstance(preconditioner, FastBlockDiagPreconditioner):
        _, block_linvs, block_masks = preconditioner
        blocks = rhs[block_masks]
        work = jnp.einsum("bij,bj->bi", block_linvs, blocks, precision="highest")
        solved = jnp.einsum("bji,bj->bi", block_linvs, work, precision="highest")
        return jnp.zeros_like(rhs).at[block_masks].set(solved, unique_indices=True)

    if isinstance(preconditioner, SourceBlockDiagPreconditioner):
        return solve_source_blocks(
            preconditioner.block_chols, preconditioner.block_masks, rhs,
        )

    if isinstance(preconditioner, MaskedPreconditioner):
        base, mask = preconditioner
        return (
            mask * apply_preconditioner(base, mask * rhs)
            + (1.0 - mask) * rhs
        )

    if isinstance(preconditioner, MaskedBlockSchurPreconditioner):
        source_chols = preconditioner.source_chols
        source_masks = preconditioner.source_masks
        cross = preconditioner.cross
        sub_chol = preconditioner.sub_schur_chol
        free_s = preconditioner.free_s
        free_l = preconditioner.free_l
        sub_linv = preconditioner.sub_schur_linv
        inv_cross = preconditioner.inv_cross
        masked_inv_cross = preconditioner.masked_inv_cross
        n_source = cross.shape[0]
        rhs_source = rhs[:n_source]
        rhs_lens = rhs[n_source:]
        if free_s is None:
            u_s = apply_source_preconditioner(source_chols, source_masks, rhs_source)
            if inv_cross is not None:
                schur_rhs = free_l * (rhs_lens - inv_cross.T @ rhs_source)
                z_l = free_l * _chol_solve(sub_chol, schur_rhs, inverse_chol=sub_linv)
                out_s = u_s - inv_cross @ z_l
            else:
                schur_rhs = free_l * (rhs_lens - cross.T @ u_s)
                z_l = free_l * _chol_solve(sub_chol, schur_rhs, inverse_chol=sub_linv)
                out_s = apply_source_preconditioner(
                    source_chols, source_masks, rhs_source - cross @ z_l,
                )
            out_l = z_l + (1.0 - free_l) * rhs_lens
            return jnp.concatenate([out_s, out_l])

        u_s = free_s * apply_source_preconditioner(
            source_chols, source_masks, free_s * rhs_source,
        )
        if masked_inv_cross is not None:
            schur_rhs = free_l * (rhs_lens - masked_inv_cross.T @ rhs_source)
            z_l = free_l * _chol_solve(sub_chol, schur_rhs, inverse_chol=sub_linv)
            z_s = u_s - masked_inv_cross @ z_l
        else:
            has_free_l = jnp.any(free_l > 0.5)
            if inv_cross is not None:
                all_free_s = jnp.all(free_s > 0.5)
                cross_term = jnp.where(
                    all_free_s, inv_cross.T @ rhs_source, cross.T @ u_s,
                )
                schur_rhs = free_l * (rhs_lens - cross_term)
                z_l = free_l * _chol_solve(sub_chol, schur_rhs, inverse_chol=sub_linv)
                # Only take the 2x source-preconditioner branch when source pixels
                # are actually clamped (non-free) and at least one lens basis is free.
                z_s = lax.cond(
                    all_free_s | (~has_free_l),
                    lambda args: args[0] - inv_cross @ args[1],
                    lambda args: free_s * apply_source_preconditioner(
                        source_chols, source_masks, free_s * (args[2] - cross @ args[1]),
                    ),
                    (u_s, z_l, rhs_source),
                )
            else:
                schur_rhs = free_l * (rhs_lens - cross.T @ u_s)
                z_l = free_l * _chol_solve(sub_chol, schur_rhs, inverse_chol=sub_linv)
                z_s = lax.cond(
                    ~has_free_l,
                    lambda args: args[0],
                    lambda args: free_s * apply_source_preconditioner(
                        source_chols, source_masks, free_s * (args[2] - cross @ args[1]),
                    ),
                    (u_s, z_l, rhs_source),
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
        source_chols = preconditioner.source_chols
        source_masks = preconditioner.source_masks
        cross = preconditioner.cross
        schur_chol = preconditioner.schur_chol
        inv_cross = preconditioner.inv_cross
        schur_linv = preconditioner.schur_linv
        n_source = cross.shape[0]
        rhs_source = rhs[:n_source]
        rhs_lens = rhs[n_source:]
        u_s = apply_source_preconditioner(source_chols, source_masks, rhs_source)
        if inv_cross is not None:
            schur_rhs = rhs_lens - inv_cross.T @ rhs_source
            lens_solution = _chol_solve(schur_chol, schur_rhs, inverse_chol=schur_linv)
            source_solution = u_s - inv_cross @ lens_solution
            return jnp.concatenate([source_solution, lens_solution])
        schur_rhs = rhs_lens - cross.T @ u_s
        lens_solution = _chol_solve(schur_chol, schur_rhs, inverse_chol=schur_linv)
        source_solution = apply_source_preconditioner(
            source_chols, source_masks, rhs_source - cross @ lens_solution,
        )
        return jnp.concatenate([source_solution, lens_solution])

    if isinstance(preconditioner, tuple):
        block_chols, block_masks = preconditioner
        return solve_source_blocks(block_chols, block_masks, rhs)

    return _chol_solve(preconditioner, rhs)


def preconditioner_diagonal(preconditioner, size: int) -> Array:
    """Recover the diagonal of the SPD matrix represented by a preconditioner."""
    if isinstance(preconditioner, JacobiPreconditioner):
        return preconditioner.diagonal

    if isinstance(preconditioner, GMGPreconditioner):
        return preconditioner.diag_flat

    if isinstance(preconditioner, FastBlockDiagPreconditioner):
        block_chols, _, block_masks = preconditioner
        return jnp.zeros(size, dtype=block_chols.dtype).at[block_masks].set(
            jnp.sum(block_chols**2, axis=2)
        )

    if isinstance(preconditioner, SourceBlockDiagPreconditioner):
        return _block_diag_diagonal(
            preconditioner.block_chols, preconditioner.block_masks, size,
        )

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
        source_chols = preconditioner.source_chols
        source_masks = preconditioner.source_masks
        cross = preconditioner.cross
        schur_chol = preconditioner.schur_chol
        inv_cross = preconditioner.inv_cross
        source_diagonal = preconditioner_diagonal(
            preconditioner.source_preconditioner, cross.shape[0],
        )
        if inv_cross is None:
            inv_cross = jax.vmap(
                lambda column: apply_source_preconditioner(
                    source_chols, source_masks, column,
                ),
                in_axes=1,
                out_axes=1,
            )(cross)
        schur_diagonal = jnp.sum(schur_chol ** 2, axis=1)
        lens_diagonal = schur_diagonal + jnp.sum(cross * inv_cross, axis=0)
        return jnp.concatenate([source_diagonal, lens_diagonal])

    if isinstance(preconditioner, tuple):
        block_chols, block_masks = preconditioner
        return _block_diag_diagonal(block_chols, block_masks, size)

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
        free_s = (
            jnp.ones(preconditioner.cross.shape[0], dtype=preconditioner.free_l.dtype)
            if preconditioner.free_s is None
            else preconditioner.free_s
        )
        mask = jnp.concatenate([free_s, preconditioner.free_l])
        base = BlockSchurPreconditioner(
            preconditioner.source_chols,
            preconditioner.source_masks,
            preconditioner.cross,
            preconditioner.sub_schur_chol,
            inv_cross=preconditioner.inv_cross,
        )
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
    preconditioner : Array, tuple, or preconditioner NamedTuple
        Any SPD preconditioner supported by :func:`apply_preconditioner`:

        - Dense Cholesky lower factor ``P_chol_lower`` of shape ``(N, N)`` (legacy).
        - :class:`SourceBlockDiagPreconditioner` or legacy tuple
          ``(block_chols, block_masks)`` for stacked or ragged block-diagonal
          Cholesky factors.
        - :class:`FastBlockDiagPreconditioner` for uniform stacked blocks with
          pre-inverted lower factors ``L^{-1}``.
        - :class:`GMGPreconditioner` for Galerkin geometric multigrid V-cycles.
        - :class:`PrincipalBlockPreconditioner` for padded bounded blocks with
          an explicit validity mask and safe scatter-add.
        - :class:`BlockSchurPreconditioner` for joint source/lens arrowhead
          systems (with optional cached ``inv_cross`` and ``schur_linv``).
        - :class:`MaskedPreconditioner` or :class:`MaskedBlockSchurPreconditioner`
          for active-set / adjoint masked linear systems.
    x0, max_iter, rtol, atol : optional

    Returns
    -------
    tuple[Array, PCGInfo]
    """
    b = jnp.asarray(b)
    N = b.shape[0]
    dtype = b.dtype

    def _A_vec(s: Array) -> Array:
        return operator.matvec(s)

    if x0 is None:
        x = jnp.zeros(N, dtype=dtype)
        r = b
    else:
        x = jnp.asarray(x0, dtype=dtype)
        r = b - _A_vec(x)

    z = apply_preconditioner(preconditioner, r)
    p = z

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

    # Fuse initial norms and inner products into one reduction.
    b_scaled = inv_sqrt_diag * b
    if x0 is None:
        init_stats = jnp.sum(
            jnp.stack([b * b, b_scaled * b_scaled, r * z], axis=0), axis=1
        )
        b_norm2, b_sc2, rz_old = init_stats[0], init_stats[1], init_stats[2]
        r_norm2, r_sc2, rz_b = b_norm2, b_sc2, rz_old
    else:
        r_scaled = inv_sqrt_diag * r
        z_b = apply_preconditioner(preconditioner, b)
        init_stats = jnp.sum(
            jnp.stack(
                [b * b, b_scaled * b_scaled, r * r, r_scaled * r_scaled, r * z, b * z_b],
                axis=0,
            ),
            axis=1,
        )
        b_norm2, b_sc2, r_norm2, r_sc2, rz_old, rz_b = (
            init_stats[0], init_stats[1], init_stats[2],
            init_stats[3], init_stats[4], init_stats[5],
        )

    tol = rtol * jnp.sqrt(b_norm2) + atol
    scaled_tol = rtol * jnp.sqrt(b_sc2) + atol
    precond_tol = (rtol * rtol) * jnp.maximum(rz_b, 0.0) + atol * atol

    def _is_converged(r_norm: Array, scaled_r_norm: Array, rz_val: Array) -> Array:
        return (
            (r_norm <= tol)
            & (scaled_r_norm <= scaled_tol)
            & (rz_val <= precond_tol)
        )

    init_state = PCGState(
        x=x, r=r, z=z, p=p, rz_old=rz_old,
        k=jnp.array(0, dtype=jnp.int32),
        converged=_is_converged(jnp.sqrt(r_norm2), jnp.sqrt(r_sc2), rz_old),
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

        # Single fused reduction for (r·z, ||r||^2, ||D^{-1/2} r||^2).
        r_scaled = inv_sqrt_diag * r_new
        stats = jnp.sum(
            jnp.stack([r_new * z_new, r_new * r_new, r_scaled * r_scaled], axis=0),
            axis=1,
        )
        rz_new, r_norm2_new, r_sc2_new = stats[0], stats[1], stats[2]

        beta = jnp.where(state.rz_old > 0, rz_new / state.rz_old, 0.0)
        p_new = z_new + beta * state.p

        r_norm = jnp.sqrt(r_norm2_new)
        scaled_r_norm = jnp.sqrt(r_sc2_new)
        converged = _is_converged(r_norm, scaled_r_norm, rz_new)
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
    check_true_residual: bool = False,
) -> tuple[Array, PCGInfo]:
    """Solve an SPD system with implicit derivatives of its converged solution.

    With check_true_residual, recompute ||Ax-b|| after both solves and
    require the same unscaled tolerance as the iteration. Numerical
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

    def run(rhs, initial, budget, relative, absolute):
        x, info = pcg_solve(
            operator, rhs, preconditioner, x0=initial,
            max_iter=budget, rtol=relative, atol=absolute,
        )
        if check_true_residual:
            residual = jnp.linalg.norm(operator.matvec(x) - rhs)
            finite = jnp.isfinite(residual)
            accurate = residual <= relative * jnp.linalg.norm(rhs) + absolute
            info = info._replace(
                residual_norm=residual,
                converged=info.converged & ~info.failed & finite & accurate,
                failed=info.failed | ~finite,
            )
        return x, info

    def solve(matvec, rhs):
        return run(rhs, x0, max_iter, rtol, atol)

    def transpose_solve(matvec, rhs):
        x, info = run(rhs, None, backward_max_iter, backward_rtol, backward_atol)
        valid = info.converged & (~info.failed) & jnp.all(jnp.isfinite(x))
        return jnp.where(valid, x, jnp.full_like(x, jnp.nan)), info

    x, info = lax.custom_linear_solve(
        operator.matvec, b, solve, transpose_solve=transpose_solve,
        symmetric=True, has_aux=True,
    )
    valid = info.converged & (~info.failed) & jnp.all(jnp.isfinite(x))
    return _check_solve_gradient(x, valid), info


__all__ = [
    "JacobiPreconditioner",
    "pcg_solve_with_implicit_grad", "MaskedPreconditioner",
    "MaskedBlockSchurPreconditioner", "build_masked_preconditioner",
    "build_dirichlet_masked_gmg",
    "prepare_schur_factor_inverse", "SourceBlockDiagPreconditioner",
    "pcg_solve", "PCGInfo", "PCGState", "BlockSchurPreconditioner",
    "FastBlockDiagPreconditioner", "GMGPreconditioner",
    "solve_source_blocks", "apply_source_preconditioner",
    "apply_preconditioner", "preconditioner_diagonal",
    "PrincipalBlockPreconditioner",
]
