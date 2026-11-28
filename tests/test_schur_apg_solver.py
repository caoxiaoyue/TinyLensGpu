"""Unit and integration tests for Schur-APG NNLS and MaskedBlockSchurPreconditioner."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    GaussianEllipse,
    PhysicalModel,
    SIE,
    SersicEllipse,
)
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import (
    PixelizedSourceModel,
)
import TinyLensGpu.utils.cg_solver as cg_solver_mod
from TinyLensGpu.utils.cg_solver import (
    BlockSchurPreconditioner,
    MaskedBlockSchurPreconditioner,
    MaskedPreconditioner,
    SourceBlockDiagPreconditioner,
    apply_preconditioner,
    build_masked_preconditioner,
    pcg_solve,
    preconditioner_diagonal,
    prepare_schur_factor_inverse,
    _equilibration_diagonal,
)
from TinyLensGpu.utils.curvature_operator import CurvatureOperator
from TinyLensGpu.utils.gmg_preconditioner import (
    StaticGMGHierarchy,
    build_gmg_preconditioner,
)
from TinyLensGpu.utils.schur_apg_solver import (
    SchurAPGInfo,
    _diag_energy_gap,
    _masked_pcg_solve,
    _schur_initial_lens_free_qr,
    schur_apg_nnls_solve,
    schur_apg_nnls_solve_with_implicit_grad,
)


def _dense_matvec(x, matrix, _spec):
    return matrix @ x


def _dense_operator(matrix):
    return CurvatureOperator(matrix, _dense_matvec, None, int(matrix.shape[0]))


def _make_block_schur_system(
    *,
    n_blocks: int = 3,
    block_size: int = 4,
    n_lens: int = 6,
    collinear_lens: bool = False,
    cross_scale: float = 1.0,
    dtype=jnp.float32,
):
    """Build a synthetic SPD arrowhead system with exact BlockSchurPreconditioner."""
    rng = np.random.default_rng(7)
    n_source = n_blocks * block_size
    source_blocks = []
    source_chols = []
    source_masks = []
    for k in range(n_blocks):
        m = rng.normal(size=(block_size, block_size))
        blk = m.T @ m + 1.5 * np.eye(block_size)
        source_blocks.append(blk)
        source_chols.append(np.linalg.cholesky(blk))
        source_masks.append(np.arange(k * block_size, (k + 1) * block_size))

    B = np.zeros((n_source, n_source))
    for k, blk in enumerate(source_blocks):
        sl = slice(k * block_size, (k + 1) * block_size)
        B[sl, sl] = blk
    # Weak off-block source coupling so operator != preconditioner
    tridiag = 0.05 * (np.eye(n_source, k=1) + np.eye(n_source, k=-1))
    A_ss = B + tridiag + 0.2 * np.eye(n_source)

    if collinear_lens:
        # Strongly collinear & multi-scale lens columns mimicking 20-MGE
        grid = np.linspace(0.0, 1.0, 24)
        sigmas = np.geomspace(0.08, 0.9, n_lens)
        basis = np.exp(-0.5 * (grid[:, None] / sigmas[None, :]) ** 2)
        scales = np.geomspace(1.0, 50.0, n_lens)
        G_l = basis * scales[None, :]
        L_raw = G_l.T @ G_l + 1e-3 * np.eye(n_lens)
    else:
        ml = rng.normal(size=(n_lens, n_lens))
        L_raw = ml.T @ ml + 2.0 * np.eye(n_lens)

    C = 0.25 * rng.normal(size=(n_source, n_lens))
    # Ensure A_ll - C^T B^{-1} C is comfortably SPD
    B_inv_C = np.linalg.solve(B, C)
    cross_curv = C.T @ B_inv_C
    L = L_raw + 1.5 * cross_curv + 0.5 * np.eye(n_lens)

    A = np.block([[A_ss, C], [C.T, L]])
    S_precond = L - (cross_scale ** 2) * cross_curv
    schur_chol = np.linalg.cholesky(0.5 * (S_precond + S_precond.T))

    precond = BlockSchurPreconditioner(
        source_chols=jnp.asarray(np.stack(source_chols), dtype=dtype),
        source_masks=jnp.asarray(np.stack(source_masks), dtype=jnp.int32),
        cross=jnp.asarray(cross_scale * C, dtype=dtype),
        schur_chol=jnp.asarray(schur_chol, dtype=dtype),
    )
    return jnp.asarray(A, dtype=dtype), precond, n_source


# ------------------------------------------------------------------
# MaskedBlockSchurPreconditioner unit tests
# ------------------------------------------------------------------


@pytest.mark.unit
def test_masked_block_schur_preconditioner_factor_and_spd():
    A, precond, ns = _make_block_schur_system(collinear_lens=True, dtype=jnp.float32)
    n = A.shape[0]
    free_s = jnp.array([1, 0, 1, 1] * 3, dtype=jnp.float32)
    free_l = jnp.array([1, 0, 1, 0, 1, 1], dtype=jnp.float32)
    free = jnp.concatenate([free_s, free_l])

    masked = build_masked_preconditioner(precond, free, use_exact_schur=True)
    assert isinstance(masked, MaskedBlockSchurPreconditioner)
    assert masked.sub_schur_linv is None

    # Check sub_schur_chol reproduces exact masked Schur complement
    S_exact = precond.schur_chol @ precond.schur_chol.T
    S_masked_expected = (free_l[:, None] * free_l[None, :]) * S_exact + jnp.diag(1.0 - free_l)
    S_masked_actual = masked.sub_schur_chol @ masked.sub_schur_chol.T
    np.testing.assert_allclose(S_masked_actual, S_masked_expected, rtol=1e-4, atol=1e-4)

    # Verify operator M^{-1} is symmetric and SPD on R^n (identity on active entries)
    M_inv = jax.vmap(lambda e: apply_preconditioner(masked, e))(jnp.eye(n, dtype=jnp.float32))
    np.testing.assert_allclose(M_inv, M_inv.T, rtol=1e-4, atol=1e-5)
    eigvals = jnp.linalg.eigvalsh(0.5 * (M_inv + M_inv.T))
    assert float(jnp.min(eigvals)) > 0.0

    # Active entries map to identity
    active_idx = jnp.where(free < 0.5)[0]
    np.testing.assert_allclose(M_inv[active_idx, active_idx], 1.0, atol=1e-6)

    # Equilibration diagonal is finite and positive everywhere
    eq_diag = _equilibration_diagonal(masked, n)
    assert jnp.all(jnp.isfinite(eq_diag)) and jnp.all(eq_diag > 0.0)
    np.testing.assert_allclose(eq_diag[active_idx], 1.0, atol=1e-6)

    # Works directly inside pcg_solve on masked system
    A_masked = (free[:, None] * free[None, :]) * A + jnp.diag(1.0 - free)
    rhs = free * jnp.linspace(-1.0, 2.0, n, dtype=jnp.float32)
    x_sol, info = pcg_solve(_dense_operator(A_masked), rhs, masked, max_iter=100, rtol=1e-5)
    assert info.converged and not info.failed
    np.testing.assert_allclose(A_masked @ x_sol, rhs, rtol=1e-4, atol=1e-4)


@pytest.mark.unit
def test_build_masked_preconditioner_falls_back_for_dense():
    L = jnp.eye(4)
    free = jnp.array([1.0, 0.0, 1.0, 1.0])
    masked = build_masked_preconditioner(L, free)
    assert isinstance(masked, MaskedPreconditioner)


@pytest.mark.unit
@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("partial_source", [False, True])
def test_masked_block_schur_inv_cross_matches_two_solve(x64, partial_source):
    """Single-solve fast path matches 2-solve path across dtypes, masks, jit/vmap, and AD."""
    with jax.experimental.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        rtol = 1e-11 if x64 else 2e-4
        atol = 1e-12 if x64 else 2e-5
        A, precond_nocache, ns = _make_block_schur_system(
            collinear_lens=True, dtype=dtype,
        )
        n = A.shape[0]
        inv_cross = jax.vmap(
            lambda col: cg_solver_mod.apply_source_preconditioner(
                precond_nocache.source_chols, precond_nocache.source_masks, col,
            ),
            in_axes=1,
            out_axes=1,
        )(precond_nocache.cross)
        precond_cached = precond_nocache._replace(inv_cross=inv_cross)

        if partial_source:
            free_s = jnp.array([1, 0, 1, 1] * 3, dtype=dtype)
        else:
            free_s = jnp.ones(ns, dtype=dtype)
        free_l = jnp.array([1, 0, 1, 0, 1, 1], dtype=dtype)
        free = jnp.concatenate([free_s, free_l])

        masked_ref = build_masked_preconditioner(precond_nocache, free, use_exact_schur=True)
        masked_dyn = build_masked_preconditioner(precond_cached, free, use_exact_schur=True)
        assert masked_dyn.inv_cross is not None
        assert masked_ref.inv_cross is None

        candidates = [masked_dyn]
        if not partial_source:
            masked_static = build_masked_preconditioner(
                precond_cached, free, use_exact_schur=True, source_all_free=True,
            )
            assert masked_static.free_s is None
            candidates.append(masked_static)

        rhs = jnp.linspace(-1.5, 2.3, n, dtype=dtype)
        rhs_batch = jnp.stack([rhs, -0.7 * rhs + 0.3], axis=0)
        weights = jnp.linspace(0.5, 1.5, n, dtype=dtype)

        ref_out = apply_preconditioner(masked_ref, rhs)
        ref_diag = _equilibration_diagonal(masked_ref, n)
        ref_grad = jax.jit(jax.grad(lambda r: jnp.dot(weights, apply_preconditioner(masked_ref, r))))(rhs)

        for cand in candidates:
            # Eager, jit, and vmap parity
            np.testing.assert_allclose(apply_preconditioner(cand, rhs), ref_out, rtol=rtol, atol=atol)
            jit_out = jax.jit(lambda r: apply_preconditioner(cand, r))(rhs)
            np.testing.assert_allclose(jit_out, ref_out, rtol=rtol, atol=atol)
            vmap_out = jax.jit(jax.vmap(lambda r: apply_preconditioner(cand, r)))(rhs_batch)
            ref_vmap = jax.vmap(lambda r: apply_preconditioner(masked_ref, r))(rhs_batch)
            np.testing.assert_allclose(vmap_out, ref_vmap, rtol=rtol, atol=atol)

            # Equilibration diagonal parity
            np.testing.assert_allclose(_equilibration_diagonal(cand, n), ref_diag, rtol=rtol, atol=atol)

            # Reverse-mode AD parity (including through lax.cond)
            cand_grad = jax.jit(jax.grad(lambda r: jnp.dot(weights, apply_preconditioner(cand, r))))(rhs)
            np.testing.assert_allclose(cand_grad, ref_grad, rtol=rtol, atol=atol)


def _make_gmg_block_schur_system(n_grid: int = 6, n_lens: int = 4, dtype=jnp.float32):
    """Build an SPD joint arrowhead system with a real GMG source preconditioner."""
    rng = np.random.default_rng(13)
    ns = n_grid * n_grid
    d_2d = jnp.asarray(rng.uniform(1.0, 10.0, size=(n_grid, n_grid)), dtype=dtype)
    lam = jnp.asarray(0.2, dtype=dtype)
    span = jnp.asarray(1.2, dtype=dtype)
    hier = StaticGMGHierarchy(n_grid, "first-order")
    gmg = build_gmg_preconditioner(hier, d_2d, lam, span)

    # Assemble exact SPD source matrix B_gmg^{-1} and slightly perturbed operator A_ss
    eye_s = jnp.eye(ns, dtype=dtype)
    gmg_inv = jax.vmap(lambda e: cg_solver_mod.apply_gmg(gmg, e))(eye_s)
    gmg_inv = 0.5 * (gmg_inv + gmg_inv.T)
    B = jnp.linalg.inv(gmg_inv)
    B = 0.5 * (B + B.T)
    tridiag = 0.03 * (jnp.eye(ns, k=1, dtype=dtype) + jnp.eye(ns, k=-1, dtype=dtype))
    A_ss = B + tridiag + 0.1 * eye_s

    C = jnp.asarray(0.2 * rng.normal(size=(ns, n_lens)), dtype=dtype)
    inv_cross = jax.vmap(lambda col: cg_solver_mod.apply_gmg(gmg, col), in_axes=1, out_axes=1)(C)
    cross_curv = C.T @ inv_cross
    ml = rng.normal(size=(n_lens, n_lens))
    L_raw = jnp.asarray(ml.T @ ml + 3.0 * np.eye(n_lens), dtype=dtype)
    L = L_raw + 1.5 * cross_curv + 0.5 * jnp.eye(n_lens, dtype=dtype)

    A = jnp.block([[A_ss, C], [C.T, L]])
    S = 0.5 * ((L - cross_curv) + (L - cross_curv).T)
    schur_chol = jnp.linalg.cholesky(S)

    precond_cached = BlockSchurPreconditioner(
        source_chols=gmg,
        source_masks=None,
        cross=C,
        schur_chol=schur_chol,
        inv_cross=inv_cross,
        schur_linv=prepare_schur_factor_inverse(schur_chol),
    )
    precond_nocache = precond_cached._replace(inv_cross=None)
    return A, precond_cached, precond_nocache, ns


@pytest.mark.unit
def test_masked_block_schur_and_masked_pcg_gmg_call_counts(monkeypatch):
    """Verify exact GMG call counts for single-solve fast path, cold start, and equilibration."""
    A, precond_cached, precond_nocache, ns = _make_gmg_block_schur_system(
        n_grid=6, n_lens=4, dtype=jnp.float32,
    )
    n = A.shape[0]
    n_lens = n - ns
    op = _dense_operator(A)

    calls = [0]
    orig_apply_gmg = cg_solver_mod.apply_gmg

    def counted_apply_gmg(gmg, rhs):
        # Count per-lane invocations regardless of whether vmap unbatches or batches callbacks.
        def _count(val):
            calls[0] += int(np.asarray(val).size)

        jax.debug.callback(_count, rhs[0])
        return orig_apply_gmg(gmg, rhs)

    monkeypatch.setattr(cg_solver_mod, "apply_gmg", counted_apply_gmg)

    def run_and_count(fn, *args):
        calls[0] = 0
        out = fn(*args)
        jax.tree_util.tree_map(
            lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
            out,
        )
        if hasattr(jax, "effects_barrier"):
            jax.effects_barrier()
        return out, calls[0]

    free_all_s = jnp.concatenate([
        jnp.ones(ns, dtype=jnp.float32),
        jnp.array([1.0, 0.0, 1.0, 1.0], dtype=jnp.float32),
    ])
    free_part_s = free_all_s.at[0].set(0.0).at[5].set(0.0)
    rhs = jnp.linspace(-1.0, 2.0, n, dtype=jnp.float32)

    # (a) Direct apply_preconditioner call counts under JIT
    apply_jit = jax.jit(apply_preconditioner)
    m_dyn = build_masked_preconditioner(precond_cached, free_all_s, use_exact_schur=True)
    m_static = build_masked_preconditioner(
        precond_cached, free_all_s, use_exact_schur=True, source_all_free=True,
    )
    m_part = build_masked_preconditioner(precond_cached, free_part_s, use_exact_schur=True)
    m_nocache = build_masked_preconditioner(precond_nocache, free_all_s, use_exact_schur=True)

    _, c_dyn = run_and_count(apply_jit, m_dyn, rhs)
    _, c_static = run_and_count(apply_jit, m_static, rhs)
    _, c_part = run_and_count(apply_jit, m_part, rhs)
    _, c_nocache = run_and_count(apply_jit, m_nocache, rhs)
    assert c_dyn == 1
    assert c_static == 1
    assert c_part == 2
    assert c_nocache == 2

    # (c) _equilibration_diagonal invokes GMG 0x with inv_cross vs n_lens times without
    eq_jit = jax.jit(lambda m: _equilibration_diagonal(m, n))
    eq_cached, c_eq_cached = run_and_count(eq_jit, m_dyn)
    eq_static, c_eq_static = run_and_count(eq_jit, m_static)
    eq_nocache, c_eq_nocache = run_and_count(eq_jit, m_nocache)
    assert c_eq_cached == 0
    assert c_eq_static == 0
    assert c_eq_nocache == n_lens
    np.testing.assert_allclose(eq_cached, eq_nocache, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(eq_static, eq_nocache, rtol=1e-5, atol=1e-5)

    # (b) _masked_pcg_solve: 1x per PCG iter when free_s == 1, plus cold-start savings
    inv_sqrt = jax.lax.rsqrt(preconditioner_diagonal(precond_cached, n))
    rtol = jnp.asarray(1e-5, dtype=jnp.float32)

    @jax.jit
    def solve_warm_cached(x0_val):
        return _masked_pcg_solve(
            op, rhs, precond_cached, free_all_s, x0_val, inv_sqrt,
            max_iter=50, rtol=rtol, comp_rtol=jnp.asarray(1e-3, dtype=jnp.float32),
            source_all_free=True,
        )

    @jax.jit
    def solve_warm_nocache(x0_val):
        return _masked_pcg_solve(
            op, rhs, precond_nocache, free_all_s, x0_val, inv_sqrt,
            max_iter=50, rtol=rtol, comp_rtol=jnp.asarray(1e-3, dtype=jnp.float32),
            source_all_free=True,
        )

    @jax.jit
    def solve_cold_none():
        return _masked_pcg_solve(
            op, rhs, precond_cached, free_all_s, None, inv_sqrt,
            max_iter=50, rtol=rtol, comp_rtol=jnp.asarray(1e-3, dtype=jnp.float32),
            source_all_free=True,
        )

    warm_x0 = jnp.ones(n, dtype=jnp.float32) * 0.1
    zero_x0 = jnp.zeros(n, dtype=jnp.float32)

    (x_wc, k_wc, conv_wc, _, mv_wc, pr_wc), c_wc = run_and_count(solve_warm_cached, warm_x0)
    (x_wn, k_wn, conv_wn, _, _, pr_wn), c_wn = run_and_count(solve_warm_nocache, warm_x0)
    (x_cz, k_cz, conv_cz, _, mv_cz, pr_cz), c_cz = run_and_count(solve_warm_cached, zero_x0)
    (x_cn, k_cn, conv_cn, _, mv_cn, pr_cn), c_cn = run_and_count(solve_cold_none)

    assert bool(conv_wc) and bool(conv_wn) and bool(conv_cz) and bool(conv_cn)
    assert int(k_wc) >= 1 and int(k_cz) >= 1
    # Warm start: 1 GMG call per preconditioner application (k + 2), vs 2x without inv_cross
    assert int(pr_wc) == int(k_wc) + 2
    assert int(mv_wc) == int(k_wc) + 1
    assert c_wc == int(pr_wc)
    assert c_wn == 2 * int(pr_wn)
    # Cold start (both runtime zero x0 and static x0=None): skips z_b solve & Ax0 matvec
    assert int(pr_cz) == int(k_cz) + 1
    assert int(mv_cz) == int(k_cz)
    assert c_cz == int(k_cz) + 1
    assert int(pr_cn) == int(k_cn) + 1
    assert int(mv_cn) == int(k_cn)
    assert c_cn == int(k_cn) + 1
    np.testing.assert_allclose(x_wc, x_wn, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(x_cz, x_cn, rtol=1e-6, atol=1e-6)

    # Batched vmap with source_all_free=True also uses 1x GMG per vectorized iter (vs 2x without inv_cross)
    rhs_batch = jnp.stack([rhs, 1.5 * rhs, 0.5 * rhs + 0.2], axis=0)
    batch_size = rhs_batch.shape[0]
    vmap_solve = jax.jit(jax.vmap(
        lambda b_i: _masked_pcg_solve(
            op, b_i, precond_cached, free_all_s, None, inv_sqrt,
            max_iter=50, rtol=rtol, source_all_free=True,
        )
    ))
    vmap_solve_nocache = jax.jit(jax.vmap(
        lambda b_i: _masked_pcg_solve(
            op, b_i, precond_nocache, free_all_s, None, inv_sqrt,
            max_iter=50, rtol=rtol, source_all_free=True,
        )
    ))
    (_, _, conv_v, _, _, pr_v), c_v = run_and_count(vmap_solve, rhs_batch)
    (_, _, conv_vn, _, _, pr_vn), c_vn = run_and_count(vmap_solve_nocache, rhs_batch)
    assert bool(jnp.all(conv_v)) and bool(jnp.all(conv_vn))
    assert c_v == batch_size * int(jnp.max(pr_v))
    assert c_vn == 2 * batch_size * int(jnp.max(pr_vn))

    # End-to-end Schur-APG Stage 1 short-circuit (strictly positive interior solution):
    # Stage 0 invokes GMG 1x + Stage 1 invokes GMG info.n_precond times (1x per PCG iter).
    x_pos = jnp.concatenate([
        jnp.linspace(0.5, 2.0, ns, dtype=jnp.float32),
        jnp.array([1.2, 0.0, 0.8, 1.5], dtype=jnp.float32),
    ])
    dual_pos = jnp.where(x_pos == 0.0, 2.0, 0.0)
    b_pos = A @ x_pos - dual_pos
    try:
        (sol_pos, info_pos), c_pos = run_and_count(
            schur_apg_nnls_solve, op, b_pos, precond_cached, None, 200, 1e-3,
        )
        assert bool(info_pos.converged) and not bool(info_pos.failed)
        assert c_pos == 1 + int(info_pos.n_precond)
        np.testing.assert_allclose(sol_pos, x_pos, rtol=5e-3, atol=5e-3)

        # Verify implicit-grad backward pass with GMG + inv_cross (x0=None cold start)
        cot = jnp.linspace(-0.5, 1.0, n, dtype=jnp.float32)

        def loss_gmg(rhs_in):
            x_out, _ = schur_apg_nnls_solve_with_implicit_grad(
                op, rhs_in, precond_cached, max_iter=200, rtol=1e-5, backward_pcg_rtol=1e-6,
            )
            return jnp.dot(cot, x_out)

        g_actual = jax.jit(jax.grad(loss_gmg))(b_pos)
        free_idx = jnp.where(x_pos > 0.0)[0]
        g_expected = jnp.zeros(n, dtype=jnp.float32).at[free_idx].set(
            jnp.linalg.solve(A[free_idx][:, free_idx], cot[free_idx])
        )
        assert bool(jnp.all(jnp.isfinite(g_actual)))
        np.testing.assert_allclose(g_actual, g_expected, rtol=5e-3, atol=5e-4)
    finally:
        schur_apg_nnls_solve.clear_cache()


@pytest.mark.unit
def test_cg_solver_exports_and_source_block_diag_preconditioner():
    """Verify public exports and unified SourceBlockDiagPreconditioner dispatch."""
    assert "prepare_schur_factor_inverse" in cg_solver_mod.__all__
    assert "SourceBlockDiagPreconditioner" in cg_solver_mod.__all__

    # Stacked blocks
    c0 = jnp.array([[2.0, 0.0], [0.3, 1.5]], dtype=jnp.float32)
    c1 = jnp.array([[1.2, 0.0], [-0.2, 1.7]], dtype=jnp.float32)
    chols_stacked = jnp.stack([c0, c1], axis=0)
    masks_stacked = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    rhs = jnp.array([0.4, -0.8, 1.1, 0.2], dtype=jnp.float32)

    sbd_stacked = SourceBlockDiagPreconditioner(chols_stacked, masks_stacked)
    legacy_stacked = (chols_stacked, masks_stacked)
    np.testing.assert_allclose(
        apply_preconditioner(sbd_stacked, rhs),
        apply_preconditioner(legacy_stacked, rhs),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        preconditioner_diagonal(sbd_stacked, 4),
        preconditioner_diagonal(legacy_stacked, 4),
        rtol=1e-6,
        atol=1e-6,
    )

    # Ragged blocks
    chols_ragged = [c0, jnp.array([[1.4]], dtype=jnp.float32)]
    masks_ragged = [jnp.array([0, 1], dtype=jnp.int32), jnp.array([2], dtype=jnp.int32)]
    rhs_rag = rhs[:3]
    sbd_ragged = SourceBlockDiagPreconditioner(chols_ragged, masks_ragged)
    legacy_ragged = (chols_ragged, masks_ragged)
    np.testing.assert_allclose(
        apply_preconditioner(sbd_ragged, rhs_rag),
        apply_preconditioner(legacy_ragged, rhs_rag),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        preconditioner_diagonal(sbd_ragged, 3),
        preconditioner_diagonal(legacy_ragged, 3),
        rtol=1e-6,
        atol=1e-6,
    )

    # BlockSchurPreconditioner accepts SourceBlockDiagPreconditioner via source_masks=None
    cross = jnp.array([[0.1], [-0.05], [0.02], [0.04]], dtype=jnp.float32)
    schur_chol = jnp.array([[1.5]], dtype=jnp.float32)
    bs_legacy = BlockSchurPreconditioner(chols_stacked, masks_stacked, cross, schur_chol)
    bs_wrapped = BlockSchurPreconditioner(sbd_stacked, None, cross, schur_chol)
    rhs5 = jnp.array([0.4, -0.8, 1.1, 0.2, -0.5], dtype=jnp.float32)
    np.testing.assert_allclose(
        apply_preconditioner(bs_wrapped, rhs5),
        apply_preconditioner(bs_legacy, rhs5),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        preconditioner_diagonal(bs_wrapped, 5),
        preconditioner_diagonal(bs_legacy, 5),
        rtol=1e-6,
        atol=1e-6,
    )


# ------------------------------------------------------------------
# Schur-APG solver & implicit-gradient unit tests
# ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("constrained", [False, True])
def test_schur_apg_solution_vjp_matches_dense_free_set(constrained):
    matrix = jnp.array([[4.0, 0.4, 0.2], [0.4, 2.5, 0.3], [0.2, 0.3, 1.5]])
    solution = jnp.array([0.5, 0.0 if constrained else 0.4, 0.8])
    dual = jnp.array([0.0, 0.3 if constrained else 0.0, 0.0])
    rhs = matrix @ solution - dual
    free = jnp.array([0, 2] if constrained else [0, 1, 2])
    cotangent = jnp.array([0.7, -0.3, 1.1])

    def loss(theta, iterative):
        a = matrix + theta[0] * jnp.eye(3)
        b = rhs + theta[1] * jnp.array([0.2, -0.3, 0.4])
        if iterative:
            x, _ = schur_apg_nnls_solve_with_implicit_grad(
                _dense_operator(a),
                b,
                jnp.linalg.cholesky(a),
                max_iter=300,
                rtol=1e-6,
            )
        else:
            x = jnp.zeros(3).at[free].set(jnp.linalg.solve(a[free][:, free], b[free]))
        return cotangent @ x

    x, info = schur_apg_nnls_solve_with_implicit_grad(
        _dense_operator(matrix),
        rhs,
        jnp.linalg.cholesky(matrix),
        max_iter=300,
        rtol=1e-6,
    )
    assert isinstance(info, SchurAPGInfo)
    assert info.converged and not info.failed
    np.testing.assert_allclose(x, solution, rtol=2e-5, atol=2e-6)
    points = jnp.array([[0.0, 0.0], [0.01, 0.01]])
    actual = jax.jit(jax.vmap(jax.grad(lambda t: loss(t, True))))(points)
    expected = jax.vmap(jax.grad(lambda t: loss(t, False)))(points)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.unit
def test_schur_apg_collinear_block_schur_auto_polish():
    """Verify Schur-APG on a collinear BlockSchur system under rtol=1e-4 auto-polish."""
    A, precond, _ = _make_block_schur_system(
        collinear_lens=True, cross_scale=0.35, dtype=jnp.float32
    )
    x_true = jnp.concatenate([
        jnp.array([0.5, 0.0, 0.8, 0.0, 1.2, 0.4, 0.0, 0.3, 0.9, 0.0, 0.2, 0.6], dtype=jnp.float32),
        jnp.array([0.0, 2.5, 0.0, 1.8, 0.0, 0.9], dtype=jnp.float32),
    ])
    dual = jnp.where(x_true == 0.0, 0.5, 0.0)
    b = A @ x_true - dual

    x_sol, info = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        precond,
        max_iter=400,
        rtol=1e-4,
        diag_gap_tol=1e-4,
    )
    assert info.converged and not info.failed
    assert jnp.all(x_sol >= 0.0)
    np.testing.assert_allclose(x_sol, x_true, rtol=2e-3, atol=2e-3)


@pytest.mark.unit
def test_schur_apg_damped_schur_refresh_updates_lens_active_set_non_polish():
    """Verify Stage-1b hysteresis lens refresh actually triggers with polish=False."""
    A, precond, ns = _make_block_schur_system(
        collinear_lens=False, cross_scale=0.35, dtype=jnp.float32
    )
    # Construct a system where non-redundant lens bases 1 and 3 are truly active,
    # while a biased/damped preconditioner makes Stage 0 omit them (free0 == 0).
    x_true = jnp.concatenate([
        jnp.array([4.0, 3.0, 5.0, 2.0, 6.0, 4.0, 3.0, 5.0, 4.0, 3.0, 5.0, 2.0], dtype=jnp.float32),
        jnp.array([0.0, 3.0, 0.0, 2.5, 0.0, 1.0], dtype=jnp.float32),
    ])
    dual = jnp.where(x_true == 0.0, 1.0, 0.0)
    b = A @ x_true - dual

    # Bias preconditioner cross columns 1 and 3 so Stage 0's Schur RHS is negative
    # on those two truly active lens bases (simulating strong spectral damping).
    cross_bias = jnp.zeros_like(precond.cross).at[:, 1].set(500.0).at[:, 3].set(500.0)
    damped_precond = BlockSchurPreconditioner(
        source_chols=precond.source_chols,
        source_masks=precond.source_masks,
        cross=cross_bias,
        schur_chol=precond.schur_chol,
    )
    free0, _ = _schur_initial_lens_free_qr(damped_precond, b)
    assert float(free0[ns + 1]) == 0.0 and float(free0[ns + 3]) == 0.0

    # With polish=False and minimal Stage 2 budget (max_iter=2), Stage 1b must repair the lens mask!
    x_ref, info_ref = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        damped_precond,
        max_iter=2,
        rtol=2e-2,
        polish=False,
        lens_refresh_rounds=8,
    )
    x_noref, info_noref = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        damped_precond,
        max_iter=2,
        rtol=2e-2,
        polish=False,
        lens_refresh_rounds=0,
    )
    assert int(info_ref.n_precond) > int(info_noref.n_precond)
    assert info_ref.converged and not info_ref.failed
    assert not info_noref.converged
    assert float(x_ref[ns + 1]) > 2.0 and float(x_ref[ns + 3]) > 1.5
    err_ref = float(jnp.linalg.norm(x_ref - x_true))
    err_noref = float(jnp.linalg.norm(x_noref - x_true))
    assert err_ref < 0.1 * err_noref


@pytest.mark.unit
def test_schur_apg_large_amplitude_does_not_mask_small_component_kkt():
    """P1 regression: a 1e6 component must not mask positive-gradient KKT violations on x_i=1."""
    A = jnp.diag(jnp.array([1.0, 2000.0, 1.0], dtype=jnp.float32))
    b = jnp.array([1e6, -1.0, 0.0], dtype=jnp.float32)
    P = jnp.diag(jnp.sqrt(jnp.diag(A)))
    bad_x0 = jnp.array([1e6, 1.0, 0.0], dtype=jnp.float32)

    # At max_iter=0, bad_x0=[1e6, 1, 0] has g[1]=2001 on strictly positive x[1]=1 -> must NOT pass!
    x_bad, info_bad = schur_apg_nnls_solve(
        _dense_operator(A), b, P, x0=bad_x0, max_iter=0, rtol=1e-2
    )
    assert not info_bad.converged
    assert float(info_bad.convergence_metric) > 0.5
    np.testing.assert_array_equal(x_bad, bad_x0)

    # Full solve from bad_x0 must converge to [1e6, 0, 0] with accurate KKT metric & kkt_violation
    x_sol, info_sol = schur_apg_nnls_solve_with_implicit_grad(
        _dense_operator(A), b, P, x0=bad_x0, max_iter=200, rtol=1e-4
    )
    assert info_sol.converged and not info_sol.failed
    np.testing.assert_allclose(x_sol, jnp.array([1e6, 0.0, 0.0], dtype=jnp.float32), rtol=1e-5, atol=1e-5)
    assert float(info_sol.kkt_violation) < 1e-4


@pytest.mark.unit
def test_schur_apg_polish_enforces_diag_gap_tol():
    """P2 regression: polish mode must enforce diag_gap_tol for triggering, stopping, and converged."""
    A = jnp.diag(jnp.array([1.0, 1.00002], dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32))
    b = jnp.array([1.0, 1.0], dtype=A.dtype)
    P = jnp.eye(2, dtype=A.dtype)
    inv_sqrt = jnp.ones(2, dtype=A.dtype)
    gap_tol = 1e-12

    # Normal polish must drive the actual diagonal energy gap <= diag_gap_tol
    x_sol, info = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        P,
        max_iter=200,
        rtol=1e-4,
        polish=True,
        diag_gap_tol=gap_tol,
    )
    actual_gap = float(_diag_energy_gap(x_sol, A @ x_sol, b, inv_sqrt))
    assert info.converged and not info.failed
    assert actual_gap <= gap_tol

    # If polish is starved (polish_max_rounds=0) and Stage 1/2 stop at KKT ~ 1e-4 (gap ~ 1e-10 > 1e-12),
    # final converged MUST be False rather than silently dropping diag_gap_tol!
    x_starved, info_starved = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        P,
        x0=jnp.array([1.0, 1.0], dtype=A.dtype),
        max_iter=1,
        stage1_max_iter=0,
        rtol=1e-4,
        polish=True,
        polish_max_rounds=0,
        diag_gap_tol=gap_tol,
    )
    starved_gap = float(_diag_energy_gap(x_starved, A @ x_starved, b, inv_sqrt))
    assert starved_gap > gap_tol
    assert not info_starved.converged


@pytest.mark.unit
def test_schur_apg_polish_prefers_converged_candidate_under_tiny_gap_tol():
    """P2 regression: polish must never discard a converging candidate when diag_gap_tol < eps."""
    A = jnp.array([[1.0, -0.3], [-0.3, 1.0]], dtype=jnp.float32)
    x0 = jnp.array([10.0, 3.0], dtype=jnp.float32)
    b = A @ x0 + jnp.array([8e-6, 0.0], dtype=jnp.float32)
    P = jnp.eye(2, dtype=jnp.float32)
    inv_sqrt = jnp.ones(2, dtype=jnp.float32)
    gap_tol = 4e-12

    x_sol, info = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        P,
        x0=x0,
        max_iter=100,
        rtol=1e-4,
        polish=True,
        diag_gap_tol=gap_tol,
    )
    actual_gap = float(_diag_energy_gap(x_sol, A @ x_sol, b, inv_sqrt))
    assert info.converged and not info.failed
    assert actual_gap <= gap_tol


@pytest.mark.unit
def test_schur_apg_polish_releases_kkt_violating_lens_among_multiple_clamped():
    """P2 regression: KKT lens release must not be masked by a non-violating higher-dviol lens."""
    A = jnp.diag(jnp.array([1.0, 1.0, 10000.0], dtype=jnp.float32))
    b = jnp.array([1.0, 3e-5, 1e-3], dtype=jnp.float32)
    # Cross term forces Stage 0 to clamp both lens coefficients initially.
    precond = BlockSchurPreconditioner(
        source_chols=jnp.ones((1, 1, 1), dtype=jnp.float32),
        source_masks=jnp.zeros((1, 1), dtype=jnp.int32),
        cross=jnp.array([[1.0, 1.0]], dtype=jnp.float32),
        schur_chol=jnp.diag(jnp.array([1.0, 100.0], dtype=jnp.float32)),
    )
    free0, _ = _schur_initial_lens_free_qr(precond, b)
    assert float(free0[1]) == 0.0 and float(free0[2]) == 0.0

    # Lens idx 1 has larger dviol (3e-5) with dcomp <= 0.5*rtol, while idx 2 has
    # smaller dviol (1e-5) but dcomp = 1e-3 > rtol. Polish must still release idx 2.
    x_sol, info = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        precond,
        max_iter=100,
        rtol=1e-4,
        polish=True,
    )
    assert info.converged and not info.failed
    assert float(info.convergence_metric) <= 1e-4
    assert float(x_sol[2]) > 0.0


@pytest.mark.unit
def test_schur_apg_polish_releases_stagnated_lens_when_total_gap_exceeds_tol():
    """P2 regression: when total gap > tol and active set stagnates, release remaining lens."""
    A = jnp.eye(2, dtype=jnp.float32)
    b = jnp.array([10.0, 4e-7], dtype=jnp.float32)
    x0 = jnp.array([10.0 - 1e-6, 0.0], dtype=jnp.float32)
    # Exact unit diagonal diag(P) = [1, 1] since 0.5^2 + 0.75 = 1.0, while rhs_schur < 0 clamps lens.
    precond = BlockSchurPreconditioner(
        source_chols=jnp.ones((1, 1, 1), dtype=jnp.float32),
        source_masks=jnp.zeros((1, 1), dtype=jnp.int32),
        cross=jnp.array([[0.5]], dtype=jnp.float32),
        schur_chol=jnp.array([[float(np.sqrt(0.75))]], dtype=jnp.float32),
    )
    free0, _ = _schur_initial_lens_free_qr(precond, b)
    assert float(free0[1]) == 0.0

    gap_tol = 5e-13
    x_sol, info = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        precond,
        x0=x0,
        max_iter=100,
        rtol=1e-4,
        polish=True,
        diag_gap_tol=gap_tol,
    )
    actual_gap = float(_diag_energy_gap(x_sol, A @ x_sol, b, jnp.ones(2, dtype=jnp.float32)))
    assert info.converged and not info.failed
    assert actual_gap <= gap_tol


@pytest.mark.unit
def test_schur_apg_polish_releases_inactive_lens_when_only_diag_gap_exceeded():
    """P2 regression: polish must release an inactive lens basis when only diag_gap_tol is violated."""
    A = jnp.eye(2, dtype=jnp.float32)
    b = jnp.array([1.0, 1e-5], dtype=jnp.float32)
    # Cross term makes Stage 0 compute rhs_schur = 1e-5 - 1.0 < 0, clamping lens index 0 initially.
    precond = BlockSchurPreconditioner(
        source_chols=jnp.ones((1, 1, 1), dtype=jnp.float32),
        source_masks=jnp.zeros((1, 1), dtype=jnp.int32),
        cross=jnp.ones((1, 1), dtype=jnp.float32),
        schur_chol=jnp.ones((1, 1), dtype=jnp.float32),
    )
    free0, _ = _schur_initial_lens_free_qr(precond, b)
    assert float(free0[1]) == 0.0

    # rtol=1e-4 triggers auto-polish; dcomp=1e-5 < 0.5*rtol, yet 0.5*(1e-5)^2 = 5e-11 > 1e-12.
    x_sol, info = schur_apg_nnls_solve(
        _dense_operator(A),
        b,
        precond,
        max_iter=200,
        rtol=1e-4,
        diag_gap_tol=1e-12,
    )
    assert info.converged and not info.failed
    np.testing.assert_allclose(x_sol, b, rtol=1e-4, atol=1e-7)


@pytest.mark.unit
def test_schur_apg_collinear_block_schur_vjp_float64():
    """Verify exact implicit differentiation on a collinear BlockSchur system in float64."""
    with jax.experimental.enable_x64():
        A, precond, _ = _make_block_schur_system(
            collinear_lens=True, cross_scale=1.0, dtype=jnp.float64
        )
        n = A.shape[0]
        x_true = jnp.concatenate([
            jnp.array([0.5, 0.0, 0.8, 0.0, 1.2, 0.4, 0.0, 0.3, 0.9, 0.0, 0.2, 0.6], dtype=jnp.float64),
            jnp.array([0.0, 2.5, 0.0, 1.8, 0.0, 0.9], dtype=jnp.float64),
        ])
        dual = jnp.where(x_true == 0.0, 0.8, 0.0)
        b = A @ x_true - dual
        free_idx = jnp.where(x_true > 0.0)[0]
        cotangent = jnp.linspace(-1.0, 1.5, n, dtype=jnp.float64)

        def loss(theta, iterative, comp_rel_tol=1e-8):
            a = A + theta[0] * jnp.eye(n, dtype=jnp.float64)
            rhs = b + theta[1] * jnp.linspace(0.1, 0.5, n, dtype=jnp.float64)
            if iterative:
                x, _ = schur_apg_nnls_solve_with_implicit_grad(
                    _dense_operator(a),
                    rhs,
                    precond,
                    max_iter=600,
                    rtol=1e-10,
                    comp_rel_tol=comp_rel_tol,
                    backward_pcg_rtol=1e-10,
                )
            else:
                x = jnp.zeros(n, dtype=jnp.float64).at[free_idx].set(
                    jnp.linalg.solve(a[free_idx][:, free_idx], rhs[free_idx])
                )
            return cotangent @ x

        x, info = schur_apg_nnls_solve_with_implicit_grad(
            _dense_operator(A),
            b,
            precond,
            max_iter=600,
            rtol=1e-10,
            comp_rel_tol=1e-8,
            backward_pcg_rtol=1e-10,
        )
        assert info.converged and not info.failed
        assert float(info.kkt_violation) < 1e-8
        assert float(info.min_active_residual) > 0.5
        np.testing.assert_allclose(x, x_true, rtol=1e-8, atol=1e-9)

        # Default 1e-4 relative margin rejects dual=0.8 on bright collinear lens bases
        g_strict_rej = jax.jit(jax.grad(lambda t: loss(t, True, 1e-4)))(
            jnp.zeros(2, dtype=jnp.float64)
        )
        assert jnp.all(jnp.isnan(g_strict_rej))

        # Matched 1e-8 margin resolves the exact fixed-active-set VJP
        g_actual = jax.jit(jax.grad(lambda t: loss(t, True, 1e-8)))(
            jnp.zeros(2, dtype=jnp.float64)
        )
        g_expected = jax.grad(lambda t: loss(t, False))(jnp.zeros(2, dtype=jnp.float64))
        np.testing.assert_allclose(g_actual, g_expected, rtol=1e-7, atol=1e-8)


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["forward", "backward", "degenerate", "kkt"])
def test_schur_apg_invalid_gradients_preserve_raw_forward(failure):
    matrix = jnp.array([[2.0, 0.2], [0.2, 1.0]])
    rhs = jnp.zeros(2) if failure == "degenerate" else jnp.array([1.0, 0.5])
    budget = 0 if failure in ("forward", "kkt") else 200
    initial = jnp.array([0.47, 0.4]) if failure == "kkt" else None
    rtol = 1.0 if failure == "kkt" else 1e-5

    def solve(theta):
        return schur_apg_nnls_solve_with_implicit_grad(
            _dense_operator(matrix),
            rhs + theta,
            jnp.eye(2),
            x0=initial,
            max_iter=budget,
            rtol=rtol,
            backward_pcg_max_iter=0 if failure == "backward" else 100,
        )

    x, info = solve(0.0)
    raw_x, raw_info = schur_apg_nnls_solve(
        _dense_operator(matrix),
        rhs,
        jnp.eye(2),
        x0=initial,
        max_iter=budget,
        rtol=rtol,
    )
    np.testing.assert_array_equal(x, raw_x)
    assert info.converged == raw_info.converged
    assert info.failed == raw_info.failed
    if failure in ("degenerate", "kkt"):
        assert info.converged
    assert jnp.all(jnp.isnan(jax.jit(jax.jacrev(lambda t: solve(t)[0]))(0.0)))


@pytest.mark.unit
def test_schur_apg_detaches_external_warm_start():
    matrix = jnp.array([[2.0, 0.3], [0.3, 1.0]])
    rhs = jnp.array([0.7, -0.3])

    def loss(theta):
        op = _dense_operator(matrix + theta * jnp.eye(2))
        warm, _ = pcg_solve(op, rhs, jnp.eye(2))
        x, _ = schur_apg_nnls_solve_with_implicit_grad(
            op, rhs, jnp.eye(2), x0=warm, max_iter=200, rtol=1e-6
        )
        return x.sum()

    np.testing.assert_allclose(jax.jit(jax.grad(loss))(0.0), -0.175, atol=2e-6)


# ------------------------------------------------------------------
# PixelizedImageProbModelOperator integration tests
# ------------------------------------------------------------------


def _build_joint_operator_fixture(
    *,
    mge: bool = False,
    evidence_logdet: str = "block",
    schur_apg_rtol: float = 1e-5,
    dtype=None,
):
    sie = SIE(theta_E=0.12, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
    sie.theta_E.to_dynamic()
    lam = ParamU("log_lambda_reg", 0.0)
    lam.to_dynamic()
    source = PixelizedSourceModel(
        n=5,
        log_lambda_reg=lam,
        regularization_type="first-order",
        interpolation="bilinear",
    )
    if mge:
        lens_light = []
        for i, sigma in enumerate((0.12, 0.25, 0.5, 0.9)):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_{i}", sigma),
                center_x=ParamU(f"cx_{i}", 0.01),
                center_y=ParamU(f"cy_{i}", 0.0),
                e1=ParamU(f"e1_{i}", 0.05),
                e2=ParamU(f"e2_{i}", 0.0),
                flux=ParamU(f"flux_{i}", 1.0),
            )
            for p in (g.sigma, g.center_x, g.center_y, g.e1, g.e2, g.flux):
                p.to_static()
            lens_light.append(g)
        true_lens = jnp.array([0.0, 0.4, 0.0, 0.8])
    else:
        lens = SersicEllipse(
            R_sersic=0.5, n_sersic=1.0, Ie=1.0,
            e1=0.0, e2=0.0, center_x=0.02, center_y=0.0,
        )
        lens.Ie.to_static(1.0)
        lens.center_x.to_dynamic()
        lens_light = [lens]
        true_lens = jnp.array([0.5])

    phys = PhysicalModel(lens_mass=[sie], source_light=[source], lens_light=lens_light)
    psf = jnp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    config = SimulatorConfig(dpix=0.08, npix=10, nsub=1, psf_kernel=psf)
    sim = PixelizedLensSimulator(phys, config)
    source_pixels = jnp.maximum(jnp.linspace(-0.4, 1.0, 25), 0.0)
    mock = sim.simulate(source_pixels, lens_light_amplitudes=true_lens)
    noise = jnp.full_like(mock, 0.05)
    bbox = (-0.3, 0.3, -0.3, 0.3)

    op_model = PixelizedImageProbModelOperator(
        mock,
        noise,
        psf,
        0.08,
        phys,
        solver_type="schur_apg",
        fixed_source_bbox=bbox,
        evidence_logdet=evidence_logdet,
        schur_apg_rtol=schur_apg_rtol,
    )
    dense_model = PixelizedImageProbModel(
        mock,
        noise,
        psf,
        0.08,
        phys,
        solver_type="nnls",
        fixed_source_bbox=bbox,
    )
    return op_model, dense_model


@pytest.mark.integration
@pytest.mark.parametrize("mge", [False, True])
def test_operator_schur_apg_matches_dense_nnls_and_skips_external_pcg(monkeypatch, mge):
    """Joint Schur-APG matches dense NNLS without calling external unconstrained pcg_solve."""
    import TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator as op_mod

    op_model, dense_model = _build_joint_operator_fixture(mge=mge, schur_apg_rtol=1e-5)

    def unexpected_pcg(*args, **kwargs):
        raise AssertionError("schur_apg must not run external unconstrained pcg_solve warm-start")

    monkeypatch.setattr(op_mod, "pcg_solve", unexpected_pcg)

    theta = op_model.get_values()
    res = op_model.evaluate(theta)
    assert isinstance(res.solver_info, SchurAPGInfo)
    assert res.solver_info.converged and not res.solver_info.failed
    assert float(res.solver_info.kkt_violation) < 1e-5
    assert jnp.all(res.source_pixels >= 0.0)
    assert jnp.all(res.lens_amplitudes >= 0.0)

    if not mge:
        dense_img, dense_src, dense_lens = dense_model.forward_model(theta, return_components=True)
        np.testing.assert_allclose(res.model_image, dense_img, rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(res.source_pixels, dense_src, rtol=5e-3, atol=5e-3)
        np.testing.assert_allclose(res.lens_amplitudes, dense_lens, rtol=5e-3, atol=5e-3)
    else:
        monkeypatch.undo()
        pnpg_model = PixelizedImageProbModelOperator(
            op_model.image_data,
            op_model.noise_map,
            jnp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
            0.08,
            op_model.phys_model,
            solver_type="pnpg",
            fixed_source_bbox=(-0.3, 0.3, -0.3, 0.3),
            evidence_logdet="block",
            pnpg_max_iter=3000,
            pnpg_rtol=1e-5,
        )
        ref = pnpg_model.evaluate(theta)
        assert ref.solver_info.converged
        np.testing.assert_allclose(res.model_image, ref.model_image, rtol=5e-4, atol=5e-4)
        np.testing.assert_allclose(res.source_pixels, ref.source_pixels, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(res.lens_amplitudes, ref.lens_amplitudes, rtol=1e-3, atol=1e-3)


@pytest.mark.integration
def test_operator_schur_apg_vmap_and_implicit_jacobian_float64():
    """Verify batched vmap evaluation and finite-difference-checked implicit Jacobian."""
    with jax.experimental.enable_x64():
        op_model, _ = _build_joint_operator_fixture(
            mge=False, evidence_logdet="block", schur_apg_rtol=1e-10
        )
        op_model.pcg_rtol = 1e-12
        theta = jnp.asarray(op_model.get_values(), dtype=jnp.float64)
        weights = jnp.linspace(0.5, 1.5, 25, dtype=jnp.float64)

        def outputs(params):
            res = op_model.evaluate(params)
            return jnp.stack([weights @ res.source_pixels, res.log_evidence, res.lens_amplitudes[0]])

        center = op_model.evaluate(theta)
        assert center.solver_info.converged
        assert float(center.solver_info.kkt_violation) < 1e-8

        actual = jax.jit(jax.jacrev(outputs))(theta)
        step = 1e-5
        cols = []
        for i in range(theta.size):
            delta = jnp.zeros_like(theta).at[i].set(step)
            cols.append((outputs(theta + delta) - outputs(theta - delta)) / (2.0 * step))
        expected = jnp.stack(cols, axis=1)
        assert jnp.all(jnp.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)

        # Batched vmap matches single-point calls
        points = jnp.stack([theta, theta + jnp.array([1e-3, 0.2, 1e-3], dtype=jnp.float64)])
        batched = jax.jit(jax.vmap(op_model.evaluate))(points)
        single_0 = op_model.evaluate(points[0])
        single_1 = op_model.evaluate(points[1])
        assert jnp.all(batched.solver_info.converged)
        np.testing.assert_allclose(batched.log_evidence[0], single_0.log_evidence, rtol=1e-10)
        np.testing.assert_allclose(batched.log_evidence[1], single_1.log_evidence, rtol=1e-10)


@pytest.mark.integration
def test_operator_schur_apg_failure_contract_and_validation():
    op_model, _ = _build_joint_operator_fixture(mge=False, schur_apg_rtol=2e-2)
    theta = op_model.get_values()
    op_model.schur_apg_max_iter = 0
    op_model.schur_apg_rtol = 0.0
    res = op_model.evaluate(theta)
    assert not res.solver_info.converged
    assert float(res.log_evidence) == -1e10
    np.testing.assert_array_equal(res.source_pixels, 0.0)
    np.testing.assert_array_equal(res.model_image, 0.0)
    grad = jax.jit(jax.grad(op_model))(theta)
    assert jnp.all(jnp.isnan(grad))

    # Constructor validation checks
    with pytest.raises(ValueError, match="schur_apg_polish"):
        PixelizedImageProbModelOperator(
            op_model.image_data,
            op_model.noise_map,
            jnp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
            0.08,
            op_model.phys_model,
            solver_type="schur_apg",
            schur_apg_polish="yes",
        )
    with pytest.raises(ValueError, match="schur_apg_diag_gap_tol"):
        PixelizedImageProbModelOperator(
            op_model.image_data,
            op_model.noise_map,
            jnp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
            0.08,
            op_model.phys_model,
            solver_type="schur_apg",
            schur_apg_diag_gap_tol=-1.0,
        )
