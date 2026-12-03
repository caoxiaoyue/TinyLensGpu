"""Focused tests for evidence-floor pruning, SLQ prior lazy/dtype caching, and chunk defaults."""

from __future__ import annotations

from types import SimpleNamespace

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference.build_likelihood import (
    default_vectorized_chunk_size,
    make_likelihood,
)
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage import _slq_logdet as slq_logdet
from TinyLensGpu.ObservationModel.LensImage._evidence_floor import (
    compute_coarse_evidence_bound,
    validate_evidence_floor_value,
)
from TinyLensGpu.ObservationModel.LensImage._slq_logdet import (
    ProbingSLQLogdet,
    SecondOrderPriorState,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel


class _Translation(ck.Module):
    def __init__(self, shift_x, shift_y):
        super().__init__()
        self.shift_x = shift_x
        self.shift_y = shift_y

    @ck.forward
    def deriv(self, x, y):
        return jnp.full_like(x, self.shift_x.value), jnp.full_like(y, self.shift_y)


def _fixture():
    image = np.linspace(0.3, 2.0, 16).reshape(4, 4)
    noise = np.linspace(0.1, 0.2, 16).reshape(4, 4)
    reference = np.array(
        [
            [1e6, 2.0, 1.0, 0.0],
            [0.2, -4.0, 8.0, 0.5],
            [5.0, 4.0, 3.0, 0.1],
            [0.3, 1.0, 0.5, 2.0],
        ]
    )
    mask = np.zeros(image.shape, dtype=bool)
    mask[0, 0] = mask[1, 2] = True
    psf = np.array([[0.0, 0.1, 0.0], [0.05, 0.6, 0.2], [0.0, 0.05, 0.0]])
    return image, noise, reference, mask, psf


def _build_second_order_operator(
    *,
    n: int = 7,
    dynamic_mass: bool = False,
    solver_type: str = "pcg",
    adaptive_rho: float = 0.0,
    with_position: bool = False,
    image_dtype=np.float32,
    noise_dtype=np.float32,
    psf_dtype=np.float32,
    bbox_dtype=np.float32,
    dpix=0.2,
    slq_probing_stride: int = 2,
    slq_lanczos_steps: int = 4,
):
    image, noise, reference, mask, psf = _fixture()
    bbox = tuple(bbox_dtype(v) for v in (-0.49, 0.49, -0.49, 0.49))
    log_lam = ParamU("log_lambda_reg", bbox_dtype(-4.0))
    log_lam.to_dynamic()
    source = PixelizedSourceModel(
        n=n,
        log_lambda_reg=log_lam,
        regularization_type="second-order",
        adaptive_reg_rho=adaptive_rho,
    )
    shift_x = ParamU("shift_x", bbox_dtype(0.05))
    if dynamic_mass:
        shift_x.to_dynamic()
    phys = PhysicalModel(
        lens_mass=[_Translation(shift_x, bbox_dtype(-0.06))],
        source_light=[source],
    )
    pos_cfg = (
        dict(
            positions=[[-0.2, 0.0], [0.2, 0.0]],
            threshold_arcsec=0.05,
            min_log_like=-1.0e7,
        )
        if with_position
        else None
    )
    adapt_kw = {"adapt_image": reference.astype(image_dtype)} if adaptive_rho > 0.0 else {}
    return PixelizedImageProbModelOperator(
        image.astype(image_dtype),
        noise.astype(noise_dtype),
        psf.astype(psf_dtype),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        solver_type=solver_type,
        evidence_logdet="slq",
        slq_probing_stride=slq_probing_stride,
        slq_lanczos_steps=slq_lanczos_steps,
        position_likelihood=pos_cfg,
        **adapt_kw,
    )


def _find_residual_pruned_log_lambda(model, floor: float) -> float:
    """Find a log_lambda with coarse_low == False that is pruned via residual certificate."""
    with ck.ActiveContext(model):
        bbox, op_data, _, _, d_lfull, _ = model._mapping_terms()
        if d_lfull is None:
            d_lfull = model.sim_obj.compute_lumped_data_diagonal(
                op_data, model._prepared.lumped_noise_weights,
            )
        reg_data = model._prepared.regularization[0]
    for ll in (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        lam = jnp.exp(jnp.asarray(ll, dtype=jnp.float32))
        coarse_low = bool(
            compute_coarse_evidence_bound(
                model.sim_obj.source_n,
                lam,
                reg_data,
                d_lfull,
                model.data_1d,
                model.noise_1d,
                model.logdet_C,
                jnp.asarray(floor, dtype=jnp.float32),
            )[0]
        )
        if not coarse_low:
            res = model.evaluate(jnp.asarray([ll], dtype=jnp.float32), evidence_floor=floor)
            if float(res.log_evidence) == -1.0e10 and bool(res.solver_info.converged):
                return ll
    raise AssertionError("Could not find a residual-certified pruned log_lambda")


@pytest.mark.unit
@pytest.mark.parametrize("dynamic_mass", [False, True])
def test_slq_prior_cache_dtype_matches_runtime_d_lfull_under_x64_mixed_psf(
    monkeypatch, dynamic_mass,
):
    """P0.3: float32 noise_1d + float64 psf_kernel under x64 caches float64 state with 0 fallback."""
    with jax.experimental.enable_x64(True):
        model = _build_second_order_operator(
            n=7,
            dynamic_mass=dynamic_mass,
            image_dtype=np.float32,
            noise_dtype=np.float32,
            psf_dtype=np.float64,
            bbox_dtype=np.float32,
        )
        assert model.noise_1d.dtype == jnp.float32
        assert model.sim_obj.psf_kernel.dtype == jnp.float64
        assert model._default_slq_prior_dtype == jnp.float64

        state = model._prepared.slq_prior_diagonal
        assert isinstance(state, SecondOrderPriorState)
        assert state.bqr_diagonal.dtype == jnp.float64
        assert state.prior_logdet.dtype == jnp.float64

        with ck.ActiveContext(model):
            _, op_data, _, _, d_lfull, _ = model._mapping_terms()
            if d_lfull is None:
                d_lfull = model.sim_obj.compute_lumped_data_diagonal(
                    op_data, model._prepared.lumped_noise_weights,
                )
        assert d_lfull.dtype == jnp.float64

        # Zero silent fallback to _prior_bqr_diagonal during runtime evaluation
        # (including near-identity log_lambda=15.0 which always enters BQR).
        def forbid_runtime_prior_bqr(*args, **kwargs):
            raise AssertionError("_prior_bqr_diagonal fallback triggered despite cached state")

        monkeypatch.setattr(slq_logdet, "_prior_bqr_diagonal", forbid_runtime_prior_bqr)
        theta = model.get_values("flat").astype(jnp.float32)
        val = float(jax.jit(model)(theta))
        assert np.isfinite(val) and val > -1.0e9
        names = [p.name for p in model.get_dynamic_params()]
        theta_near = theta.at[names.index("log_lambda_reg")].set(jnp.float32(15.0))
        val_near = float(jax.jit(model)(theta_near))
        assert np.isfinite(val_near) and val_near > -1.0e9

        # Also verify image_data dtype is included in _default_slq_prior_dtype.
        model_img64 = _build_second_order_operator(
            n=7,
            dynamic_mass=dynamic_mass,
            image_dtype=np.float64,
            noise_dtype=np.float32,
            psf_dtype=np.float32,
            bbox_dtype=np.float32,
        )
        assert model_img64._default_slq_prior_dtype == jnp.float64


@pytest.mark.unit
@pytest.mark.slow
def test_slq_prior_state_lazy_init_skips_forward_model_and_is_jit_tracer_safe(monkeypatch):
    """P2.2: SecondOrderPriorState is lazy, skipped by forward_model, and tracer-safe under jit."""
    prepare_calls = []
    orig_prepare = ProbingSLQLogdet.prepare_prior_state

    def spy_prepare(self, scale, dtype=None):
        prepare_calls.append((scale is not None, dtype))
        return orig_prepare(self, scale, dtype=dtype)

    monkeypatch.setattr(ProbingSLQLogdet, "prepare_prior_state", spy_prepare)

    # 1. Construction and forward_model (eager and jitted) never trigger prepare_prior_state.
    model = _build_second_order_operator(n=7)
    assert len(prepare_calls) == 0
    assert model._slq_prior_cache == {}

    theta = jnp.asarray([-4.0], dtype=jnp.float32)
    img_eager = model.forward_model(theta)
    img_jit = jax.jit(model.forward_model)(theta)
    np.testing.assert_allclose(np.asarray(img_jit), np.asarray(img_eager), rtol=1e-5, atol=1e-5)
    assert len(prepare_calls) == 0
    assert model._slq_prior_cache == {}

    # 2. First evidence call inside jax.jit on a fresh model succeeds with zero leaked tracers.
    val1 = float(jax.jit(model)(theta))
    assert np.isfinite(val1) and val1 > -1.0e9
    assert len(prepare_calls) >= 1
    for state in model._slq_prior_cache.values():
        for leaf in jax.tree.leaves(state):
            assert not isinstance(leaf, jax.core.Tracer)

    # Clearing JIT caches and running a fresh traced vmap(value_and_grad) must
    # never encounter leaked tracers from the first JIT trace.
    jax.clear_caches()
    batch = jnp.asarray([[-4.0], [-3.5]], dtype=jnp.float32)
    vals_traced, grads_traced = jax.jit(jax.vmap(jax.value_and_grad(model)))(batch)
    assert bool(jnp.all(jnp.isfinite(vals_traced)))
    assert bool(jnp.all(jnp.isfinite(grads_traced)))
    np.testing.assert_allclose(float(vals_traced[0]), val1, rtol=1e-5, atol=1e-4)

    # 3. Eager evidence call populates concrete SecondOrderPriorState, which all subsequent
    #    traced jit / vmap(value_and_grad) / make_likelihood calls reuse with 0 extra prepare calls.
    val_eager = float(model(theta))
    np.testing.assert_allclose(val_eager, val1, rtol=1e-5, atol=1e-4)
    assert len(model._slq_prior_cache) == 1
    cached = next(iter(model._slq_prior_cache.values()))
    assert isinstance(cached, SecondOrderPriorState)
    for leaf in jax.tree.leaves(cached):
        assert not isinstance(leaf, jax.core.Tracer)
        assert isinstance(leaf, jax.Array)

    calls_after_cache = len(prepare_calls)
    jax.clear_caches()
    vals, grads = jax.jit(jax.vmap(jax.value_and_grad(model)))(batch)
    assert bool(jnp.all(jnp.isfinite(vals)))
    assert bool(jnp.all(jnp.isfinite(grads)))
    np.testing.assert_allclose(float(vals[0]), val1, rtol=1e-5, atol=1e-4)

    ll = make_likelihood(model, vectorized=True)
    ll_vals = np.asarray(ll(batch))
    np.testing.assert_allclose(ll_vals, np.asarray(vals), rtol=1e-5, atol=1e-4)
    assert len(prepare_calls) == calls_after_cache


@pytest.mark.unit
def test_prepared_replace_compatibility_with_adaptive_lazy_slq_prior():
    """P2.2: _PreparedData._replace stays compatible and disables stale prior cache on adaptive reset."""
    model = _build_second_order_operator(n=7, adaptive_rho=1.5)
    theta = jnp.asarray([-3.0], dtype=jnp.float32)
    assert isinstance(model._prepared.slq_prior_diagonal, SecondOrderPriorState)
    val_cached = float(model(theta))

    # Clearing regularization/mapping preserves static uniform SLQ prior cache.
    model._prepared = model._prepared._replace(
        regularization=None, mapping=None, projected_brightness=None,
    )
    assert isinstance(model._prepared.slq_prior_diagonal, SecondOrderPriorState)
    assert model._get_slq_prior_state() is not None
    val_dynamic = float(model(theta))
    np.testing.assert_allclose(val_dynamic, val_cached, rtol=1e-4, atol=1e-3)

    # Explicit slq_prior_diagonal override via _replace is honored.
    sentinel = ("override_sentinel",)
    replaced = model._prepared._replace(slq_prior_diagonal=sentinel)
    assert replaced.slq_prior_diagonal is sentinel


@pytest.mark.unit
@pytest.mark.slow
def test_coarse_low_skips_solve_source_and_preserves_mixed_vmap_and_outer_grad(monkeypatch):
    """P0.4: coarse_low skips _solve_source; vmap(grad) and grad(sum(vmap)) stay exact & NaN-free."""
    model = _build_second_order_operator(n=7)
    theta_good = jnp.asarray([-4.0], dtype=jnp.float32)
    theta_coarse = jnp.asarray([25.0], dtype=jnp.float32)
    val_ref, grad_ref = jax.jit(jax.value_and_grad(model))(theta_good)
    assert np.isfinite(float(val_ref)) and np.all(np.isfinite(np.asarray(grad_ref)))
    floor = float(val_ref) - 5.0

    # Also locate a residual-certified pruned point (coarse_low=False, certified_low=True).
    ll_resid = _find_residual_pruned_log_lambda(model, floor)
    theta_resid = jnp.asarray([ll_resid], dtype=jnp.float32)

    solve_calls = []
    slq_calls = []
    orig_solve = model._solve_source
    orig_slq = model._slq_logdet

    def spy_solve(*args, **kwargs):
        out = orig_solve(*args, **kwargs)
        jax.debug.callback(lambda _: solve_calls.append(1), out[0][0])
        return out

    def spy_slq(*args, **kwargs):
        out = orig_slq(*args, **kwargs)
        jax.debug.callback(lambda _: slq_calls.append(1), out)
        return out

    monkeypatch.setattr(model, "_solve_source", spy_solve)
    monkeypatch.setattr(model, "_slq_logdet", spy_slq)

    # 1. Scalar coarse_low skips both _solve_source and SLQ.
    res_coarse = jax.jit(lambda th: model.evaluate(th, evidence_floor=floor))(theta_coarse)
    jax.effects_barrier()
    assert len(solve_calls) == 0
    assert len(slq_calls) == 0
    assert int(res_coarse.solver_info.n_iter) == 0
    assert not bool(res_coarse.solver_info.converged)
    assert not bool(res_coarse.solver_info.failed)
    assert float(res_coarse.log_evidence) == -1.0e10
    np.testing.assert_array_equal(np.asarray(res_coarse.source_pixels), 0.0)
    np.testing.assert_array_equal(np.asarray(res_coarse.model_image), 0.0)

    # 2. Homogeneous coarse_low batch skips _solve_source and SLQ completely.
    coarse_batch = jnp.asarray([[25.0], [26.0]], dtype=jnp.float32)
    res_cb = jax.jit(jax.vmap(lambda th: model.evaluate(th, evidence_floor=floor)))(coarse_batch)
    jax.effects_barrier()
    assert len(solve_calls) == 0
    assert len(slq_calls) == 0
    np.testing.assert_array_equal(np.asarray(res_cb.log_evidence), -1.0e10)

    # 3. Mixed batch [good, coarse_low, residual_pruned] under vmap(value_and_grad):
    #    solve runs 2x (good + residual_pruned, NOT coarse_low), SLQ runs 1x (good only).
    mixed = jnp.stack([theta_good, theta_coarse, theta_resid])
    solve_calls.clear()
    slq_calls.clear()
    vg_vmap = jax.jit(
        jax.vmap(jax.value_and_grad(lambda th: model(th, evidence_floor=floor)))
    )
    vals, grads = vg_vmap(mixed)
    jax.effects_barrier()
    assert len(solve_calls) == 2
    assert len(slq_calls) == 1
    np.testing.assert_allclose(float(vals[0]), float(val_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(grads[0]), np.asarray(grad_ref), rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(np.asarray(vals[1:]), -1.0e10)
    np.testing.assert_array_equal(np.asarray(grads[1:]), 0.0)

    # 4. Mixed batch under outer grad(sum(vmap(...))): zero NaNs and exact gradients.
    solve_calls.clear()
    slq_calls.clear()
    outer_grad_fn = jax.jit(
        jax.grad(
            lambda ths: jnp.sum(
                jax.vmap(lambda th: model(th, evidence_floor=floor))(ths)
            )
        )
    )
    outer_grads = outer_grad_fn(mixed)
    jax.effects_barrier()
    assert len(solve_calls) == 2
    assert len(slq_calls) == 1
    assert bool(jnp.all(jnp.isfinite(outer_grads)))
    np.testing.assert_allclose(
        np.asarray(outer_grads[0]), np.asarray(grad_ref), rtol=1e-3, atol=1e-3,
    )
    np.testing.assert_array_equal(np.asarray(outer_grads[1:]), 0.0)

    # 5. Homogeneous coarse_low=[False, False] with mixed residual certified_low=[False, True]
    #    exercises the vmapped inner batched_cond(certified_low, ..., pb_solve) mixed path.
    resid_pair = jnp.stack([theta_good, theta_resid])
    solve_calls.clear()
    slq_calls.clear()
    vals_rp, grads_rp = vg_vmap(resid_pair)
    jax.effects_barrier()
    assert len(solve_calls) == 2
    assert len(slq_calls) == 1
    np.testing.assert_allclose(float(vals_rp[0]), float(val_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(grads_rp[0]), np.asarray(grad_ref), rtol=1e-3, atol=1e-3)
    assert float(vals_rp[1]) == -1.0e10
    np.testing.assert_array_equal(np.asarray(grads_rp[1]), 0.0)

    solve_calls.clear()
    slq_calls.clear()
    outer_rp = outer_grad_fn(resid_pair)
    jax.effects_barrier()
    assert len(solve_calls) == 2
    assert len(slq_calls) == 1
    assert bool(jnp.all(jnp.isfinite(outer_rp)))
    np.testing.assert_allclose(np.asarray(outer_rp[0]), np.asarray(grad_ref), rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(np.asarray(outer_rp[1]), 0.0)


@pytest.mark.unit
@pytest.mark.slow
def test_coarse_low_mixed_dynamic_mass_outer_grad_and_recon_grad():
    """P0.4: dynamic-mass mixed grad(sum(vmap)) and direct source_pixels grad stay exact."""
    model = _build_second_order_operator(n=7, dynamic_mass=True)
    names = [p.name for p in model.get_dynamic_params()]
    idx_shift = names.index("shift_x")
    idx_lam = names.index("log_lambda_reg")

    th_good = np.zeros(2, dtype=np.float32)
    th_good[idx_shift] = 0.05
    th_good[idx_lam] = -4.0
    th_coarse = th_good.copy()
    th_coarse[idx_lam] = 25.0
    th_good_j = jnp.asarray(th_good)
    th_coarse_j = jnp.asarray(th_coarse)

    val_ref, grad_ref = jax.jit(jax.value_and_grad(model))(th_good_j)
    floor = float(val_ref) - 5.0

    mixed = jnp.stack([th_good_j, th_coarse_j])
    outer_grads = jax.jit(
        jax.grad(
            lambda ths: jnp.sum(
                jax.vmap(lambda th: model(th, evidence_floor=floor))(ths)
            )
        )
    )(mixed)
    assert bool(jnp.all(jnp.isfinite(outer_grads)))
    np.testing.assert_allclose(
        np.asarray(outer_grads[0]), np.asarray(grad_ref), rtol=1e-3, atol=1e-3,
    )
    np.testing.assert_array_equal(np.asarray(outer_grads[1]), 0.0)

    # Differentiating source_pixels directly exercises the non-SymbolicZero recon VJP path.
    weights = jnp.linspace(0.5, 1.5, model.sim_obj.n_source_pixels, dtype=jnp.float32)
    ref_src_grad = jax.jit(
        jax.grad(lambda th: jnp.dot(weights, model.evaluate(th).source_pixels))
    )(th_good_j)
    floor_src_grads = jax.jit(
        jax.vmap(
            jax.grad(
                lambda th: jnp.dot(
                    weights, model.evaluate(th, evidence_floor=floor).source_pixels,
                )
            )
        )
    )(mixed)
    np.testing.assert_allclose(
        np.asarray(floor_src_grads[0]), np.asarray(ref_src_grad), rtol=1e-3, atol=1e-3,
    )
    np.testing.assert_array_equal(np.asarray(floor_src_grads[1]), 0.0)


@pytest.mark.unit
@pytest.mark.parametrize("solver_type", ["pcg", "pnpg", "schur_apg"])
def test_coarse_low_skip_supports_all_operator_solvers(monkeypatch, solver_type):
    """P0.4: skipped solver_info matches PCGInfo, PNPGInfo, and SchurAPGInfo PyTrees."""
    model = _build_second_order_operator(n=7, solver_type=solver_type)
    theta_good = jnp.asarray([-4.0], dtype=jnp.float32)
    theta_coarse = jnp.asarray([25.0], dtype=jnp.float32)
    val_ref = float(model(theta_good))
    floor = val_ref - 5.0

    solve_calls = []
    orig_solve = model._solve_source

    def spy_solve(*args, **kwargs):
        out = orig_solve(*args, **kwargs)
        jax.debug.callback(lambda _: solve_calls.append(1), out[0][0])
        return out

    monkeypatch.setattr(model, "_solve_source", spy_solve)
    res = jax.jit(lambda th: model.evaluate(th, evidence_floor=floor))(theta_coarse)
    jax.effects_barrier()
    assert len(solve_calls) == 0
    assert int(res.solver_info.n_iter) == 0
    assert not bool(res.solver_info.converged)
    assert not bool(res.solver_info.failed)
    assert float(res.log_evidence) == -1.0e10


@pytest.mark.unit
def test_operator_deduplicates_curvature_operator_and_reuses_uniform_reg(monkeypatch):
    """P2.2: single build_source_curvature_operator per evaluate without calling matvec_free."""
    model = _build_second_order_operator(n=7, adaptive_rho=1.5)
    theta = jnp.asarray([-3.0], dtype=jnp.float32)

    curv_calls = []
    orig_build_curv = model.sim_obj.build_source_curvature_operator

    def spy_build_curv(*args, **kwargs):
        curv_calls.append(1)
        return orig_build_curv(*args, **kwargs)

    def forbid_matvec_free(*args, **kwargs):
        raise AssertionError("matvec_free must not be called when reusing uniform reg_matvec")

    monkeypatch.setattr(model.sim_obj, "build_source_curvature_operator", spy_build_curv)
    monkeypatch.setattr(model.reg_builder, "matvec_free", forbid_matvec_free)

    res = model.evaluate(theta)
    assert bool(res.solver_info.converged)
    assert np.isfinite(float(res.log_evidence))
    assert len(curv_calls) == 1


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("adaptive_rho", [0.0, 1.8])
def test_reg_matvec_matches_matvec_free_across_orders_and_adaptation(reg_type, adaptive_rho):
    """P2.2: _reg_matvec and _uniform_reg_matvec match reg_builder.matvec_free exactly."""
    image, noise, reference, mask, psf = _fixture()
    bbox = tuple(np.float64(v) for v in (-0.49, 0.49, -0.49, 0.49))
    with jax.experimental.enable_x64(True):
        source = PixelizedSourceModel(
            n=7,
            log_lambda_reg=-2.0,
            regularization_type=reg_type,
            adaptive_reg_rho=adaptive_rho,
        )
        phys = PhysicalModel(
            lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
            source_light=[source],
        )
        adapt_kw = {"adapt_image": reference.astype(np.float64)} if adaptive_rho > 0.0 else {}
        model = PixelizedImageProbModelOperator(
            image.astype(np.float64),
            noise.astype(np.float64),
            psf.astype(np.float64),
            np.float64(0.2),
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            **adapt_kw,
        )
        base_reg = model._prepared.regularization[0]
        scale = model._get_reg_scale()
        from TinyLensGpu.utils.inversion.regularization import RegData

        reg_data = RegData(scale, base_reg.scale_factor, None if scale is None else 1.0 / scale)
        rng = np.random.default_rng(17)
        s = jnp.asarray(rng.standard_normal(49), dtype=jnp.float64)
        actual = model._reg_matvec(s, reg_data)
        expected = model.reg_builder.matvec_free(s, *bbox, scale=scale)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-12, atol=1e-12)
        if scale is not None:
            z = scale * s
            actual_u = model._uniform_reg_matvec(z, reg_data)
            expected_u = model.reg_builder.matvec_free(z, *bbox, scale=None)
            np.testing.assert_allclose(np.asarray(actual_u), np.asarray(expected_u), rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_build_likelihood_default_chunk_sizes_and_shared_floor_validator():
    """P1.3 & Ticket 02/04: memory-safe zero-order chunk scaling, 2nd-order chunk=2, overlap chunk=8, shared validator."""
    assert default_vectorized_chunk_size(SimpleNamespace(evidence_logdet="overlap")) == 8
    assert (
        default_vectorized_chunk_size(
            SimpleNamespace(evidence_logdet="slq", reg_type="first-order")
        )
        == 4
    )
    assert (
        default_vectorized_chunk_size(
            SimpleNamespace(evidence_logdet="slq", reg_type="second-order")
        )
        == 2
    )
    # Default zero-order (stride=4, steps=12 -> 16 probes * 48 steps = 768) -> chunk 4.
    assert (
        default_vectorized_chunk_size(
            SimpleNamespace(evidence_logdet="slq", reg_type="zero-order")
        )
        == 4
    )
    # Smaller k_zero allows larger chunks up to 16; larger k_zero or stride shrinks to 2 or 1.
    assert (
        default_vectorized_chunk_size(
            SimpleNamespace(
                evidence_logdet="slq",
                reg_type="zero-order",
                slq_probing_stride=4,
                slq_lanczos_steps=3,
            )
        )
        == 16
    )
    assert (
        default_vectorized_chunk_size(
            SimpleNamespace(
                evidence_logdet="slq",
                reg_type="zero-order",
                slq_probing_stride=4,
                slq_lanczos_steps=24,
            )
        )
        == 2
    )
    assert (
        default_vectorized_chunk_size(
            SimpleNamespace(
                evidence_logdet="slq",
                reg_type="zero-order",
                slq_probing_stride=6,
                slq_lanczos_steps=16,
            )
        )
        == 1
    )
    assert default_vectorized_chunk_size(SimpleNamespace(evidence_logdet="block")) is None

    # Real zero-order operator model uses default chunk 4.
    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)
    src_zero = PixelizedSourceModel(
        n=10, log_lambda_reg=ParamU("log_lambda_reg", -2.0), regularization_type="zero-order",
    )
    src_zero.log_lambda_reg.to_dynamic()
    phys_zero = PhysicalModel(
        lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
        source_light=[src_zero],
    )
    zero_model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        0.2,
        phys_zero,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
    )
    assert default_vectorized_chunk_size(zero_model) == 4

    # Shared scalar floor validator normalizes concrete inputs when allow_tracer=False.
    assert validate_evidence_floor_value(-123.5, allow_tracer=False) == -123.5
    assert isinstance(
        validate_evidence_floor_value(np.asarray(-10, dtype=np.int32), allow_tracer=False),
        float,
    )
    with pytest.raises(ValueError, match="evidence_floor must be finite"):
        validate_evidence_floor_value(True, allow_tracer=False)


@pytest.mark.unit
def test_forward_simulation_imports_before_observation_model_without_cycle():
    """Regression: build_likelihood must not introduce a ForwardSimulation->Inference->ObservationModel cycle."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_root
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import TinyLensGpu.ForwardSimulation.LensImage.parametric; "
                "import TinyLensGpu.Inference.build_likelihood"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"Circular import detected:\n{proc.stderr}"


@pytest.mark.unit
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
def test_evidence_floor_rejects_overflowed_scale_never_pruning_to_zero_grad(envelope):
    """Overflowed adaptive scale under evidence_floor returns -1e10 penalty and NaN gradients."""
    with jax.experimental.enable_x64(False):
        image, noise, reference, mask, psf = _fixture()
        bbox = (-0.49, 0.49, -0.49, 0.49)
        rho = ParamU("adaptive_reg_rho", 2.0)
        rho.to_dynamic()
        log_lam = ParamU("log_lambda_reg", -3.0)
        log_lam.to_dynamic()
        source = PixelizedSourceModel(
            n=7,
            log_lambda_reg=log_lam,
            regularization_type="second-order",
            adaptive_reg_rho=rho,
            adaptive_reg_envelope=envelope,
        )
        phys = PhysicalModel(
            lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
            source_light=[source],
        )
        model = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            adapt_image=reference.astype(np.float32),
            evidence_logdet="slq",
        )
        names = [p.name for p in model.get_dynamic_params()]
        good_map = {"log_lambda_reg": -3.0, "adaptive_reg_rho": 2.0}
        good = jnp.asarray([good_map[name] for name in names], dtype=jnp.float32)
        ref_val = float(model(good))
        floor = ref_val - 5.0
        ov_map = {"log_lambda_reg": -3.0, "adaptive_reg_rho": 200.0}
        ov = jnp.asarray([ov_map[name] for name in names], dtype=jnp.float32)

        res = jax.jit(lambda th: model.evaluate(th, evidence_floor=floor))(ov)
        val, grad = jax.jit(jax.value_and_grad(lambda th: model(th, evidence_floor=floor)))(ov)
        assert not bool(res.solver_info.converged)
        assert float(val) == -1.0e10
        assert bool(jnp.all(jnp.isnan(grad)))
