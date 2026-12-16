"""Unit and integration tests for Parallel Cyclic Reduction + 2D Probing-SLQ evidence."""

from __future__ import annotations

import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference.build_likelihood import (
    default_vectorized_chunk_size,
    make_likelihood,
)
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage import _slq_block_factors as slq_block_factors
from TinyLensGpu.ObservationModel.LensImage import _slq_logdet as slq_logdet
from TinyLensGpu.ObservationModel.LensImage._jax_dispatch import (
    batched_switch,
    partition_array_leaves,
    proposal_cond,
    proposal_switch,
    unpartition_array_leaves,
)
from TinyLensGpu.ObservationModel.LensImage._slq_block_factors import (
    cholesky_with_f32_fallback,
    compress_row_sqrt,
    cr_permutation,
    factor_2nd_order_bqr,
    factor_cr,
    matched_pivot_logdet_ratio,
    second_order_bqr_prior_state_np,
    second_order_cr_accuracy_ok,
    second_order_cr_prior_diagonal_f64,
    try_second_order_cr,
    unit_uniform_prior_stats,
)
from TinyLensGpu.ObservationModel.LensImage._slq_krylov import (
    e1_log_e1,
    e1_log_one_minus,
    e1_log_svd,
)
from TinyLensGpu.ObservationModel.LensImage._slq_logdet import (
    ProbingSLQLogdet,
    SecondOrderPriorState,
    _prior_bqr_diagonal,
    apply_cr_linv,
    apply_cr_linvT,
    build_block_tridiag_1st_order,
    build_block_tridiag_2nd_order,
    probing_gk_slq_trace_log,
    probing_slq_trace_log,
)
from TinyLensGpu.example_support.adaptation import pixelized_objective_provenance
from TinyLensGpu.example_support.pixelized_stage_cache import (
    matching_pixelized_checkpoint,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    PhysicalModel,
    PixelizedSourceModel,
    SIE,
    SersicEllipse,
    Shear,
)
from TinyLensGpu.utils.inversion.regularization import FiniteDifferenceRegularization


def _make_problem(*, n_src=12, reg_type="first-order", adaptive_rho=0.0, with_lens=False):
    npix = 22
    dpix = 0.1
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r2 = cx**2 + cy**2

    py, px = np.indices((7, 7)) - 3.0
    psf = np.exp(-0.5 * (px**2 + py**2) / 1.0**2)
    psf = psf / psf.sum()

    ring = 0.7 * np.exp(-0.5 * ((np.sqrt(r2) - 0.6) / 0.12) ** 2)
    lens_comp = 0.4 * np.exp(-r2 / (2.0 * 0.25**2)) if with_lens else 0.0
    rng = np.random.default_rng(77)
    noise = np.full((npix, npix), 0.03)
    image = ring + lens_comp + 0.01 * rng.standard_normal((npix, npix))
    mask = np.sqrt(r2) > 0.95

    sie = SIE(
        theta_E=ParamU("theta_E", 0.6),
        e1=0.07,
        e2=-0.03,
        center_x=0.0,
        center_y=0.0,
    )
    sie.theta_E.to_dynamic()
    default_log_lam = {"zero-order": -2.5, "first-order": 2.5, "second-order": 7.5}[reg_type]
    src = PixelizedSourceModel(
        n=n_src,
        log_lambda_reg=ParamU("log_lambda_reg", default_log_lam),
        regularization_type=reg_type,
        interpolation="cubic_hermite",
        adaptive_reg_rho=adaptive_rho,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()

    lens_light = []
    if with_lens:
        ll = SersicEllipse(
            R_sersic=0.35, n_sersic=2.0, e1=0.02, e2=-0.01, center_x=0.0, center_y=0.0, Ie=1.0,
        )
        ll.Ie.to_static(1.0)
        lens_light = [ll]

    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=lens_light)
    bbox = (-0.55, 0.55, -0.55, 0.55)
    return image, noise, psf, dpix, mask, phys, bbox


def _make_one_observed_pixel(n_src, reg_type, sigma, dtype):
    image = np.zeros((5, 5), dtype=dtype)
    mask = np.ones_like(image, dtype=bool)
    mask[2, 2] = False
    src = PixelizedSourceModel(
        n=n_src, log_lambda_reg=ParamU("log_lambda_reg", 0.0),
        regularization_type=reg_type, interpolation="bilinear",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[src], lens_light=[])
    return PixelizedImageProbModelOperator(
        image, np.full_like(image, sigma), np.ones((1, 1), dtype=dtype), 0.1, phys,
        mask=mask, fixed_source_bbox=(-0.7, 0.7, -0.7, 0.7),
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "reg_type,n",
    [
        pytest.param("first-order", 3, id="first-3"),
        pytest.param("first-order", 10, id="first-10"),
        pytest.param("second-order", 2, id="second-2"),
        pytest.param("second-order", 5, id="second-5"),
        pytest.param("second-order", 10, id="second-10"),
        pytest.param("first-order", 2, id="first-2", marks=pytest.mark.slow),
        pytest.param("first-order", 5, id="first-5", marks=pytest.mark.slow),
        pytest.param("first-order", 11, id="first-11", marks=pytest.mark.slow),
        pytest.param("first-order", 14, id="first-14", marks=pytest.mark.slow),
        pytest.param("first-order", 15, id="first-15", marks=pytest.mark.slow),
        pytest.param("second-order", 3, id="second-3", marks=pytest.mark.slow),
        pytest.param("second-order", 11, id="second-11", marks=pytest.mark.slow),
        pytest.param("second-order", 14, id="second-14", marks=pytest.mark.slow),
        pytest.param("second-order", 15, id="second-15", marks=pytest.mark.slow),
    ],
)
def test_cyclic_reduction_exact_against_dense_cholesky(reg_type, n):
    with jax.experimental.enable_x64():
        rng = np.random.default_rng(31 + n)
        span = jnp.asarray(n - 1, dtype=jnp.float64)
        lam = jnp.asarray(0.07, dtype=jnp.float64)
        d_2d = jnp.asarray(rng.uniform(0.5, 20.0, size=(n, n)), dtype=jnp.float64)
        reg = FiniteDifferenceRegularization(n, reg_type, adaptive_reg_weighting_scheme="node")
        r_dense = reg.matrix(scale=None, dtype=jnp.float64)
        p_dense = jnp.diag(d_2d.ravel()) + lam * r_dense
        p_dense = 0.5 * (p_dense + p_dense.T)
        chol_dense = jnp.linalg.cholesky(p_dense)
        ld_exact = float(2.0 * jnp.sum(jnp.log(jnp.diag(chol_dense))))

        v = jnp.asarray(rng.standard_normal(n * n), dtype=jnp.float64)
        if reg_type == "first-order":
            Ab, Bb = build_block_tridiag_1st_order(d_2d, lam, span)
            levels, L_last_inv, diag_cr = factor_cr(Ab, Bb)
            ld_cr = 2.0 * jnp.sum(jnp.log(diag_cr))
            y = apply_cr_linv(levels, L_last_inv, v)
            x = apply_cr_linvT(levels, L_last_inv, y)
        else:
            Ab, Bb, pad = build_block_tridiag_2nd_order(d_2d, lam, span)
            levels, L_last_inv, diag_cr = factor_cr(Ab, Bb)
            ld_cr = 2.0 * jnp.sum(jnp.log(diag_cr))
            v_pad = jnp.pad(v, (0, n)) if pad else v
            y = apply_cr_linv(levels, L_last_inv, v_pad)
            x_pad = apply_cr_linvT(levels, L_last_inv, y)
            x = x_pad[: n * n]

        np.testing.assert_allclose(float(ld_cr), ld_exact, rtol=1e-11, atol=1e-10)
        rel_err = float(jnp.linalg.norm(p_dense @ x - v) / jnp.linalg.norm(v))
        assert rel_err < 1e-10

        if reg_type == "second-order":
            from TinyLensGpu.utils.inversion._reg_stencils import make_1d_reg_factor_f64

            L_sym = make_1d_reg_factor_f64(n, "second-order")
            T_sym = L_sym.T @ L_sym
            Q0_sym = jnp.asarray(
                np.kron(np.eye(n), T_sym) + np.kron(T_sym, np.eye(n)),
                dtype=jnp.float64,
            )
            P_sym = jnp.diag(d_2d.ravel()) + Q0_sym
            ld_sym_exact = float(2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(P_sym)))))
            bqr_fac = factor_2nd_order_bqr(d_2d)
            bqr_diag = slq_block_factors.bqr_diagonal(bqr_fac)
            ld_bqr = float(2.0 * jnp.sum(jnp.log(bqr_diag)))
            np.testing.assert_allclose(ld_bqr, ld_sym_exact, rtol=1e-11, atol=1e-10)
            bqr_inv = slq_block_factors.bqr_inverse(bqr_fac, jnp.asarray(1.0, dtype=jnp.float64))
            x_bqr = slq_block_factors.apply_bqr_rinv(
                bqr_inv, slq_block_factors.apply_bqr_rtinv(bqr_inv, v),
            )
            assert float(jnp.linalg.norm(P_sym @ x_bqr - v) / jnp.linalg.norm(v)) < 1e-10


@pytest.mark.integration
@pytest.mark.parametrize(
    "reg_type,with_lens",
    [
        pytest.param("zero-order", False, id="zero-order-source"),
        pytest.param("first-order", True, id="first-order-joint", marks=pytest.mark.slow),
        pytest.param("second-order", True, id="second-order-joint"),
        pytest.param("zero-order", True, id="zero-order-joint", marks=pytest.mark.slow),
        pytest.param("first-order", False, id="first-order-source", marks=pytest.mark.slow),
        pytest.param("second-order", False, id="second-order-source", marks=pytest.mark.slow),
    ],
)
def test_slq_small_grid_matches_exact_dense_cholesky(reg_type, with_lens):
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_problem(
            n_src=4, reg_type=reg_type, adaptive_rho=0.8, with_lens=with_lens,
        )
        dense = PixelizedImageProbModel(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="cholesky",
            fixed_source_bbox=bbox, adapt_image=image,
        )
        op = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="pcg",
            fixed_source_bbox=bbox, adapt_image=image,
        )
        assert op.evidence_logdet == "slq"
        assert op.preconditioner_type == "gmg"
        op.pcg_rtol = 1e-12
        theta = op.get_values("flat").astype(jnp.float64)

        res_dense = dense.evaluate(theta)
        res_op, diag_op = op.evaluate_with_diagnostics(theta)
        assert diag_op.valid and diag_op.evidence_valid
        assert diag_op.evidence_logdet == "slq"
        np.testing.assert_allclose(res_op.source_pixels, res_dense.source_pixels, atol=1e-8)
        np.testing.assert_allclose(res_op.log_evidence, res_dense.log_evidence, atol=1e-7)


@pytest.mark.integration
@pytest.mark.parametrize(
    "reg_type,adaptive_rho,with_lens",
    [
        pytest.param("zero-order", 0.0, False, id="zero-uniform-source", marks=pytest.mark.slow),
        pytest.param("first-order", 1.5, False, id="first-adapt-source"),
        pytest.param("second-order", 1.5, True, id="second-adapt-joint"),
        pytest.param("second-order", 0.0, False, id="second-uniform-source", marks=pytest.mark.slow),
        pytest.param("zero-order", 0.0, True, id="zero-uniform-joint", marks=pytest.mark.slow),
        pytest.param("zero-order", 1.5, False, id="zero-adapt-source", marks=pytest.mark.slow),
        pytest.param("zero-order", 1.5, True, id="zero-adapt-joint", marks=pytest.mark.slow),
        pytest.param("first-order", 0.0, False, id="first-uniform-source", marks=pytest.mark.slow),
        pytest.param("first-order", 0.0, True, id="first-uniform-joint", marks=pytest.mark.slow),
        pytest.param("first-order", 1.5, True, id="first-adapt-joint", marks=pytest.mark.slow),
        pytest.param("second-order", 0.0, True, id="second-uniform-joint", marks=pytest.mark.slow),
        pytest.param("second-order", 1.5, False, id="second-adapt-source", marks=pytest.mark.slow),
    ],
)
def test_slq_medium_grid_accurate_against_dense_cholesky(reg_type, adaptive_rho, with_lens):
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_problem(
            n_src=14, reg_type=reg_type, adaptive_rho=adaptive_rho, with_lens=with_lens,
        )
        adapt_kw = {"adapt_image": image} if adaptive_rho > 0 else {}
        dense = PixelizedImageProbModel(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="cholesky",
            fixed_source_bbox=bbox, **adapt_kw,
        )
        op = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="pcg",
            fixed_source_bbox=bbox, **adapt_kw,
            evidence_logdet="slq",
            slq_probing_stride=4,
            slq_lanczos_steps=12,
        )
        op.pcg_rtol = 1e-10
        op.pcg_max_iter = 800
        theta = op.get_values("flat").astype(jnp.float64)

        ev_dense = float(dense(theta))
        res_op, diag_op = op.evaluate_with_diagnostics(theta)
        assert diag_op.valid and diag_op.evidence_valid
        ev_slq = float(res_op.log_evidence)
        # 2D signed probing-SLQ should match exact dense log-evidence within ~1.0 log-unit
        assert abs(ev_slq - ev_dense) < 1.5, f"SLQ={ev_slq:.3f} vs Dense={ev_dense:.3f}"


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_slq_autodiff_matches_finite_differences(reg_type):
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_problem(
            n_src=11, reg_type=reg_type, adaptive_rho=1.0, with_lens=True,
        )
        op = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="pcg",
            fixed_source_bbox=bbox, adapt_image=image,
            evidence_logdet="slq",
            preconditioner_type="gmg",
        )
        op.pcg_rtol = 1e-11
        theta = op.get_values("flat").astype(jnp.float64)

        val, grad = jax.value_and_grad(op)(theta)
        assert bool(jnp.isfinite(val)) and bool(jnp.all(jnp.isfinite(grad)))

        eps = 1e-5
        fd = []
        for i in range(theta.size):
            e = jax.nn.one_hot(i, theta.size, dtype=jnp.float64)
            fd.append(float((op(theta + eps * e) - op(theta - eps * e)) / (2.0 * eps)))
        np.testing.assert_allclose(grad, fd, rtol=1e-3, atol=1e-4)


@pytest.mark.unit
@pytest.mark.slow
def test_slq_fixed_cache_skips_block_builders_and_reuses_prior_diagonal(monkeypatch):
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=12, reg_type="first-order", adaptive_rho=1.0, with_lens=False,
    )
    phys.lens_mass[0].theta_E.to_static(0.6)
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        nsub=2,
        fixed_source_bbox=bbox,
        adapt_image=image.astype(np.float32),
    )
    assert model.preconditioner_type == "gmg"
    assert model.evidence_logdet == "slq"
    assert model._prepared.mapping is not None
    assert model._prepared.mapping[2] is None  # data_blocks skipped
    assert model._prepared.mapping[3] is not None  # d_lfull cached
    assert model._prepared.regularization is not None
    assert model._prepared.regularization[1] is None  # reg_blocks skipped
    assert model._prepared.slq_prior_diagonal.shape == (12**2,)

    def unexpected(*args, **kwargs):
        raise AssertionError("block or cached preparation was unexpectedly invoked")

    monkeypatch.setattr(model.sim_obj, "build_data_blocks", unexpected)
    monkeypatch.setattr(model.reg_builder, "block_matrices", unexpected)
    monkeypatch.setattr(slq_logdet, "_prior_cr_diagonal", unexpected)

    proposals = jnp.asarray([[-3.0], [-1.0]], dtype=jnp.float32)
    res = jax.jit(jax.vmap(model.evaluate))(proposals)
    assert bool(jnp.all(res.solver_info.converged))
    assert bool(jnp.all(jnp.isfinite(res.log_evidence)))
    # Determinism check (within float32 GPU atomic-add tolerance)
    res2 = jax.jit(jax.vmap(model.evaluate))(proposals)
    np.testing.assert_allclose(res.log_evidence, res2.log_evidence, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_operator_constructor_validates_preconditioner_and_slq_options():
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(n_src=8)
    base = dict(mask=mask, fixed_source_bbox=bbox)
    with pytest.raises(ValueError, match="preconditioner_type"):
        PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys, **base, preconditioner_type="unknown",
        )
    with pytest.raises(ValueError, match="evidence_logdet"):
        PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys, **base, evidence_logdet="unknown",
        )
    with pytest.raises(ValueError, match="slq_probing_stride"):
        PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys, **base, slq_probing_stride=0,
        )
    with pytest.raises(ValueError, match="slq_lanczos_steps"):
        PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys, **base, slq_lanczos_steps=0,
        )
    with pytest.raises(ValueError, match="slq_seed"):
        PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys, **base, slq_seed=True,
        )


@pytest.mark.unit
@pytest.mark.parametrize("n_src", [4, 8])
def test_operator_rejects_negative_slq_seed_on_every_grid(n_src):
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(n_src=n_src)
    with pytest.raises(ValueError, match="slq_seed must be a non-negative integer"):
        PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys, mask=mask, fixed_source_bbox=bbox,
            slq_seed=-1,
        )


@pytest.mark.unit
def test_second_order_bqr_prior_logdet_float32_matches_uniform_on_128x128():
    """Regression: 128x128 2nd-order float32 BQR prior logdet matches uniform strictly and smoothly."""
    image, noise, psf, dpix, mask, phys, _ = _make_problem(
        n_src=128, reg_type="second-order",
    )
    bbox = (-0.75, 0.75, -0.75, 0.75)
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
    )
    zeros = jnp.zeros((128, 128), dtype=jnp.float32)
    ld_none = float(model._slq_logdet._unit_logdet_r_f64)
    ld_ones = float(2.0 * jnp.sum(jnp.log(_prior_bqr_diagonal(zeros))))
    assert np.isfinite(ld_none)
    assert np.isfinite(ld_ones)
    # Strict absolute evidence-scale tolerance (within 0.2 logdet = 0.1 log-evidence).
    assert abs(ld_ones - ld_none) < 0.2

    # Continuous Float32 z-space BQR derivative across varying rho on 128x128 grid.
    u_raw = np.random.default_rng(1).uniform(size=(128, 128))
    u = jnp.asarray((u_raw - u_raw.min()) / (u_raw.max() - u_raw.min()), dtype=jnp.float32)

    def ld_of_rho(rho):
        d_z = jnp.exp(-rho * u) * 0.1
        diag = slq_block_factors.bqr_diagonal(factor_2nd_order_bqr(d_z))
        return 2.0 * jnp.sum(jnp.log(diag))

    vg = jax.jit(jax.value_and_grad(ld_of_rho))
    v0, g0 = vg(jnp.asarray(0.0, dtype=jnp.float32))
    v_small, g_small = vg(jnp.asarray(0.01, dtype=jnp.float32))
    assert np.isfinite(float(v0)) and np.isfinite(float(g0)) and float(g0) < 0.0
    assert np.isfinite(float(v_small)) and np.isfinite(float(g_small))
    np.testing.assert_allclose(float(v_small - v0), 0.01 * float(g0), rtol=2e-2, atol=0.1)


@pytest.mark.unit
@pytest.mark.slow
def test_second_order_bqr_prior_logdet_float32_extreme_rho_grad_finite():
    """Regression: float32 Cholesky fallback differentiates continuous jitter; BQR + static state stay exact at rho=15."""
    # Direct unit test on _cholesky_with_f32_fallback: A(t) = t * diag(4, -1e-7) at t = 2.
    eye2 = jnp.eye(2, dtype=jnp.float32)

    def chol_logdet(t):
        mat = t * jnp.asarray([[[4.0, 0.0], [0.0, -1e-7]]], dtype=jnp.float32)
        L = cholesky_with_f32_fallback(mat, eye2)
        return 2.0 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)))

    t0 = jnp.asarray(2.0, dtype=jnp.float32)
    v_c, g_c = jax.value_and_grad(chol_logdet)(t0)
    eps = jnp.asarray(1e-3, dtype=jnp.float32)
    g_fd = (chol_logdet(t0 + eps) - chol_logdet(t0 - eps)) / (2.0 * eps)
    assert np.isfinite(v_c) and np.isfinite(g_c)
    np.testing.assert_allclose(float(g_c), float(g_fd), rtol=2e-3, atol=2e-3)

    # Exact 128x128 rho=15 z-space stress test via Square-Root Block-QR.
    image, noise, psf, dpix, mask, phys, _ = _make_problem(
        n_src=128, reg_type="second-order",
    )
    bbox = (-0.75, 0.75, -0.75, 0.75)
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
    )
    u = jnp.asarray(np.random.default_rng(1).uniform(size=(128, 128)), dtype=jnp.float32)

    def ld_of_rho(rho):
        d_z = jnp.exp(-rho * (1.0 - u)) * 0.2
        diag = slq_block_factors.bqr_diagonal(factor_2nd_order_bqr(d_z))
        return 2.0 * jnp.sum(jnp.log(diag))

    v15, g15 = jax.value_and_grad(ld_of_rho)(jnp.asarray(15.0, dtype=jnp.float32))
    assert np.isfinite(v15) and np.isfinite(g15)
    assert float(g15) < 0.0

    # Verify prepare_prior_state populates uniform static BQR prior state ignoring passed scale.
    prior_state = model._slq_logdet.prepare_prior_state(
        jnp.exp(jnp.asarray(15.0, dtype=jnp.float32) * u.ravel()), dtype=jnp.float32,
    )
    prior_none = model._slq_logdet.prepare_prior_state(None, dtype=jnp.float32)
    assert isinstance(prior_state, SecondOrderPriorState)
    assert bool(jnp.all(jnp.isfinite(prior_state.bqr_diagonal) & (prior_state.bqr_diagonal > 0)))
    assert bool(jnp.isfinite(prior_state.prior_logdet))
    np.testing.assert_allclose(
        np.asarray(prior_state.bqr_diagonal), np.asarray(prior_none.bqr_diagonal), rtol=0.0, atol=0.0,
    )


@pytest.mark.unit
def test_e1_log_e1_vjp_matches_exact_across_floor_threshold():
    """Regression: Daleckii-Krein VJP is exact both for wide and ultra-close floor straddling."""
    with jax.experimental.enable_x64():
        # Case 1: wide straddling [1e-13, 2e-12] across floor = 1e-12.
        d_wide = jnp.asarray([1e-13, 2e-12], dtype=jnp.float64)

        def fn_wide(theta):
            c, s = jnp.cos(theta), jnp.sin(theta)
            R = jnp.asarray([[c, -s], [s, c]], dtype=jnp.float64)
            return e1_log_e1(R @ jnp.diag(d_wide) @ R.T)

        theta0 = jnp.asarray(np.pi / 4.0, dtype=jnp.float64)
        grad_ad = float(jax.grad(fn_wide)(theta0))
        eps = 1e-6
        grad_fd = float((fn_wide(theta0 + eps) - fn_wide(theta0 - eps)) / (2.0 * eps))
        np.testing.assert_allclose(grad_ad, np.log(2.0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-5, atol=1e-5)

        # Case 2: ultra-close straddling 1e-12 * (1 +- 5e-9) with off-diagonal perturbation.
        d_close = jnp.asarray([1e-12 * (1.0 - 5e-9), 1e-12 * (1.0 + 5e-9)], dtype=jnp.float64)
        c0 = 1.0 / np.sqrt(2.0)
        R0 = jnp.asarray([[c0, -c0], [c0, c0]], dtype=jnp.float64)
        base_T = R0 @ jnp.diag(d_close) @ R0.T
        perturb = R0 @ jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64) @ R0.T

        def fn_close(delta):
            return e1_log_e1(base_T + delta * perturb)

        g_close_ad = float(jax.grad(fn_close)(jnp.asarray(0.0, dtype=jnp.float64)))
        h = 1e-22
        g_close_fd = float((fn_close(h) - fn_close(-h)) / (2.0 * h))
        np.testing.assert_allclose(g_close_ad, -0.5e12, rtol=1e-6, atol=0.0)
        np.testing.assert_allclose(g_close_ad, g_close_fd, rtol=1e-3, atol=0.0)


@pytest.mark.unit
def test_probing_slq_early_convergence_grad_is_exact():
    """Regression: Lanczos early breakdown (w == 0) must keep finite exact gradients."""
    probe = jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)

    def fn(a):
        return probing_slq_trace_log(lambda v: a * v, probe, lanczos_steps=12, sum_mode=True)

    a0 = jnp.asarray(2.0, dtype=jnp.float32)
    val, grad = jax.value_and_grad(fn)(a0)
    assert np.isfinite(val) and np.isfinite(grad)
    np.testing.assert_allclose(float(val), np.log(2.0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(grad), 0.5, rtol=1e-5, atol=1e-5)

    # Also verify zero-norm probe does not inject NaN into gradients.
    probes_with_zero = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)

    def fn_zero(a):
        return probing_slq_trace_log(
            lambda v: a * v, probes_with_zero, lanczos_steps=12, sum_mode=True,
        )

    val_z, grad_z = jax.value_and_grad(fn_zero)(a0)
    assert np.isfinite(val_z) and np.isfinite(grad_z)
    np.testing.assert_allclose(float(val_z), np.log(2.0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(grad_z), 0.5, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_probing_slq_log_complement_keeps_sub_epsilon_residual_and_gradient():
    probes = jnp.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)

    def estimate(residual):
        return probing_slq_trace_log(
            lambda v: residual * v, probes, lanczos_steps=4, log_complement=True,
        )

    residual = 1e-8
    value, grad = jax.jit(jax.value_and_grad(estimate))(jnp.float32(residual))
    np.testing.assert_allclose(float(value), np.log1p(-residual), rtol=1e-6, atol=0)
    np.testing.assert_allclose(float(grad), -1.0 / (1.0 - residual), rtol=1e-6, atol=0)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type, expected_chunk", [
    ("first-order", 4), ("second-order", 2),
])
def test_slq_objective_provenance_tracks_slq_settings_and_preconditioner(reg_type, expected_chunk):
    """Regression: changing SLQ settings or preconditioner invalidates stage cache."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(n_src=10, reg_type=reg_type)
    phys.lens_mass[0].theta_E.prior_type = "uniform"
    phys.lens_mass[0].theta_E.prior_settings = (0.2, 1.5)
    phys.lens_mass[0].theta_E.limits = (0.2, 1.5)
    phys.source_light[0].log_lambda_reg.prior_type = "uniform"
    phys.source_light[0].log_lambda_reg.prior_settings = (-8.0, 2.0)
    phys.source_light[0].log_lambda_reg.limits = (-8.0, 2.0)
    base_kw = dict(
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
        preconditioner_type="gmg",
        slq_probing_stride=4,
        slq_lanczos_steps=12,
        slq_seed=42,
    )

    def make_obj(**overrides):
        kw = {**base_kw, **overrides}
        m = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            **kw,
        )
        return pixelized_objective_provenance(m, sampling={"vectorized": True})

    obj_base = make_obj()
    expected = {"probing_stride": 4, "lanczos_steps": 12, "seed": 42}
    if reg_type == "second-order":
        expected["factorization"] = "cyclic_reduction_qr_fallback"
    assert obj_base["evidence_slq"] == expected
    assert obj_base["solver"]["preconditioner_type"] == "gmg"
    assert obj_base["sampling"]["vectorized_chunk_size"] == expected_chunk

    cached = {"extra": {"objective": obj_base}}
    assert matching_pixelized_checkpoint(cached, make_obj(), "m0") is cached

    # Each individual SLQ or preconditioner change must miss the cached checkpoint.
    for change in (
        {"slq_seed": 99},
        {"slq_probing_stride": 3},
        {"slq_lanczos_steps": 16},
        {"preconditioner_type": "block"},
    ):
        obj_diff = make_obj(**change)
        assert obj_diff["fingerprint"] != obj_base["fingerprint"]
        assert matching_pixelized_checkpoint(cached, obj_diff, "m0") is None


@pytest.mark.integration
@pytest.mark.parametrize("reg_type, expected_chunk, expected_stride, expected_steps", [
    ("first-order", 4, 3, 12),
    pytest.param("second-order", 2, 3, 8, marks=pytest.mark.slow),
    pytest.param("zero-order", 4, 4, 12, marks=pytest.mark.slow),
])
def test_make_likelihood_defaults_to_bounded_chunks_for_slq_and_allows_override(
    monkeypatch, reg_type, expected_chunk, expected_stride, expected_steps,
):
    """Regression: vectorized SLQ defaults to bounded chunks and honors explicit overrides."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(n_src=7, reg_type=reg_type)
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
    )
    assert default_vectorized_chunk_size(model) == expected_chunk
    assert model.slq_probing_stride == expected_stride
    assert model._slq_logdet._stride == expected_stride
    assert model.slq_lanczos_steps == expected_steps
    assert model._slq_logdet._lanczos_steps == expected_steps
    recorded = []
    real_map = jax.lax.map

    def spy_map(f, xs, batch_size=None):
        # Observe only the outer map over proposals. SLQ also maps designs,
        # and a mixed chunk may map individual evidence branches.
        if getattr(f, "__name__", "") == "loglike_fn":
            recorded.append(batch_size)
        return real_map(f, xs, batch_size=batch_size)

    monkeypatch.setattr(jax.lax, "map", spy_map)
    theta0 = model.get_values("flat").astype(jnp.float32)
    points = jnp.stack([theta0 + jnp.asarray([0.002 * i, 0.05 * i], dtype=jnp.float32) for i in range(5)])

    ll_default = make_likelihood(model, vectorized=True)
    scalar_vals = np.asarray([ll_default(pt) for pt in points], dtype=np.float32)
    out_default = np.asarray(ll_default(points))
    assert recorded == [None if expected_chunk == 1 else expected_chunk]
    assert out_default.shape == (5,)
    assert np.all(np.isfinite(out_default))
    np.testing.assert_allclose(out_default, scalar_vals, rtol=1e-4, atol=1e-3)

    recorded.clear()
    override_chunk = 3 if expected_chunk == 2 else 2
    ll_override = make_likelihood(model, vectorized=True, vectorized_chunk_size=override_chunk)
    out_override = np.asarray(ll_override(points))
    assert recorded == [override_chunk]
    np.testing.assert_allclose(out_override, out_default, rtol=1e-4, atol=1e-3)


@pytest.mark.integration
def test_first_order_likelihood_batch_only_executes_selected_slq_branch(monkeypatch):
    model = _make_one_observed_pixel(8, "first-order", 1.0, np.float32)
    calls = []

    def correction(g_fwd, g_adj, probes, steps, u_size):
        value = jnp.sum(g_fwd(probes[0]))
        jax.debug.callback(lambda _: calls.append("gk"), value)
        return value

    def complement(matvec, probes, steps, *, log_complement):
        assert log_complement
        value = jnp.sum(matvec(probes[0]))
        jax.debug.callback(lambda _: calls.append("residual"), value)
        return value

    monkeypatch.setattr(slq_logdet, "probing_gk_slq_trace_log", correction)
    monkeypatch.setattr(slq_logdet, "probing_slq_trace_log", complement)
    score = make_likelihood(model, vectorized=True, vectorized_chunk_size=2)
    for strengths, expected in (
        ([-8.0, -7.0], ["gk", "gk"]),
        ([9.0, 10.0], ["residual", "residual"]),
        ([-8.0, 10.0], ["gk", "residual"]),
    ):
        theta = jnp.asarray(strengths, dtype=jnp.float32)[:, None]
        expected_values = [score(point) for point in theta]
        calls.clear()
        actual = np.asarray(score(theta))
        jax.effects_barrier()
        np.testing.assert_allclose(actual, expected_values, rtol=1e-5, atol=1e-5)
        assert sorted(calls) == sorted(expected)


@pytest.mark.integration
@pytest.mark.slow
def test_second_order_slq_uses_cr_then_qr_only_when_needed(monkeypatch, request):
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(n_src=9, reg_type="second-order")
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32), noise.astype(np.float32), psf.astype(np.float32),
        dpix, phys, mask=mask, fixed_source_bbox=bbox,
    )
    strength = [p.name for p in model.get_dynamic_params()].index("log_lambda_reg")
    normal = model.get_values("flat").astype(jnp.float32).at[strength].set(-9.0)
    # The moderately regularized tail requires the residual certificate.
    tails = [normal.at[strength].set(log_lambda) for log_lambda in (-3.0, 25.0)]
    qr_calls = []
    original_qr = slq_logdet.factor_2nd_order_bqr

    def spy_bqr(d, **kwargs):
        jax.debug.callback(lambda _: qr_calls.append(1), jnp.max(d))
        return original_qr(d, **kwargs)

    monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
    fast_score = float(jax.jit(model)(normal))
    jax.effects_barrier()
    assert np.isfinite(fast_score) and fast_score > -1e9
    assert not qr_calls

    original_cr = slq_logdet.try_second_order_cr

    def failed_cr(d):
        return original_cr(-d - 1000.0)

    monkeypatch.setattr(slq_logdet, "try_second_order_cr", failed_cr)
    # Invalidate the trace of the custom VJP so it sees the injected failure.
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)
    fallback_fn = jax.jit(lambda theta: model(theta))
    fallback_score = float(fallback_fn(normal))
    jax.effects_barrier()
    assert np.isfinite(fallback_score) and fallback_score > -1e9
    assert qr_calls
    qr_calls.clear()

    floor = fallback_score - 10.0
    score = make_likelihood(model, vectorized=True, vectorized_chunk_size=3, evidence_floor=floor)
    proposals = jnp.stack((normal, *tails))
    actual = np.asarray(score(proposals))
    jax.effects_barrier()
    np.testing.assert_allclose(actual[0], fallback_score, atol=2e-4)
    np.testing.assert_array_equal(actual[1:], -1e10)
    assert qr_calls == [1]

    grad = jax.jit(jax.vmap(jax.grad(lambda theta: model(theta, evidence_floor=floor))))
    gradients = np.asarray(grad(proposals))
    assert np.all(np.isfinite(gradients[0]))
    np.testing.assert_array_equal(gradients[1:], 0.0)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("reg_type, log_scale", [("first-order", 8.0), ("second-order", 2.0)])
def test_slq_is_invariant_to_common_precision_scale(reg_type, log_scale):
    """A nonempty, prior-dominated map preserves the same fixed-probe estimate."""
    def logdet_ratio(ll, dtype):
        with jax.experimental.enable_x64(dtype == np.float64):
            sigma = np.exp(-ll / 2)
            model = _make_one_observed_pixel(128, reg_type, sigma, dtype)
            result = jax.jit(model.evaluate)(jnp.asarray([ll], dtype=dtype))
            assert bool(result.solver_info.converged)
            assert int(result.solver_info.n_iter) == 0
            return -2.0 * (float(result.log_evidence) + np.log(sigma) + 0.5 * np.log(2 * np.pi))

    # Powers of two isolate subtraction of the unscaled determinants. The
    # other scales also exercise roundoff in the preconditioned probe operator.
    scales = (-log_scale, -np.log(4.0), 0.0, np.log(4.0), log_scale)
    ratios = np.asarray([logdet_ratio(ll, np.float32) for ll in scales])
    np.testing.assert_allclose(ratios, ratios[2], rtol=0.0, atol=1e-3)
    np.testing.assert_allclose(ratios, logdet_ratio(0.0, np.float64), rtol=0.0, atol=1e-3)


@pytest.mark.integration
@pytest.mark.slow
def test_second_order_slq_empty_map_and_near_zero_curvature_f32():
    """Regression: full GMG+SLQ evidence is exact on empty maps and near-zero curvature."""
    # 1. Exact analytical empty-map test: 8x8 zero image, unit noise, all rays outside
    #    128x128 second-order source box -> exact log-evidence = -32 * log(2 * pi),
    #    independent of log_lambda_reg, converging in 0 PCG steps under jax.jit.
    n_img = 8
    image = np.zeros((n_img, n_img), dtype=np.float32)
    noise = np.ones((n_img, n_img), dtype=np.float32)
    psf = np.zeros((3, 3), dtype=np.float32)
    psf[1, 1] = 1.0
    dpix = 0.05
    sie = SIE(theta_E=ParamU("theta_E", 1.0), e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    src = PixelizedSourceModel(
        n=128,
        log_lambda_reg=ParamU("log_lambda_reg", 0.0),
        regularization_type="second-order",
        interpolation="cubic_hermite",
        adaptive_reg_rho=5.5,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    bbox = (10.0, 11.5, 10.0, 11.5)
    model = PixelizedImageProbModelOperator(
        image,
        noise,
        psf,
        dpix,
        phys,
        fixed_source_bbox=bbox,
        adapt_image=np.ones((n_img, n_img), dtype=np.float32),
        preconditioner_type="gmg",
        evidence_logdet="slq",
    )
    eval_jit = jax.jit(model.evaluate)
    exact_ev = -0.5 * (n_img * n_img) * np.log(2.0 * np.pi)
    evs = []
    for ll in (-1.0, 0.0, 1.0):
        res = eval_jit(jnp.asarray([ll], dtype=jnp.float32))
        assert bool(res.solver_info.converged)
        assert not bool(res.solver_info.failed)
        assert int(res.solver_info.n_iter) == 0
        assert float(res.solver_info.residual_norm) == 0.0
        ev = float(res.log_evidence)
        evs.append(ev)
        np.testing.assert_allclose(ev, exact_ev, rtol=0.0, atol=0.05)
    assert abs(evs[2] - evs[0]) < 0.05

    # 2. Near-zero data curvature on 32x32 second-order float32 vs float64 reference.
    image32, noise32, psf32, dpix32, mask32, phys32, bbox32 = _make_problem(
        n_src=32, reg_type="second-order", adaptive_rho=5.5,
    )
    big_noise = np.full_like(noise32, 1e3)  # D_lfull ~ 1e-6 (near-zero curvature)
    model32 = PixelizedImageProbModelOperator(
        image32.astype(np.float32),
        big_noise.astype(np.float32),
        psf32.astype(np.float32),
        dpix32,
        phys32,
        mask=mask32,
        fixed_source_bbox=bbox32,
        adapt_image=image32.astype(np.float32),
        preconditioner_type="gmg",
        evidence_logdet="slq",
    )
    theta32 = model32.get_values("flat").astype(jnp.float32)
    ev32 = float(jax.jit(model32)(theta32))
    with jax.experimental.enable_x64():
        model64 = PixelizedImageProbModelOperator(
            image32.astype(np.float64),
            big_noise.astype(np.float64),
            psf32.astype(np.float64),
            dpix32,
            phys32,
            mask=mask32,
            fixed_source_bbox=bbox32,
            adapt_image=image32.astype(np.float64),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        ev64 = float(jax.jit(model64)(theta32.astype(jnp.float64)))
    np.testing.assert_allclose(ev32, ev64, rtol=0.0, atol=0.05)

    # 3. _compress_row_sqrt VJP stays finite and exact when d_row contains exact zeros.
    with jax.experimental.enable_x64():
        n_r = 6
        lx = jnp.eye(n_r, dtype=jnp.float64) * 2.0
        lx = lx.at[:-1, 1:].add(-0.5 * jnp.eye(n_r - 1, dtype=jnp.float64))
        d0 = jnp.asarray([0.0, 0.5, 0.0, 1.2, 0.0, 0.3], dtype=jnp.float64)
        v_dir = jnp.asarray([1.0, 0.2, 0.7, -0.1, 0.4, 0.3], dtype=jnp.float64)

        def loss_d(t):
            R = compress_row_sqrt(d0 + t * v_dir, lx)
            return jnp.sum(jnp.log(jnp.abs(jnp.diag(R)))) + 0.1 * jnp.sum(R * R)

        g_ad = float(jax.grad(loss_d)(jnp.asarray(0.0, dtype=jnp.float64)))
        eps = 1e-6
        # Right-hand derivative at d_i = 0 (d0 + eps*v_dir >= 0 for positive v_dir on zeros)
        g_fd = float((loss_d(eps) - loss_d(0.0)) / eps)
        assert np.isfinite(g_ad)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-4)


@pytest.mark.integration
def test_zero_order_slq_single_pixel_weak_reg_f32_exact_and_monotone():
    """Regression: zero-order Golub-Kahan SLQ preserves Float32 accuracy and ranking at weak reg."""
    n_img = 3
    image = np.zeros((n_img, n_img), dtype=np.float32)
    noise = np.full((n_img, n_img), 0.01, dtype=np.float32)
    mask = np.ones((n_img, n_img), dtype=bool)
    mask[1, 1] = False
    psf = np.zeros((3, 3), dtype=np.float32)
    psf[1, 1] = 1.0
    dpix = 0.1

    sie = SIE(theta_E=ParamU("theta_E", 0.0), e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    src = PixelizedSourceModel(
        n=8,
        log_lambda_reg=ParamU("log_lambda_reg", -8.0),
        regularization_type="zero-order",
        interpolation="bilinear",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    bbox = (-0.7, 0.7, -0.7, 0.7)

    model = PixelizedImageProbModelOperator(
        image,
        noise,
        psf,
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        preconditioner_type="gmg",
        evidence_logdet="slq",
    )
    eval_jit = jax.jit(model.evaluate)
    evs = []
    for ll in (-8.0, -10.0, -12.0):
        res = eval_jit(jnp.asarray([ll], dtype=jnp.float32))
        assert bool(res.solver_info.converged)
        ev = float(res.log_evidence)
        exact = -0.5 * np.log(2.0 * np.pi * (0.01**2 + 1.0 / (4.0 * np.exp(ll))))
        np.testing.assert_allclose(ev, exact, rtol=0.0, atol=1e-3)
        evs.append(ev)
    # Strict monotone ordering matches exact evidence (-8 > -10 > -12).
    assert evs[0] > evs[1] > evs[2]

    # Verify _e1_log_svd and probing_gk_slq_trace_log VJP on repeated / straddling singular values.
    with jax.experimental.enable_x64():
        d_s = jnp.asarray([1e-13, 2e-12], dtype=jnp.float64)

        def fn_svd(theta):
            c, s = jnp.cos(theta), jnp.sin(theta)
            R = jnp.asarray([[c, -s], [s, c]], dtype=jnp.float64)
            return e1_log_svd(jnp.diag(d_s) @ R.T)

        theta0 = jnp.asarray(np.pi / 4.0, dtype=jnp.float64)
        g_ad = float(jax.grad(fn_svd)(theta0))
        eps = 1e-6
        g_fd = float((fn_svd(theta0 + eps) - fn_svd(theta0 - eps)) / (2.0 * eps))
        assert np.isfinite(g_ad)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-5)

        probe = jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
        v_gk, g_gk = jax.value_and_grad(
            lambda a: probing_gk_slq_trace_log(
                lambda v: a * v, lambda u: a * u, probe, lanczos_steps=8, u_size=4,
            )
        )(jnp.asarray(2.0, dtype=jnp.float64))
        np.testing.assert_allclose(float(v_gk), 2.0 * np.log(2.0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(g_gk), 1.0, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_slq_uses_diff_identity_on_real_simulator(reg_type, monkeypatch):
    """Regression: real PixelizedLensOperator executes the data-forward/adjoint SLQ path."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(n_src=10, reg_type=reg_type)
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        preconditioner_type="gmg",
        evidence_logdet="slq",
    )
    sim = model._slq_logdet._simulator
    assert hasattr(sim, "apply_source_data_forward")
    assert hasattr(sim, "apply_source_data_adjoint")

    calls = {"fwd": 0, "adj": 0}
    orig_fwd = sim.apply_source_data_forward
    orig_adj = sim.apply_source_data_adjoint

    def spy_fwd(*args, **kwargs):
        calls["fwd"] += 1
        return orig_fwd(*args, **kwargs)

    def spy_adj(*args, **kwargs):
        calls["adj"] += 1
        return orig_adj(*args, **kwargs)

    monkeypatch.setattr(sim, "apply_source_data_forward", spy_fwd)
    monkeypatch.setattr(sim, "apply_source_data_adjoint", spy_adj)
    theta = model.get_values("flat").astype(jnp.float32)
    val = float(model(theta))
    assert np.isfinite(val)
    assert calls["fwd"] >= 1 and calls["adj"] >= 1


@pytest.mark.unit
def test_probing_gk_breakdown_below_eps_records_correct_alpha():
    """Regression: tiny-but-nonzero GK alpha coefficients reach the bidiagonal.

    G = diag(1e-13, 1) with z = e1 yields alpha[0] = 1e-13, below the eps = 1e-12
    continuation threshold; the recorded coefficient still gives the exact
    logarithm and derivative. Exact-zero cases keep the backward pass finite.
    """
    with jax.experimental.enable_x64():
        d = jnp.asarray([1e-13, 1.0], dtype=jnp.float64)
        probe = jnp.asarray([[1.0, 0.0]], dtype=jnp.float64)
        val = probing_gk_slq_trace_log(
            lambda v: d * v, lambda u: d * u, probe, lanczos_steps=2, u_size=2,
        )
        np.testing.assert_allclose(float(val), 2.0 * np.log(1e-13), rtol=1e-9, atol=1e-9)

        def score(log_strength):
            diagonal = jnp.stack([jnp.exp(log_strength), jnp.ones_like(log_strength)])
            return probing_gk_slq_trace_log(
                lambda v: diagonal * v, lambda u: diagonal * u, probe, lanczos_steps=2, u_size=2,
            )

        np.testing.assert_allclose(float(jax.grad(score)(jnp.log(d[0]))), 2.0, rtol=1e-9)

        # Zero probe: value exactly zero and gradient finite.
        zero_probe = jnp.zeros((1, 2), dtype=jnp.float64)
        z_val, z_grad = jax.value_and_grad(
            lambda t: probing_gk_slq_trace_log(
                lambda v: t * v, lambda u: t * u, zero_probe, lanczos_steps=2, u_size=2,
            )
        )(jnp.asarray(2.0, dtype=jnp.float64))
        assert float(z_val) == 0.0
        assert np.isfinite(float(z_grad))

        # Exact-zero operator at theta = 0: backward pass stays finite.
        _, o_grad = jax.value_and_grad(
            lambda t: probing_gk_slq_trace_log(
                lambda v: t * v, lambda u: t * u, probe, lanczos_steps=2, u_size=2,
            )
        )(jnp.asarray(0.0, dtype=jnp.float64))
        assert np.isfinite(float(o_grad))


@pytest.mark.integration
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_order_slq_below_singular_floor_matches_analytic(dtype):
    sigma = 0.001
    with jax.experimental.enable_x64(dtype == np.float64):
        model = _make_one_observed_pixel(8, "zero-order", sigma, dtype)
        evaluate = jax.jit(model.evaluate)
        gradient = jax.jit(jax.grad(model))
        for ll in (-50.0, -60.0, -80.0):
            theta = jnp.asarray([ll], dtype=dtype)
            result = evaluate(theta)
            grad = float(gradient(theta)[0])
            assert bool(result.solver_info.converged)
            total_variance = sigma**2 + 0.25 / np.exp(ll)
            np.testing.assert_allclose(
                float(result.log_evidence), -0.5 * np.log(2 * np.pi * total_variance), atol=2e-4, rtol=0,
            )
            np.testing.assert_allclose(grad, 0.5 * (1.0 - sigma**2 / total_variance), atol=2e-4, rtol=0)


@pytest.mark.integration
@pytest.mark.parametrize(
    "gk_steps,sigma",
    [
        pytest.param(12, 0.001, id="12-1e-3"),
        pytest.param(24, 1e-5, id="24-1e-5"),
        pytest.param(48, 1e-6, id="48-1e-6"),
        pytest.param(12, 1e-5, id="12-1e-5", marks=pytest.mark.slow),
        pytest.param(12, 1e-6, id="12-1e-6", marks=pytest.mark.slow),
        pytest.param(24, 0.001, id="24-1e-3", marks=pytest.mark.slow),
        pytest.param(24, 1e-6, id="24-1e-6", marks=pytest.mark.slow),
        pytest.param(48, 0.001, id="48-1e-3", marks=pytest.mark.slow),
        pytest.param(48, 1e-5, id="48-1e-5", marks=pytest.mark.slow),
    ],
)
def test_zero_order_slq_resolves_rank_one_across_noise_scales(gk_steps, sigma):
    """Noise-only pixels leave the determinant rank one across precisions and budgets."""
    dtype = np.float32
    with jax.experimental.enable_x64(False):
        image = np.zeros((7, 7), dtype=dtype)
        src = PixelizedSourceModel(
            n=8, log_lambda_reg=ParamU("log_lambda_reg", 0.0),
            regularization_type="zero-order", interpolation="bilinear",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        src.log_lambda_reg.to_dynamic()
        phys = PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[src], lens_light=[])
        options = {} if gk_steps == 48 else {"slq_lanczos_steps": gk_steps // 4}
        model = PixelizedImageProbModelOperator(
            image, np.full_like(image, sigma), np.ones((1, 1), dtype=dtype), 0.1, phys,
            mask=np.zeros_like(image, dtype=bool), fixed_source_bbox=(-0.05, 0.05, -0.05, 0.05),
            **options,
        )
        assert model.data_1d.size == 49 and 4 * model.slq_lanczos_steps == gk_steps
        score = jax.jit(model.evaluate)
        gradient = jax.jit(jax.grad(model))
        for ll in (-9.0, -8.5):
            theta = jnp.asarray([ll], dtype=dtype)
            result = score(theta)
            grad = float(gradient(theta)[0])
            assert bool(result.solver_info.converged)
            ratio = 0.25 / (np.exp(ll) * sigma**2)
            expected = -0.5 * (49 * np.log(2 * np.pi * sigma**2) + np.log1p(ratio))
            np.testing.assert_allclose(float(result.log_evidence), expected, rtol=0, atol=1.5e-4)
            np.testing.assert_allclose(grad, 0.5 * ratio / (1.0 + ratio), rtol=0, atol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize("central_crop", [False, True])
def test_zero_order_exact_source_support_with_psf_and_nonuniform_noise(central_crop):
    ll = -9.0
    image = np.zeros((7, 7), dtype=np.float32)
    noise = np.linspace(0.8e-6, 1.2e-6, image.size, dtype=np.float32).reshape(image.shape)
    psf = np.outer([0.25, 0.5, 0.25], [0.25, 0.5, 0.25]).astype(np.float32)
    mask = np.full_like(image, central_crop, dtype=bool)
    mask[1:6, 1:6] = False
    with jax.experimental.enable_x64(False):
        src = PixelizedSourceModel(
            n=12, log_lambda_reg=ParamU("log_lambda_reg", ll), regularization_type="zero-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        src.log_lambda_reg.to_dynamic()
        phys = PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[src], lens_light=[])
        model = PixelizedImageProbModelOperator(
            image, noise, psf, 0.1, phys, mask=mask, fixed_source_bbox=(-0.05, 0.05, -0.05, 0.05),
        )
        assert np.count_nonzero(np.asarray(model._prepared.mapping[3])) == 4
        theta = jnp.asarray([ll], dtype=jnp.float32)
        result = jax.jit(model.evaluate)(theta)
        grad = float(jax.jit(jax.grad(model))(theta)[0])
        assert bool(result.solver_info.converged)

    noise = noise.astype(np.float64)
    weighted_psf = psf.astype(np.float64) / noise[2:5, 2:5]
    ratio = 0.25 * np.exp(-ll) * np.sum(weighted_psf**2)
    expected = -0.5 * (np.log(2 * np.pi * noise[~mask]**2).sum() + np.log1p(ratio))
    np.testing.assert_allclose(float(result.log_evidence), expected, rtol=0, atol=1.5e-4)
    np.testing.assert_allclose(grad, 0.5 * ratio / (1.0 + ratio), rtol=0, atol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize(
    "gk_steps",
    [
        12,
        pytest.param(24, marks=pytest.mark.slow),
        pytest.param(48, marks=pytest.mark.slow),
    ],
)
def test_zero_order_gk_stops_at_the_identity_on_many_active_nodes(gk_steps):
    ll = -9.0
    image = np.zeros((8, 8), dtype=np.float32)
    noise = np.linspace(0.9e-3, 1.2e-3, image.size, dtype=np.float32).reshape(image.shape)
    with jax.experimental.enable_x64(False):
        src = PixelizedSourceModel(
            n=10, log_lambda_reg=ParamU("log_lambda_reg", ll), regularization_type="zero-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        src.log_lambda_reg.to_dynamic()
        phys = PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[src], lens_light=[])
        model = PixelizedImageProbModelOperator(
            image, noise, np.ones((1, 1), dtype=np.float32), 1.0, phys,
            fixed_source_bbox=(-4.5, 4.5, -4.5, 4.5), slq_lanczos_steps=gk_steps // 4,
        )
        assert np.count_nonzero(np.asarray(model._prepared.mapping[3])) == 64
        theta = jnp.asarray([ll], dtype=jnp.float32)
        result = jax.jit(model.evaluate)(theta)
        grad = float(jax.jit(jax.grad(model))(theta)[0])
        assert bool(result.solver_info.converged)

    noise = noise.astype(np.float64)
    ratios = np.exp(-ll) / noise**2
    expected = -0.5 * np.sum(np.log(2 * np.pi * noise**2) + np.log1p(ratios))
    np.testing.assert_allclose(float(result.log_evidence), expected, rtol=0, atol=2e-4)
    np.testing.assert_allclose(grad, 0.5 * np.sum(ratios / (1.0 + ratios)), rtol=0, atol=2e-4)


@pytest.mark.integration
@pytest.mark.parametrize(
    "sigma, ordinary_ll, unresolved_ll",
    [
        (0.001, -10.0, -65.0),
        pytest.param(1e-6, 8.0, -9.0, marks=pytest.mark.slow),
    ],
)
def test_zero_order_slq_marks_unresolved_approximation_invalid(sigma, ordinary_ll, unresolved_ll):
    with jax.experimental.enable_x64(False):
        image, _, psf, dpix, mask, phys, bbox = _make_problem(n_src=8, reg_type="zero-order")
        model = PixelizedImageProbModelOperator(
            np.zeros_like(image, dtype=np.float32), np.full_like(image, sigma, dtype=np.float32),
            psf.astype(np.float32), dpix, phys, mask=mask, fixed_source_bbox=bbox,
        )
        assert model.data_1d.size > 36
        ordinary, ordinary_diagnostics = model.evaluate_with_diagnostics(
            jnp.asarray([0.6, ordinary_ll], dtype=jnp.float32),
        )
        assert bool(ordinary.solver_info.converged)
        assert ordinary_diagnostics.evidence_valid
        result, diagnostics = model.evaluate_with_diagnostics(
            jnp.asarray([0.6, unresolved_ll], dtype=jnp.float32),
        )
        assert bool(result.solver_info.converged)
        assert not diagnostics.evidence_valid
        assert float(result.log_evidence) == -1e10


@pytest.mark.integration
@pytest.mark.parametrize(
    "n_src, reg_type, noise_sigma, log_lambdas, tol",
    [
        pytest.param(8, "second-order", 0.01, (-14.0, -16.0), 0.05, marks=pytest.mark.slow),
        pytest.param(8, "first-order", 0.001, (-8.0, -10.0, -12.0), 0.05, marks=pytest.mark.slow),
        (4, "zero-order", 0.01, (-10.0, -12.0), 0.001),
        pytest.param(6, "zero-order", 0.01, (-10.0, -12.0), 0.001, marks=pytest.mark.slow),
        pytest.param(8, "zero-order", 0.01, (-10.0, -12.0), 0.001, marks=pytest.mark.slow),
        pytest.param(
            4, "zero-order", 0.001, (-75.0, -77.0, -80.0), 0.001, id="tiny-extreme",
        ),
    ],
)
def test_single_pixel_slq_weak_reg_matches_analytic(
    n_src, reg_type, noise_sigma, log_lambdas, tol,
):
    """Regression: SLQ/tiny-exact evidence matches the analytic single-pixel reference."""
    n_img = 5
    image = np.zeros((n_img, n_img), dtype=np.float32)
    noise = np.full((n_img, n_img), noise_sigma, dtype=np.float32)
    mask = np.ones((n_img, n_img), dtype=bool)
    mask[2, 2] = False
    psf = np.ones((1, 1), dtype=np.float32)
    dpix = 0.1

    sie = SIE(theta_E=ParamU("theta_E", 0.0), e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    src = PixelizedSourceModel(
        n=n_src,
        log_lambda_reg=ParamU("log_lambda_reg", log_lambdas[0]),
        regularization_type=reg_type,
        interpolation="bilinear",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    bbox = (-0.7, 0.7, -0.7, 0.7)

    model = PixelizedImageProbModelOperator(
        image,
        noise,
        psf,
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        preconditioner_type="gmg",
        evidence_logdet="slq",
    )

    # Analytic reference: zero image, one observed pixel with design row w
    # (0.25 on the four central nodes), prior precision lambda * R.
    # logE = -0.5 * log(2 * pi * (sigma^2 + w^T R^{-1} w / lambda)).
    with jax.experimental.enable_x64():
        reg = FiniteDifferenceRegularization(n_src, reg_type, adaptive_reg_weighting_scheme="node")
        r_dense = np.asarray(reg.matrix(scale=None, dtype=jnp.float64), dtype=np.float64)
    w_2d = np.zeros((n_src, n_src), dtype=np.float64)
    w_2d[n_src // 2 - 1 : n_src // 2 + 1, n_src // 2 - 1 : n_src // 2 + 1] = 0.25
    w = w_2d.ravel()
    c_ref = float(w @ np.linalg.solve(r_dense, w))
    sigma2 = noise_sigma**2

    def exact_evidence(ll):
        return -0.5 * np.log(2.0 * np.pi * (sigma2 + c_ref / np.exp(ll)))

    def exact_grad(ll):
        return 0.5 * (c_ref / np.exp(ll)) / (sigma2 + c_ref / np.exp(ll))

    eval_jit = jax.jit(model.evaluate)
    evs = []
    for ll in log_lambdas:
        res = eval_jit(jnp.asarray([ll], dtype=jnp.float32))
        assert bool(res.solver_info.converged)
        assert not bool(res.solver_info.failed)
        ev = float(res.log_evidence)
        assert abs(ev - exact_evidence(ll)) < tol
        evs.append(ev)
    # Strict descending ordering matches exact evidence (weaker reg is worse).
    assert all(evs[i] > evs[i + 1] for i in range(len(evs) - 1))

    # Gradient at the weakest regularization point matches the analytic derivative.
    ll_weak = log_lambdas[-1]
    grad_tol = 0.001 if reg_type == "zero-order" else 0.03
    g_ev = float(jax.jit(jax.grad(model))(jnp.asarray([ll_weak], dtype=jnp.float32))[0])
    assert abs(g_ev - exact_grad(ll_weak)) < grad_tol


def _tiny_zero_order_logdet(log_lam, rows):
    sim = SimpleNamespace(source_n=4, n_source_pixels=16, reg_type="zero-order")
    reg = FiniteDifferenceRegularization(4, "zero-order", adaptive_reg_weighting_scheme="node")
    bbox = (-0.7, 0.7, -0.7, 0.7)
    reg_data = reg.make_reg_data(scale=None)
    estimator = ProbingSLQLogdet(sim, reg, jnp.ones(rows.shape[0], dtype=rows.dtype))
    estimator._fixed_whitened_design = rows
    return estimator(None, None, bbox, reg_data, jnp.exp(log_lam), None, log_lambda=log_lam)


@pytest.mark.unit
@pytest.mark.parametrize("amplitude", [256.0, 250.0])
def test_tiny_exact_design_preserves_nearly_parallel_independent_rows(amplitude):
    ll = -32.0
    delta = 2.0**-22
    block = (amplitude * np.array([[1.0, 1.0], [1.0 + delta, 1.0 - delta]])).astype(np.float32)
    design = np.pad(block, ((0, 0), (0, 14)))
    block64 = block.astype(np.float64)
    trace_over_lam = np.sum(block64**2) * np.exp(-ll)
    determinant = block64[0, 0] * block64[1, 1] - block64[0, 1] * block64[1, 0]
    det_over_lam_squared = (determinant * np.exp(-ll))**2
    ratio = 1.0 + trace_over_lam + det_over_lam_squared

    with jax.experimental.enable_x64(False):
        value, (strength_grad, design_grad) = jax.jit(jax.value_and_grad(_tiny_zero_order_logdet, argnums=(0, 1)))(
            jnp.float32(ll), jnp.asarray(design),
        )

    np.testing.assert_allclose(float(value), np.log(ratio), atol=1e-3, rtol=0)
    expected_grad = -(trace_over_lam + 2.0 * det_over_lam_squared) / ratio
    np.testing.assert_allclose(float(strength_grad), expected_grad, atol=1e-5, rtol=0)
    u, s, vt = np.linalg.svd(design.astype(np.float64), full_matrices=False)
    expected_design_grad = (u * (2.0 * s / (np.exp(ll) + s**2))) @ vt
    np.testing.assert_allclose(design_grad, expected_design_grad, rtol=1e-3, atol=1e-5)


@pytest.mark.unit
def test_tiny_exact_design_preserves_nullspace_of_distinct_dependent_rows():
    # The third row is an exactly representable linear combination of two
    # distinct rows. Rounding a previous pivot update can manufacture a mode.
    first, second = np.random.default_rng(745).integers(100, 425, size=(2, 16)).astype(np.float32)
    rows = np.stack([first, second, 3.0 * first + 5.0 * second])
    ll = -32.0
    s = np.linalg.svd(rows.astype(np.float64), compute_uv=False)[:2]
    ratios = s**2 * np.exp(-ll)
    with jax.experimental.enable_x64(False):
        value, grad = jax.jit(jax.value_and_grad(_tiny_zero_order_logdet))(jnp.float32(ll), jnp.asarray(rows))

    np.testing.assert_allclose(float(value), np.log1p(ratios).sum(), atol=1e-4, rtol=0)
    np.testing.assert_allclose(float(grad), -np.sum(ratios / (1.0 + ratios)), atol=1e-5, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("repeats, strong, weak", [(1, 1.0, 2e-8), (3, 250.0, 2e-9)])
def test_tiny_exact_design_keeps_a_small_independent_direction(repeats, strong, weak):
    sim = SimpleNamespace(source_n=4, n_source_pixels=16, reg_type="zero-order")
    reg = FiniteDifferenceRegularization(4, "zero-order", adaptive_reg_weighting_scheme="node")
    bbox = (-0.7, 0.7, -0.7, 0.7)
    reg_data = reg.make_reg_data(scale=None)
    ll = -49.0
    design = jnp.zeros((repeats + 1, 16), dtype=jnp.float32).at[:repeats, :4].set(strong)
    design = design.at[-1, :2].set(jnp.asarray([weak, -weak], dtype=jnp.float32))
    estimator = ProbingSLQLogdet(sim, reg, jnp.ones(repeats + 1, dtype=jnp.float32))
    estimator._fixed_whitened_design = design

    def logdet(log_lam):
        return estimator(None, None, bbox, reg_data, jnp.exp(log_lam), None)

    value, grad = jax.jit(jax.value_and_grad(logdet))(jnp.float32(ll))
    ratios = np.asarray([4.0 * repeats * strong**2, 2.0 * weak**2]) / np.exp(ll)
    np.testing.assert_allclose(float(value), np.log1p(ratios).sum(), atol=2e-4, rtol=0)
    np.testing.assert_allclose(float(grad), -np.sum(ratios / (1 + ratios)), atol=2e-4, rtol=0)


@pytest.mark.integration
def test_tiny_exact_repeated_observations_preserve_rank_and_gradient():
    sigma = 0.001
    ll = -32.0
    image = np.zeros((5, 5), dtype=np.float32)
    mask = np.ones_like(image, dtype=bool)
    mask[2, 1:4] = False
    src = PixelizedSourceModel(
        n=4, log_lambda_reg=ParamU("log_lambda_reg", ll),
        regularization_type="zero-order", interpolation="bilinear",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[Shear(1.0, 0.0)], source_light=[src], lens_light=[])
    model = PixelizedImageProbModelOperator(
        image, np.full_like(image, sigma), np.ones((1, 1), dtype=np.float32), 0.1, phys,
        mask=mask, fixed_source_bbox=(-0.7, 0.7, -0.7, 0.7),
    )
    design = np.asarray(model._slq_logdet._fixed_whitened_design)
    np.testing.assert_array_equal(design, np.repeat(design[:1], 3, axis=0))
    theta = jnp.asarray([ll], dtype=jnp.float32)
    result = jax.jit(model.evaluate)(theta)
    grad = jax.jit(jax.grad(model))(theta)
    assert bool(result.solver_info.converged)

    # Three independent noise samples constrain the same design direction.
    ratio = 3.0 / (4.0 * sigma**2 * np.exp(ll))
    expected = -1.5 * np.log(2.0 * np.pi * sigma**2) - 0.5 * np.log1p(ratio)
    np.testing.assert_allclose(float(result.log_evidence), expected, atol=1e-4, rtol=0)
    np.testing.assert_allclose(float(grad[0]), 0.5 * ratio / (1 + ratio), atol=1e-4, rtol=0)


@pytest.mark.unit
def test_tiny_zero_design_extreme_strength_has_zero_logdet_gradient():
    """Without source sensitivity the exact ratio and both derivatives vanish."""
    sim = SimpleNamespace(source_n=4, n_source_pixels=16, reg_type="zero-order")
    reg = FiniteDifferenceRegularization(4, "zero-order", adaptive_reg_weighting_scheme="node")
    bbox = (-0.7, 0.7, -0.7, 0.7)
    reg_data = reg.make_reg_data(scale=None)

    def fn(ll, design):
        estimator = ProbingSLQLogdet(sim, reg, jnp.ones(2, dtype=jnp.float32))
        estimator._fixed_whitened_design = design
        return estimator(None, None, bbox, reg_data, jnp.exp(ll), None)

    val, (grad, design_grad) = jax.jit(jax.value_and_grad(fn, argnums=(0, 1)))(
        jnp.float32(-77.0), jnp.zeros((2, 16), dtype=jnp.float32),
    )
    assert float(val) == 0.0
    assert float(grad) == 0.0
    assert bool(jnp.all(design_grad == 0.0))


@pytest.mark.integration
@pytest.mark.slow
def test_second_order_float32_128x128_prior_dominated_matches_float64():
    """Regression (Bug A): conditioning guard routes 128x128 f32 prior-dominated ratios to matched-pivot BQR."""
    with jax.experimental.enable_x64(False):
        model32 = _make_one_observed_pixel(128, "second-order", 1.0, np.float32)
        d_max = float(jnp.max(model32._prepared.mapping[3]))
        phys_scale = float(((128 - 1) / 1.4) ** 4)
        min_eig = float(model32._slq_logdet._unit_min_eigenvalue)
        eval32 = jax.jit(model32.evaluate)

        # Sweep from inside near_identity (0.25x, 0.49x) across boundary (0.51x, 2x)
        # where float32 CR previously produced +2.69 logdet error, up to data-dominated.
        factors = (0.25, 0.49, 0.51, 2.0, 20.0, 1e4, 1e7)
        lls = [np.log(d_max / (f * min_eig * phys_scale)) for f in factors]
        evs32 = []
        for ll in lls:
            res = eval32(jnp.asarray([ll], dtype=jnp.float32))
            assert bool(res.solver_info.converged)
            evs32.append(float(res.log_evidence))

    with jax.experimental.enable_x64(True):
        model64 = _make_one_observed_pixel(128, "second-order", 1.0, np.float64)
        eval64 = jax.jit(model64.evaluate)
        evs64 = [float(eval64(jnp.asarray([ll], dtype=jnp.float64)).log_evidence) for ll in lls]

    for factor, ev32, ev64 in zip(factors, evs32, evs64):
        # At 1e7*min_eig, Float32 takes BQR while Float64 takes CR; their 16-probe
        # stochastic realizations differ by ~0.10 due to CR vs BQR basis ordering.
        tol = 0.05 if factor <= 1e4 else 0.15
        np.testing.assert_allclose(
            ev32, ev64, rtol=0.0, atol=tol,
            err_msg=f"128x128 2nd-order f32/f64 mismatch at d_norm={factor}*min_eig",
        )
    # No discontinuity across the near_identity boundary (0.49 vs 0.51; Float32
    # log_complement vs augmented GK roundoff is ~2e-3, vs old -1.34 jump).
    assert abs(evs32[2] - evs32[1]) < 1e-2


def _make_dense_ring_problem(*, n_src: int, rho: float, log_lambda: float):
    npix = 48
    dpix = 0.04
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r = np.sqrt(cx**2 + cy**2)

    py, px = np.indices((5, 5)) - 2.0
    psf = np.exp(-0.5 * (px**2 + py**2) / 0.8**2)
    psf = psf / psf.sum()

    rng = np.random.default_rng(123)
    image = 0.8 * np.exp(-0.5 * ((r - 0.55) / 0.14) ** 2) + 0.01 * rng.standard_normal((npix, npix))
    noise = np.full((npix, npix), 0.01)
    mask = r > 0.92

    sie = SIE(
        theta_E=ParamU("theta_E", 0.55),
        e1=0.05,
        e2=-0.02,
        center_x=0.0,
        center_y=0.0,
    )
    sie.theta_E.to_static(0.55)
    src = PixelizedSourceModel(
        n=n_src,
        log_lambda_reg=ParamU("log_lambda_reg", log_lambda),
        regularization_type="second-order",
        interpolation="cubic_hermite",
        adaptive_reg_rho=rho,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    bbox = (-0.35, 0.35, -0.35, 0.35)
    return image, noise, psf, dpix, mask, phys, bbox


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src, rho, log_lambda",
    [
        (80, 3.0, -14.0),
        (80, 5.5, -14.0),
        (128, 3.0, -16.0),
        (128, 5.5, -16.0),
    ],
)
def test_second_order_adaptive_float32_accuracy_and_zero_bqr_when_cr_succeeds(
    monkeypatch, n_src, rho, log_lambda,
):
    """Regression (Bugs B & C): data-dominated adaptive CR matches f64 with 0 runtime BQR calls."""
    image, noise, psf, dpix, mask, phys, bbox = _make_dense_ring_problem(
        n_src=n_src, rho=rho, log_lambda=log_lambda,
    )
    with jax.experimental.enable_x64(False):
        model32 = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            adapt_image=image.astype(np.float32),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        state = model32._prepared.slq_prior_diagonal
        assert isinstance(state, SecondOrderPriorState)

        bqr_calls = []
        orig_bqr = slq_logdet.factor_2nd_order_bqr

        def spy_bqr(d, **kwargs):
            jax.debug.callback(lambda _: bqr_calls.append(1), jnp.max(d))
            return orig_bqr(d, **kwargs)

        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
        theta32 = model32.get_values("flat").astype(jnp.float32)
        ev32 = float(jax.jit(model32)(theta32))
        jax.effects_barrier()
    assert not bqr_calls, f"Expected 0 runtime BQR calls on data-dominated n={n_src}, rho={rho}"

    with jax.experimental.enable_x64(True):
        model64 = PixelizedImageProbModelOperator(
            image.astype(np.float64),
            noise.astype(np.float64),
            psf.astype(np.float64),
            dpix,
            phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            adapt_image=image.astype(np.float64),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        ev64 = float(jax.jit(model64)(theta32.astype(jnp.float64)))

    np.testing.assert_allclose(
        ev32, ev64, rtol=0.0, atol=0.1,
        err_msg=f"Adaptive 2nd-order f32/f64 mismatch for n={n_src}, rho={rho}",
    )

    if n_src == 80 and rho == 3.0:
        # Verify prepare_prior_state, legacy 1D array, and prior_diagonal=None all agree.
        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", orig_bqr)
        slq = model32._slq_logdet
        op_data = model32._prepared.mapping[0]
        d_lfull = model32._prepared.mapping[3]
        reg_scale = model32._get_reg_scale(op_data)
        reg_data = slq_logdet.RegData(reg_scale, 1.0 / reg_scale)
        lam = jnp.exp(jnp.asarray(log_lambda, dtype=jnp.float32))
        src_op = model32.sim_obj.build_source_curvature_operator(
            model32.noise_1d, *model32._fixed_source_bbox, lam, reg_data, op_data=op_data, z_space=True,
        )
        ratio_state = float(
            slq(src_op, op_data, model32._fixed_source_bbox, reg_data, lam, d_lfull, prior_diagonal=state)
        )
        ratio_legacy = float(
            slq(
                src_op, op_data, model32._fixed_source_bbox, reg_data, lam, d_lfull,
                prior_diagonal=state.bqr_diagonal,
            )
        )
        ratio_none = float(
            slq(src_op, op_data, model32._fixed_source_bbox, reg_data, lam, d_lfull, prior_diagonal=None)
        )
        np.testing.assert_allclose(ratio_state, ratio_none, rtol=1e-5, atol=1e-2)
        np.testing.assert_allclose(ratio_legacy, ratio_none, rtol=1e-5, atol=1e-2)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src, rho, ll, expect_bqr",
    [
        (80, 5.5, -2.5, False),
        (128, 3.0, -2.5, False),
        (128, 3.0, -6.0, True),
    ],
)
def test_second_order_adaptive_weak_data_falls_back_accurately_vs_float64(
    monkeypatch, n_src, rho, ll, expect_bqr,
):
    """Weak-data adaptive 2nd-order CR / conditioning-guard BQR fallback match Float64."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=n_src, reg_type="second-order", adaptive_rho=rho,
    )
    phys.lens_mass[0].theta_E.to_static(0.6)

    with jax.experimental.enable_x64(False):
        model32 = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            adapt_image=image.astype(np.float32),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        bqr_calls = []
        orig_bqr = slq_logdet.factor_2nd_order_bqr

        def spy_bqr(d, **kwargs):
            jax.debug.callback(lambda _: bqr_calls.append(1), jnp.max(d))
            return orig_bqr(d, **kwargs)

        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
        op_data32 = model32._prepared.mapping[0]
        d_lfull32 = model32._prepared.mapping[3]
        reg_scale32 = model32._get_reg_scale(op_data32)
        reg_data32 = slq_logdet.RegData(reg_scale32, 1.0 / reg_scale32)
        lam32 = jnp.exp(jnp.asarray(ll, dtype=jnp.float32))
        src_op32 = model32.sim_obj.build_source_curvature_operator(
            model32.noise_1d, *model32._fixed_source_bbox, lam32, reg_data32, op_data=op_data32, z_space=True,
        )
        eval_slq32 = jax.jit(
            lambda op, od, rd, l, dl, pd: model32._slq_logdet(
                op, od, model32._fixed_source_bbox, rd, l, dl, prior_diagonal=pd,
            )
        )
        ratio32 = float(
            eval_slq32(
                src_op32, op_data32, reg_data32, lam32, d_lfull32,
                model32._prepared.slq_prior_diagonal,
            )
        )
        jax.effects_barrier()
    if expect_bqr:
        assert bqr_calls, f"Expected conditioning-guard BQR fallback on n={n_src}, rho={rho}, ll={ll}"
    else:
        assert not bqr_calls, f"Expected z-space CR without BQR fallback on n={n_src}, rho={rho}, ll={ll}"
    monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", orig_bqr)

    with jax.experimental.enable_x64(True):
        if expect_bqr:
            orig_cr = slq_logdet.try_second_order_cr
            monkeypatch.setattr(slq_logdet, "try_second_order_cr", lambda d: orig_cr(-d - 1000.0))
        model64 = PixelizedImageProbModelOperator(
            image.astype(np.float64),
            noise.astype(np.float64),
            psf.astype(np.float64),
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            adapt_image=image.astype(np.float64),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        op_data64 = model64._prepared.mapping[0]
        d_lfull64 = model64._prepared.mapping[3]
        reg_scale64 = model64._get_reg_scale(op_data64)
        reg_data64 = slq_logdet.RegData(reg_scale64, 1.0 / reg_scale64)
        lam64 = jnp.exp(jnp.asarray(ll, dtype=jnp.float64))
        src_op64 = model64.sim_obj.build_source_curvature_operator(
            model64.noise_1d, *model64._fixed_source_bbox, lam64, reg_data64, op_data=op_data64, z_space=True,
        )
        eval_slq64 = jax.jit(
            lambda op, od, rd, l, dl, pd: model64._slq_logdet(
                op, od, model64._fixed_source_bbox, rd, l, dl, prior_diagonal=pd,
            )
        )
        ratio64 = float(
            eval_slq64(
                src_op64, op_data64, reg_data64, lam64, d_lfull64,
                model64._prepared.slq_prior_diagonal,
            )
        )

    tol = 0.05 if expect_bqr else 0.2
    np.testing.assert_allclose(
        ratio32, ratio64, rtol=0.0, atol=tol,
        err_msg=f"Weak-data adaptive 2nd-order f32/f64 logdet mismatch for n={n_src}, rho={rho}, ll={ll}",
    )


@pytest.mark.unit
def test_e1_log_one_minus_subnormal_and_near_repeated_ritz_values():
    """Regression (Issue 3): subnormal GPU eigh flush and near-repeated Ritz VJP stability."""
    # Subnormal entries (including exact RTX 5080 cuSOLVER NaN reproducer).
    for T in (
        jnp.array([[0.0, 0.0], [0.0, 1e-40]], dtype=jnp.float32),
        jnp.array([[1e-42, 1e-40], [1e-40, 1e-38]], dtype=jnp.float32),
        jnp.array([[1e-37, 0.0], [0.0, 1e-40]], dtype=jnp.float32),
    ):
        val, grad = jax.jit(jax.value_and_grad(e1_log_one_minus))(T)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad)))
        np.testing.assert_allclose(float(grad[0, 0]), -1.0, rtol=1e-5, atol=1e-5)

        val_e1, grad_e1 = jax.jit(jax.value_and_grad(e1_log_e1))(T)
        assert bool(jnp.isfinite(val_e1))
        assert bool(jnp.all(jnp.isfinite(grad_e1)))

    # Nearly-repeated Ritz values: off-diagonal perturbation tests divided difference directly.
    c0 = 1.0 / np.sqrt(2.0)
    for dtype, gap in ((jnp.float32, 1e-6), (jnp.float64, 1e-13)):
        with jax.experimental.enable_x64(dtype == jnp.float64):
            eigs = jnp.asarray([0.3, 0.3 + gap], dtype=dtype)
            R0 = jnp.asarray([[c0, -c0], [c0, c0]], dtype=dtype)
            base_T = R0 @ jnp.diag(eigs) @ R0.T
            perturb = R0 @ jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=dtype) @ R0.T

            def fn(delta):
                return e1_log_one_minus(base_T + delta * perturb)

            val, grad_ad = jax.jit(jax.value_and_grad(fn))(jnp.asarray(0.0, dtype=dtype))
            assert bool(jnp.isfinite(val)) and bool(jnp.isfinite(grad_ad))
            # Exact off-diagonal derivative at theta=pi/4 is -f[l1, l2] = 1 / (1 - mean(l)).
            expected = 1.0 / (1.0 - (0.3 + 0.5 * gap))
            np.testing.assert_allclose(float(grad_ad), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_target,bad_val",
    [
        pytest.param("L_odd_inv", jnp.inf, id="L_odd_inv-inf"),
        pytest.param("W_left", jnp.nan, id="W_left-nan"),
        pytest.param("W_right", jnp.inf, id="W_right-inf"),
        pytest.param("L_last_inv", jnp.nan, id="L_last_inv-nan"),
    ],
)
def test_checked_second_order_cr_rejects_overflowed_inverse_factors(
    monkeypatch, request, bad_target, bad_val,
):
    """Regression (Issue 4): _checked_second_order_cr rejects non-finite levels or L_last_inv."""
    orig_try = slq_logdet.try_second_order_cr

    def corrupted_cr(d_hat):
        levels, last_inv, diag = orig_try(d_hat)
        L_odd_inv, W_left, W_right = levels[0]
        bad = jnp.asarray(bad_val, dtype=d_hat.dtype)
        if bad_target == "L_odd_inv":
            L_odd_inv = L_odd_inv.at[0, 0, 0].set(bad)
        elif bad_target == "W_left":
            W_left = W_left.at[0, 0, 0].set(bad)
        elif bad_target == "W_right":
            W_right = W_right.at[0, 0, 0].set(bad)
        elif bad_target == "L_last_inv":
            last_inv = last_inv.at[0, 0].set(bad)
        new_levels = ((L_odd_inv, W_left, W_right),) + levels[1:]
        return new_levels, last_inv, diag

    monkeypatch.setattr(slq_logdet, "try_second_order_cr", corrupted_cr)
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)

    d_hat = jnp.full((6, 6), 0.1, dtype=jnp.float32)

    def sum_safe(d):
        ok, factors = slq_logdet._checked_second_order_cr(d)
        return ok, sum(jnp.sum(x) for x in jax.tree.leaves(factors))

    ok, safe_factors = jax.jit(slq_logdet._checked_second_order_cr)(d_hat)
    assert not bool(ok)
    for leaf in jax.tree.leaves(safe_factors):
        assert bool(jnp.all(leaf == 0.0))

    grad_d = jax.jit(jax.grad(lambda d: sum_safe(d)[1]))(d_hat)
    assert bool(jnp.all(grad_d == 0.0))


@pytest.mark.integration
@pytest.mark.slow
def test_slq_value_and_grad_no_rematerialization_and_fast_vmap_grad(monkeypatch, request):
    """Regression (Issue 2): 1x GK/BQR in scalar value_and_grad, 0x unused CR VJP, fast vmap(grad)."""
    gk_calls = []
    bqr_calls = []
    cr_calls = []
    orig_gk = slq_logdet.probing_gk_slq_trace_log
    orig_bqr = slq_logdet.factor_2nd_order_bqr
    orig_cr = slq_logdet.try_second_order_cr

    def spy_gk(g_fwd, g_adj, probes, steps, u_size, **kwargs):
        out = orig_gk(g_fwd, g_adj, probes, steps, u_size, **kwargs)
        jax.debug.callback(lambda _: gk_calls.append(1), out)
        return out

    def spy_bqr(d, **kwargs):
        jax.debug.callback(lambda m: bqr_calls.append(bool(m > 0)), jnp.max(d))
        return orig_bqr(d, **kwargs)

    monkeypatch.setattr(slq_logdet, "probing_gk_slq_trace_log", spy_gk)
    monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)

    # 1. First-order adaptive: scalar value_and_grad runs GK exactly 1x (previously 3x).
    image, noise, psf, dpix, mask, phys1, bbox = _make_problem(
        n_src=10, reg_type="first-order", adaptive_rho=1.0,
    )
    model1 = PixelizedImageProbModelOperator(
        image.astype(np.float32), noise.astype(np.float32), psf.astype(np.float32),
        dpix, phys1, mask=mask, fixed_source_bbox=bbox, adapt_image=image.astype(np.float32),
    )
    theta1 = model1.get_values("flat").astype(jnp.float32)
    vg1 = jax.jit(jax.value_and_grad(model1))
    val1, grad1 = vg1(theta1)
    jax.effects_barrier()
    assert bool(jnp.isfinite(val1)) and bool(jnp.all(jnp.isfinite(grad1)))
    assert len(gk_calls) == 1

    # 2. Second-order adaptive (dynamic rho, CR succeeds for both posterior and prior):
    #    scalar value_and_grad runs GK 1x, posterior BQR 0x, prior BQR 0x!
    gk_calls.clear()
    bqr_calls.clear()
    _, _, _, _, _, phys2, _ = _make_problem(
        n_src=10, reg_type="second-order", adaptive_rho=1.0,
    )
    model2 = PixelizedImageProbModelOperator(
        image.astype(np.float32), noise.astype(np.float32), psf.astype(np.float32),
        dpix, phys2, mask=mask, fixed_source_bbox=bbox, adapt_image=image.astype(np.float32),
    )
    theta2 = model2.get_values("flat").astype(jnp.float32)
    vg2 = jax.jit(jax.value_and_grad(model2))
    val2, grad2 = vg2(theta2)
    jax.effects_barrier()
    assert bool(jnp.isfinite(val2)) and bool(jnp.all(jnp.isfinite(grad2)))
    assert len(gk_calls) == 1
    assert bqr_calls == []  # 0 posterior BQR, 0 prior BQR (CR prior succeeds on 10x10)

    # 3. vmap(grad) on 10x10 2nd-order adaptive compiles cleanly and matches scalar grad.
    proposals = jnp.stack([theta2, theta2 + jnp.asarray([0.01, 0.2], dtype=jnp.float32)])
    t0 = time.perf_counter()
    vgrad_fn = jax.jit(jax.vmap(jax.grad(model2)))
    vgrads = np.asarray(vgrad_fn(proposals))
    elapsed = time.perf_counter() - t0
    assert np.all(np.isfinite(vgrads))
    np.testing.assert_allclose(vgrads[0], np.asarray(grad2), rtol=1e-4, atol=1e-4)
    assert elapsed < 90.0, f"vmap(grad) took {elapsed:.1f}s to compile+run (expected <90s)"

    # 4. Second-order adaptive forced BQR fallback with static uniform prior cache:
    #    runs GK 1x, posterior BQR 1x, prior BQR 0x, and 0x CR backward VJP!
    def fail_posterior_cr(d):
        res = orig_cr(-d - 1000.0)
        jax.debug.callback(lambda _: cr_calls.append(1), jnp.max(d))
        return res

    monkeypatch.setattr(slq_logdet, "try_second_order_cr", fail_posterior_cr)
    jax.clear_caches()
    gk_calls.clear()
    bqr_calls.clear()
    cr_calls.clear()

    vg2_bqr = jax.jit(jax.value_and_grad(model2))
    val2_bqr, grad2_bqr = vg2_bqr(theta2)
    jax.effects_barrier()
    assert bool(jnp.isfinite(val2_bqr)) and bool(jnp.all(jnp.isfinite(grad2_bqr)))
    assert len(gk_calls) == 1
    assert bqr_calls == [True]  # 1 posterior BQR, 0 prior BQR (static uniform cache)
    assert len(cr_calls) == 1  # 1 failed forward CR, 0 CR VJP calls

    # 5. Direct unit check: _checked_second_order_cr_bwd skips CR VJP when ok=True & zero cotangent.
    def track_ok_cr(d):
        res = orig_cr(d)
        jax.debug.callback(lambda _: cr_calls.append(1), jnp.max(d))
        return res

    monkeypatch.setattr(slq_logdet, "try_second_order_cr", track_ok_cr)
    jax.clear_caches()
    cr_calls.clear()
    d_ok = jnp.full((8, 8), 1.0, dtype=jnp.float32)

    def zero_cotangent_loss(d):
        ok, factors = slq_logdet._checked_second_order_cr(d)
        return jnp.sum(d) + jnp.where(ok, 0.0, 1.0) * jnp.sum(factors[-1])

    g_zero_ct = jax.jit(jax.grad(zero_cotangent_loss))(d_ok)
    jax.effects_barrier()
    np.testing.assert_allclose(g_zero_ct, 1.0, rtol=1e-6, atol=1e-6)
    assert len(cr_calls) == 1  # 1 forward CR (ok=True), 0 backward CR VJP!


@pytest.mark.integration
@pytest.mark.slow
def test_zero_order_vmap_skips_supported_logdet_and_handles_mixed_chunks(monkeypatch, request):
    """Regression (P1-2): zero-order vmap skips unused branches and matches scalar val+grad."""
    n_img = 10
    image = np.zeros((n_img, n_img), dtype=np.float32)
    noise = np.full((n_img, n_img), 0.05, dtype=np.float32)
    psf = np.ones((1, 1), dtype=np.float32)
    dpix = 0.1
    sie = SIE(
        theta_E=ParamU("theta_E", 0.05),
        e1=0.0,
        e2=0.0,
        center_x=0.0,
        center_y=0.0,
    )
    sie.theta_E.to_dynamic()
    src = PixelizedSourceModel(
        n=10,
        log_lambda_reg=ParamU("log_lambda_reg", -2.0),
        regularization_type="zero-order",
        interpolation="bilinear",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    bbox = (-0.5, 0.5, -0.5, 0.5)
    model = PixelizedImageProbModelOperator(
        image, noise, psf, dpix, phys, fixed_source_bbox=bbox,
        preconditioner_type="gmg", evidence_logdet="slq",
    )
    assert model.data_1d.size == 100 > 36

    supported_calls = []
    gk_calls = []
    orig_supported = model._slq_logdet._zero_order_supported_logdet
    orig_gk = slq_logdet.probing_gk_slq_trace_log

    def spy_supported(src_data, seen, scale, inv_sigma, log_strength):
        out = orig_supported(src_data, seen, scale, inv_sigma, log_strength)
        jax.debug.callback(lambda _: supported_calls.append(1), out)
        return out

    def spy_gk(g_fwd, g_adj, probes, steps, u_size, **kwargs):
        out = orig_gk(g_fwd, g_adj, probes, steps, u_size, **kwargs)
        jax.debug.callback(lambda _: gk_calls.append(1), out)
        return out

    monkeypatch.setattr(model._slq_logdet, "_zero_order_supported_logdet", spy_supported)
    monkeypatch.setattr(slq_logdet, "probing_gk_slq_trace_log", spy_gk)
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)

    # Proposal regimes:
    # - big_support: theta_E=0.05 -> seen > 36, resolved -> iterative GK
    # - small_support: theta_E=1.32 -> only 4 corner pixels map in bbox -> seen == 16 <= 36
    # - unresolved: theta_E=0.05, ll=-65.0 -> seen > 36, sqrt_r_over_p <= resolution -> NaN
    p_big_1 = jnp.asarray([0.05, -2.0], dtype=jnp.float32)
    p_big_2 = jnp.asarray([0.08, -1.5], dtype=jnp.float32)
    p_small = jnp.asarray([1.32, -2.0], dtype=jnp.float32)
    p_invalid_1 = jnp.asarray([0.05, -65.0], dtype=jnp.float32)
    p_invalid_2 = jnp.asarray([0.08, -66.0], dtype=jnp.float32)

    # Verify each scalar regime independently before testing batched chunks.
    assert [p.name for p in model.get_dynamic_params()] == ["theta_E", "log_lambda_reg"]
    scalar_vg = jax.jit(jax.value_and_grad(model))
    mixed_pts = jnp.stack([p_big_1, p_small, p_invalid_1])
    scalar_vals_list = []
    scalar_grads_list = []
    for pt, expect_sup, expect_gk in (
        (p_big_1, 0, 1),
        (p_small, 1, 0),
        (p_invalid_1, 0, 0),
    ):
        supported_calls.clear()
        gk_calls.clear()
        v_pt, g_pt = scalar_vg(pt)
        jax.effects_barrier()
        assert len(supported_calls) == expect_sup
        assert len(gk_calls) == expect_gk
        scalar_vals_list.append(float(v_pt))
        scalar_grads_list.append(np.asarray(g_pt))
    scalar_vals = np.asarray(scalar_vals_list, dtype=np.float32)
    scalar_grads = np.asarray(scalar_grads_list, dtype=np.float32)
    assert np.all(np.isfinite(scalar_grads[:2])) and np.any(scalar_grads[1] != 0.0)
    assert float(scalar_vals[2]) == -1e10 and np.isnan(scalar_grads[2]).all()

    # (a) Homogeneous seen > 36 chunk: _zero_order_supported_logdet called 0 times.
    ll_vec = make_likelihood(model, vectorized=True, vectorized_chunk_size=2)
    supported_calls.clear()
    gk_calls.clear()
    out_big = np.asarray(ll_vec(jnp.stack([p_big_1, p_big_2])))
    jax.effects_barrier()
    assert len(supported_calls) == 0
    assert len(gk_calls) == 2
    assert np.all(np.isfinite(out_big))

    # Homogeneous invalid chunk: neither _zero_order_supported_logdet nor GK runs.
    supported_calls.clear()
    gk_calls.clear()
    out_inv = np.asarray(ll_vec(jnp.stack([p_invalid_1, p_invalid_2])))
    jax.effects_barrier()
    assert len(supported_calls) == 0
    assert len(gk_calls) == 0
    np.testing.assert_array_equal(out_inv, -1e10)

    # (b) Mixed chunk across all 3 regimes: exact values and vmap(value_and_grad) match scalar.
    scalar_fwd = jax.jit(model)
    scalar_fwd_vals = np.asarray([float(scalar_fwd(pt)) for pt in mixed_pts], dtype=np.float32)
    supported_calls.clear()
    gk_calls.clear()
    ll_mixed = make_likelihood(model, vectorized=True, vectorized_chunk_size=3)
    vec_vals = np.asarray(ll_mixed(mixed_pts))
    jax.effects_barrier()
    assert len(supported_calls) == 1
    assert len(gk_calls) == 1
    np.testing.assert_allclose(vec_vals, scalar_fwd_vals, rtol=1e-4, atol=1e-3)

    supported_calls.clear()
    gk_calls.clear()
    vmap_vg = jax.jit(jax.vmap(jax.value_and_grad(model)))
    vg_vals, vg_grads = vmap_vg(mixed_pts)
    jax.effects_barrier()
    assert len(supported_calls) == 1
    assert len(gk_calls) == 1
    np.testing.assert_allclose(np.asarray(vg_vals), scalar_vals, rtol=1e-4, atol=1e-3)
    assert np.all(np.isfinite(np.asarray(vg_grads[:2])))
    np.testing.assert_allclose(np.asarray(vg_grads[:2]), scalar_grads[:2], rtol=1e-4, atol=1e-3)
    assert float(vg_vals[2]) == -1e10
    assert np.isnan(np.asarray(vg_grads[2])).all()

    # Weak-prior small-support check (log_lambda=-200 in f32 overflows exp(-0.5 * log_r)):
    # _zero_order_logdet must not leak 0 * inf = NaN from unseen inv_sqrt_p into grad(log_lambda).
    sie.theta_E.value = 1.32
    op_small = model.sim_obj.precompute_operator_data(*model._fixed_source_bbox)
    d_small = model.sim_obj.compute_lumped_data_diagonal(
        op_small, model._prepared.lumped_noise_weights,
    )
    reg_small = model._regularization_data(scale=None)
    sie.theta_E.value = 0.05

    def slq_at_ll(ll):
        lam = jnp.exp(ll)
        src_op = model.sim_obj.build_source_curvature_operator(
            model.noise_1d, *model._fixed_source_bbox, lam, reg_small, op_data=op_small,
        )
        return model._slq_logdet(
            src_op, op_small, model._fixed_source_bbox, reg_small, lam, d_small, log_lambda=ll,
        )

    ll_extreme = jnp.asarray(-200.0, dtype=jnp.float32)
    v_ext, g_ext = jax.jit(jax.value_and_grad(slq_at_ll))(ll_extreme)
    assert bool(jnp.isfinite(v_ext)) and bool(jnp.isfinite(g_ext))
    np.testing.assert_allclose(float(g_ext), -4.0, rtol=1e-4, atol=1e-4)

    lls_ext = jnp.asarray([-2.0, -200.0], dtype=jnp.float32)
    vs_ext, gs_ext = jax.jit(jax.vmap(jax.value_and_grad(slq_at_ll)))(lls_ext)
    assert bool(jnp.all(jnp.isfinite(vs_ext))) and bool(jnp.all(jnp.isfinite(gs_ext)))
    np.testing.assert_allclose(float(vs_ext[1]), float(v_ext), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(float(gs_ext[1]), -4.0, rtol=1e-4, atol=1e-4)


@pytest.mark.integration
@pytest.mark.slow
def test_second_order_vmap_skips_cr_when_near_identity_and_handles_mixed_chunks(
    monkeypatch, request,
):
    """Regression (P2-4): _run_checked_second_order_cr skips CR under vmap when can_run=False."""
    model = _make_one_observed_pixel(8, "second-order", 1.0, np.float32)
    cr_calls = []
    orig_cr = slq_logdet.try_second_order_cr

    def spy_cr(d_hat):
        out = orig_cr(d_hat)
        jax.debug.callback(lambda _: cr_calls.append(1), jnp.max(out[2]))
        return out

    monkeypatch.setattr(slq_logdet, "try_second_order_cr", spy_cr)
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)

    p_near_1 = jnp.asarray([15.0], dtype=jnp.float32)
    p_near_2 = jnp.asarray([16.0], dtype=jnp.float32)
    p_data = jnp.asarray([-10.0], dtype=jnp.float32)

    scalar_vg = jax.jit(jax.value_and_grad(model))
    v_n1, g_n1 = scalar_vg(p_near_1)
    v_n2, g_n2 = scalar_vg(p_near_2)
    v_d, g_d = scalar_vg(p_data)
    jax.effects_barrier()

    # Homogeneous near_identity batch: _try_second_order_cr called 0 times (forward and vmap val+grad).
    near_batch = jnp.stack([p_near_1, p_near_2])
    ll_vec = make_likelihood(model, vectorized=True, vectorized_chunk_size=2)
    cr_calls.clear()
    out_near = np.asarray(ll_vec(near_batch))
    jax.effects_barrier()
    assert len(cr_calls) == 0
    np.testing.assert_allclose(out_near, [float(v_n1), float(v_n2)], rtol=1e-5, atol=1e-5)

    vmap_vg = jax.jit(jax.vmap(jax.value_and_grad(model)))
    cr_calls.clear()
    vals_near, grads_near = vmap_vg(near_batch)
    jax.effects_barrier()
    assert len(cr_calls) == 0
    np.testing.assert_allclose(np.asarray(vals_near), [float(v_n1), float(v_n2)], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(grads_near), np.stack([np.asarray(g_n1), np.asarray(g_n2)]),
        rtol=1e-4, atol=1e-4,
    )

    # Mixed chunk (one data-dominated CR proposal + one near_identity proposal).
    mixed_batch = jnp.stack([p_data, p_near_1])
    cr_calls.clear()
    out_mixed = np.asarray(ll_vec(mixed_batch))
    jax.effects_barrier()
    assert len(cr_calls) == 1
    np.testing.assert_allclose(out_mixed, [float(v_d), float(v_n1)], rtol=1e-4, atol=1e-4)

    cr_calls.clear()
    vals_mixed, grads_mixed = vmap_vg(mixed_batch)
    jax.effects_barrier()
    # 1 forward CR + 1 backward CR VJP for p_data only; 0 for p_near_1.
    assert len(cr_calls) == 2
    np.testing.assert_allclose(np.asarray(vals_mixed), [float(v_d), float(v_n1)], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(grads_mixed), np.stack([np.asarray(g_d), np.asarray(g_n1)]),
        rtol=1e-4, atol=1e-4,
    )


@pytest.mark.unit
def test_batched_switch_mixed_does_not_broadcast_unbatched_leaves_and_preserves_grad():
    """Regression (P2-6): _batched_switch mixed path closes over unbatched leaves without broadcasting."""
    def _walk_jaxpr(jaxpr):
        shapes = []
        primitives = []
        for eqn in jaxpr.eqns:
            primitives.append(eqn.primitive.name)
            for v in eqn.outvars:
                if hasattr(v.aval, "shape"):
                    shapes.append(v.aval.shape)
            for param in eqn.params.values():
                items = param if isinstance(param, (tuple, list)) else (param,)
                for item in items:
                    if hasattr(item, "jaxpr"):
                        s, p = _walk_jaxpr(item.jaxpr)
                        shapes.extend(s)
                        primitives.extend(p)
                    elif hasattr(item, "eqns"):
                        s, p = _walk_jaxpr(item)
                        shapes.extend(s)
                        primitives.extend(p)
        return shapes, primitives

    branches = (
        lambda op: op[0] * jnp.sum(op[1] * op[1]),
        lambda op: (op[0] ** 2) * jnp.sum(op[1]) + 1.0,
    )

    def run_switch(idx, x, shared, unused):
        return batched_switch(idx, branches, (x, shared, unused))

    size = 4
    indices = jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)
    xs = jnp.asarray([1.5, -2.0, 0.5, 3.0], dtype=jnp.float32)
    shared = jnp.arange(17 * 19, dtype=jnp.float32).reshape(17, 19) * 0.01

    closed = jax.make_jaxpr(
        jax.vmap(run_switch, in_axes=(0, 0, None, None))
    )(indices, xs, shared, None)
    all_shapes, all_prims = _walk_jaxpr(closed.jaxpr)
    assert "scan" in all_prims
    assert (size, 17, 19) not in all_shapes, "unbatched leaf was broadcast to (size, *shape)"

    # Exact values and gradients through proposal_switch on mixed chunks (with unbatched & None leaves).
    def run_proposal(idx, x, shared):
        return proposal_switch(idx, branches, (x, shared, None))

    vg_scalar = jax.jit(jax.value_and_grad(run_proposal, argnums=(1, 2)))
    vg_vmap = jax.jit(jax.vmap(jax.value_and_grad(run_proposal, argnums=(1, 2)), in_axes=(0, 0, None)))

    vals, (g_x, g_shared) = vg_vmap(indices, xs, shared)
    for i in range(size):
        v_i, (gx_i, gs_i) = vg_scalar(indices[i], xs[i], shared)
        np.testing.assert_allclose(float(vals[i]), float(v_i), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(g_x[i]), float(gx_i), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g_shared[i]), np.asarray(gs_i), rtol=1e-5, atol=1e-5)

    # Edge cases: all-unbatched operand (only indices batched) and size == 1.
    def run_all_unbatched(idx, shared):
        return proposal_switch(
            idx,
            (lambda s: jnp.sum(s), lambda s: 2.0 * jnp.sum(s)),
            shared,
        )

    vals_u, g_u = jax.jit(
        jax.vmap(jax.value_and_grad(run_all_unbatched, argnums=1), in_axes=(0, None))
    )(indices, shared)
    expected_mult = np.where(np.asarray(indices) == 0, 1.0, 2.0).astype(np.float32)
    np.testing.assert_allclose(
        np.asarray(vals_u), expected_mult * float(jnp.sum(shared)), rtol=1e-5, atol=1e-5,
    )
    for i in range(size):
        np.testing.assert_allclose(np.asarray(g_u[i]), expected_mult[i], rtol=1e-6, atol=1e-6)

    # Concrete non-tracer leaves in proposal_switch stay closed over (never broadcast or differentiated).
    def run_with_const(idx, x):
        return proposal_switch(idx, branches, (x, shared, None))

    closed_const = jax.make_jaxpr(
        jax.vmap(jax.value_and_grad(run_with_const, argnums=1))
    )(indices, xs)
    const_shapes, _ = _walk_jaxpr(closed_const.jaxpr)
    assert (size, 17, 19) not in const_shapes
    vals_c, gx_c = jax.jit(
        jax.vmap(jax.value_and_grad(run_with_const, argnums=1))
    )(indices, xs)
    np.testing.assert_allclose(np.asarray(vals_c), np.asarray(vals), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gx_c), np.asarray(g_x), rtol=1e-6, atol=1e-6)

    # Reverse-mode AD outside vmap (grad(sum(vmap(...)))) for both traced and concrete unbatched leaves.
    gx_outer, gs_outer = jax.jit(
        jax.grad(
            lambda x, s: jnp.sum(jax.vmap(run_proposal, in_axes=(0, 0, None))(indices, x, s)),
            argnums=(0, 1),
        )
    )(xs, shared)
    np.testing.assert_allclose(np.asarray(gx_outer), np.asarray(g_x), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(gs_outer), np.sum(np.asarray(g_shared), axis=0), rtol=1e-5, atol=1e-5,
    )
    gx_outer_const = jax.jit(
        jax.grad(lambda x: jnp.sum(jax.vmap(run_with_const)(indices, x)))
    )(xs)
    np.testing.assert_allclose(np.asarray(gx_outer_const), np.asarray(g_x), rtol=1e-6, atol=1e-6)

    # size == 1 fast path skips compiling lax.map / mixed branch.
    closed_one = jax.make_jaxpr(
        jax.vmap(run_switch, in_axes=(0, 0, None, None))
    )(indices[:1], xs[:1], shared, None)
    _, one_prims = _walk_jaxpr(closed_one.jaxpr)
    assert "scan" not in one_prims
    val_1, (gx_1, gs_1) = vg_vmap(indices[:1], xs[:1], shared)
    v0, (gx0, gs0) = vg_scalar(indices[0], xs[0], shared)
    np.testing.assert_allclose(float(val_1[0]), float(v0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(gx_1[0]), float(gx0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gs_1[0]), np.asarray(gs0), rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("n_blocks", [1, 6])
def test_factor_cr_float64_never_calls_f32_fallback_in_loop_or_final_block(monkeypatch, n_blocks):
    """Regression (P2-7a): float64 factor_cr skips cholesky_with_f32_fallback on all blocks."""
    def unexpected(*args, **kwargs):
        raise AssertionError("cholesky_with_f32_fallback must not be called in float64")

    monkeypatch.setattr(slq_block_factors, "cholesky_with_f32_fallback", unexpected)

    with jax.experimental.enable_x64():
        m = 4
        rng = np.random.default_rng(19 + n_blocks)
        A_list = []
        for _ in range(n_blocks):
            M = rng.standard_normal((m, m))
            A_list.append(M @ M.T + 6.0 * np.eye(m))
        A_blocks = jnp.asarray(np.stack(A_list), dtype=jnp.float64)
        if n_blocks > 1:
            B_blocks = jnp.asarray(
                0.2 * rng.standard_normal((n_blocks - 1, m, m)), dtype=jnp.float64,
            )
        else:
            B_blocks = jnp.zeros((0, m, m), dtype=jnp.float64)

        def cr_logdet(A, B):
            _, _, diag = factor_cr(A, B, allow_jitter=True)
            return 2.0 * jnp.sum(jnp.log(diag))

        def dense_logdet(A, B):
            P = np.zeros((n_blocks * m, n_blocks * m), dtype=np.float64)
            A_np, B_np = np.asarray(A), np.asarray(B)
            for i in range(n_blocks):
                P[i * m : (i + 1) * m, i * m : (i + 1) * m] = A_np[i]
            for i in range(n_blocks - 1):
                P[i * m : (i + 1) * m, (i + 1) * m : (i + 2) * m] = B_np[i].T
                P[(i + 1) * m : (i + 2) * m, i * m : (i + 1) * m] = B_np[i]
            L = np.linalg.cholesky(0.5 * (P + P.T))
            return float(2.0 * np.sum(np.log(np.diag(L))))

        val, (g_A, g_B) = jax.jit(jax.value_and_grad(cr_logdet, argnums=(0, 1)))(A_blocks, B_blocks)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(g_A)))
        assert bool(jnp.all(jnp.isfinite(g_B)))
        np.testing.assert_allclose(float(val), dense_logdet(A_blocks, B_blocks), rtol=1e-11, atol=1e-10)

        eps = 1e-6
        dA = jnp.asarray(rng.standard_normal(A_blocks.shape), dtype=jnp.float64)
        dA = 0.5 * (dA + jnp.swapaxes(dA, -1, -2))
        fd_A = float((cr_logdet(A_blocks + eps * dA, B_blocks) - cr_logdet(A_blocks - eps * dA, B_blocks)) / (2.0 * eps))
        np.testing.assert_allclose(float(jnp.sum(g_A * dA)), fd_A, rtol=1e-6, atol=1e-6)
        if n_blocks > 1:
            dB = jnp.asarray(rng.standard_normal(B_blocks.shape), dtype=jnp.float64)
            fd_B = float((cr_logdet(A_blocks, B_blocks + eps * dB) - cr_logdet(A_blocks, B_blocks - eps * dB)) / (2.0 * eps))
            np.testing.assert_allclose(float(jnp.sum(g_B * dB)), fd_B, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    "n",
    [
        2,
        3,
        5,
        10,
        pytest.param(9, marks=pytest.mark.slow),
        pytest.param(11, marks=pytest.mark.slow),
        pytest.param(15, marks=pytest.mark.slow),
        pytest.param(16, marks=pytest.mark.slow),
    ],
)
def test_second_order_cr_prior_diagonal_f64_matches_cr_and_unit_logdet(n):
    """P1.2a: uniform symmetric host Float64 CR/BQR prior matches JAX Float64 pivots for all n >= 2."""
    rng = np.random.default_rng(100 + n)
    cr_diag_np = second_order_cr_prior_diagonal_f64(n)
    assert cr_diag_np is not None
    assert cr_diag_np.dtype == np.float64

    with jax.experimental.enable_x64():
        zeros = jnp.zeros((n, n), dtype=jnp.float64)
        _, _, jax_diag = try_second_order_cr(zeros)
        np.testing.assert_allclose(cr_diag_np, np.asarray(jax_diag), rtol=1e-11, atol=1e-11)

    perm = cr_permutation((n + 1) // 2, 2 * n)
    phys = perm < n * n
    unit_ld, _ = unit_uniform_prior_stats(n, "second-order")
    np.testing.assert_allclose(
        float(2.0 * np.sum(np.log(cr_diag_np[phys]))), unit_ld, rtol=1e-11, atol=1e-10,
    )

    # Matched pivot ratio in float32 avoids catastrophic cancellation on zero perturbation.
    cr_f32 = jnp.asarray(cr_diag_np, dtype=jnp.float32)
    zero_ratio = float(matched_pivot_logdet_ratio(cr_f32, cr_f32, mask=jnp.asarray(phys)))
    assert zero_ratio == 0.0

    # Whitened-energy + pivot guard accepts well-conditioned f32 CR directly
    # and rejects a degraded inverse factor.
    d_well = jnp.full((n, n), 1.0, dtype=jnp.float32)
    levels_w, last_w, diag_w = try_second_order_cr(d_well)
    assert bool(second_order_cr_accuracy_ok(levels_w, last_w, diag_w, d_well))
    assert not bool(second_order_cr_accuracy_ok(levels_w, 1.5 * last_w, diag_w, d_well))

    # Host NumPy/SciPy BQR prior state matches JAX factor_2nd_order_bqr without tracing.
    with jax.experimental.enable_x64():
        bqr_diag_np, bqr_inv_np = second_order_bqr_prior_state_np(n, dtype=np.float64)
        zeros = jnp.zeros((n, n), dtype=jnp.float64)
        jax_factor = factor_2nd_order_bqr(zeros)
        jax_bqr_diag = slq_block_factors.bqr_diagonal(jax_factor)
        np.testing.assert_allclose(bqr_diag_np, np.asarray(jax_bqr_diag), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            float(2.0 * np.sum(np.log(bqr_diag_np))), unit_ld, rtol=1e-11, atol=1e-10,
        )
        v_test = jnp.asarray(rng.standard_normal(n * n), dtype=jnp.float64)
        inv_host = (*jax.tree.map(jnp.asarray, bqr_inv_np), jnp.asarray(1.0, dtype=jnp.float64))
        inv_jax = slq_block_factors.bqr_inverse(jax_factor, jnp.asarray(1.0, dtype=jnp.float64))
        x_host = slq_block_factors.apply_bqr_rinv(
            inv_host, slq_block_factors.apply_bqr_rtinv(inv_host, v_test),
        )
        x_jax = slq_block_factors.apply_bqr_rinv(
            inv_jax, slq_block_factors.apply_bqr_rtinv(inv_jax, v_test),
        )
        np.testing.assert_allclose(np.asarray(x_host), np.asarray(x_jax), rtol=1e-9, atol=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["first-order", "second-order"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_prepare_prior_state_returns_concrete_arrays_inside_jit_without_jax_bqr(
    monkeypatch, reg_type, adaptive,
):
    """Merge-safety (Track C+D): lazy prepare_prior_state inside jax.jit stays concrete and skips JAX BQR/CR."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=9, reg_type=reg_type, adaptive_rho=1.5 if adaptive else 0.0,
    )
    adapt_kw = {"adapt_image": image.astype(np.float32)} if adaptive else {}
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
        **adapt_kw,
    )
    slq = model._slq_logdet
    scale = (
        jnp.exp(jnp.linspace(0.0, 1.5, 9 * 9, dtype=jnp.float32))
        if adaptive
        else None
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("prepare_prior_state must not invoke JAX-traced BQR for concrete scale")

    monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", unexpected)
    monkeypatch.setattr(slq_logdet, "_prior_bqr_state", unexpected)

    captured = []

    @jax.jit
    def traced_fn(x):
        state = slq.prepare_prior_state(scale, dtype=jnp.float32)
        captured.append(state)
        return x + (state.prior_logdet if isinstance(state, SecondOrderPriorState) else jnp.sum(state))

    out = traced_fn(jnp.asarray(1.0, dtype=jnp.float32))
    assert bool(jnp.isfinite(out))
    assert len(captured) == 1
    state = captured[0]
    for leaf in jax.tree.leaves(state):
        assert not isinstance(leaf, jax.core.Tracer)
    if reg_type == "second-order":
        assert isinstance(state, SecondOrderPriorState)
        assert state.cr_diagonal is not None
        assert state.bqr_inv_factor is not None


@pytest.mark.integration
@pytest.mark.slow
def test_second_order_cr_guard_accepts_sparse_einstein_ring_and_matches_float64(monkeypatch):
    """P1.2a: sparse Einstein ring (~15-20% coverage, exterior D=0) takes fast CR (0 BQR) and matches f64."""
    npix = 40
    dpix = 0.05
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r = np.sqrt(cx**2 + cy**2)

    py, px = np.indices((5, 5)) - 2.0
    psf = np.exp(-0.5 * (px**2 + py**2) / 0.8**2)
    psf = psf / psf.sum()

    rng = np.random.default_rng(2026)
    image = 0.8 * np.exp(-0.5 * ((r - 0.55) / 0.10) ** 2) + 0.01 * rng.standard_normal((npix, npix))
    noise = np.full((npix, npix), 0.01)
    # Narrow annulus around the Einstein ring -> sparse source-plane coverage with large D=0 exterior.
    mask = (r < 0.35) | (r > 0.78)

    sie = SIE(theta_E=ParamU("theta_E", 0.55), e1=0.05, e2=-0.02, center_x=0.0, center_y=0.0)
    sie.theta_E.to_static(0.55)
    src = PixelizedSourceModel(
        n=80,
        log_lambda_reg=ParamU("log_lambda_reg", -9.0),
        regularization_type="second-order",
        interpolation="cubic_hermite",
        adaptive_reg_rho=0.0,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    # Wide source bbox yields ~15-25% active source pixels with large exterior D=0.
    bbox = (-0.65, 0.65, -0.65, 0.65)

    with jax.experimental.enable_x64(False):
        model32 = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        d_lfull32 = np.asarray(model32._prepared.mapping[3])
        coverage = float(np.mean(d_lfull32 > 0.0))
        assert 0.05 < coverage < 0.35, f"Expected sparse ring coverage, got {coverage:.3f}"
        state = model32._prepared.slq_prior_diagonal
        assert isinstance(state, SecondOrderPriorState)
        assert state.cr_diagonal is not None
        assert state.bqr_inv_factor is not None

        bqr_calls = []
        orig_bqr = slq_logdet.factor_2nd_order_bqr

        def spy_bqr(d, **kwargs):
            jax.debug.callback(lambda _: bqr_calls.append(1), jnp.max(d))
            return orig_bqr(d, **kwargs)

        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
        theta32 = jnp.asarray([-9.0], dtype=jnp.float32)
        ev32, grad32 = jax.jit(jax.value_and_grad(model32))(theta32)
        jax.effects_barrier()
    assert not bqr_calls, "Sparse 80x80 Einstein ring should take fast CR, not BQR fallback"
    assert bool(jnp.isfinite(ev32)) and bool(jnp.all(jnp.isfinite(grad32)))

    with jax.experimental.enable_x64(True):
        model64 = PixelizedImageProbModelOperator(
            image.astype(np.float64),
            noise.astype(np.float64),
            psf.astype(np.float64),
            dpix,
            phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        ev64, grad64 = jax.jit(jax.value_and_grad(model64))(jnp.asarray([-9.0], dtype=jnp.float64))

    np.testing.assert_allclose(float(ev32), float(ev64), rtol=0.0, atol=0.15)
    np.testing.assert_allclose(float(grad32[0]), float(grad64[0]), rtol=1e-2, atol=0.1)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("adaptive_rho", [0.0, 1.5])
def test_second_order_near_identity_reuses_cached_prior_with_zero_bqr_and_exact_grad(
    monkeypatch, adaptive_rho,
):
    """P1.2b(a): near_identity reuses cached prior BQR inverse with 0 runtime BQR and exact AD grads."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=12, reg_type="second-order", adaptive_rho=adaptive_rho,
    )
    phys.lens_mass[0].theta_E.to_static(0.6)
    adapt_kw = {"adapt_image": image.astype(np.float32)} if adaptive_rho > 0 else {}
    adapt_kw64 = {"adapt_image": image.astype(np.float64)} if adaptive_rho > 0 else {}

    with jax.experimental.enable_x64(False):
        model32 = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            preconditioner_type="gmg",
            evidence_logdet="slq",
            **adapt_kw,
        )
        state = model32._prepared.slq_prior_diagonal
        assert isinstance(state, SecondOrderPriorState)
        assert state.bqr_inv_factor is not None

        bqr_calls = []
        orig_bqr = slq_logdet.factor_2nd_order_bqr

        def spy_bqr(d, **kwargs):
            jax.debug.callback(lambda _: bqr_calls.append(1), jnp.max(d))
            return orig_bqr(d, **kwargs)

        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
        theta32 = jnp.asarray([14.0], dtype=jnp.float32)
        ev32, grad32 = jax.jit(jax.value_and_grad(model32))(theta32)
        jax.effects_barrier()
        assert not bqr_calls, "near_identity with cached prior must invoke 0 runtime BQR calls"
        assert bool(jnp.isfinite(ev32)) and bool(jnp.all(jnp.isfinite(grad32)))

    with jax.experimental.enable_x64(True):
        model64 = PixelizedImageProbModelOperator(
            image.astype(np.float64),
            noise.astype(np.float64),
            psf.astype(np.float64),
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            preconditioner_type="gmg",
            evidence_logdet="slq",
            **adapt_kw64,
        )
        theta64 = jnp.asarray([14.0], dtype=jnp.float64)
        ev64, grad64 = jax.jit(jax.value_and_grad(model64))(theta64)
        eps = 1e-4
        fd64 = float(
            (model64(theta64 + eps) - model64(theta64 - eps)) / (2.0 * eps)
        )

    np.testing.assert_allclose(float(ev32), float(ev64), rtol=1e-6, atol=1e-2)
    np.testing.assert_allclose(float(grad64[0]), fd64, rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(float(grad32[0]), float(grad64[0]), rtol=2e-2, atol=1e-4)


@pytest.mark.integration
@pytest.mark.slow
def test_second_order_dynamic_adaptive_cr_prior_uses_cr_and_falls_back_to_bqr(
    monkeypatch, request,
):
    """Static uniform Float64 prior cache eliminates prior CR/BQR even under dynamic rho/mass."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=12, reg_type="second-order", adaptive_rho=1.5,
    )
    with jax.experimental.enable_x64(False):
        model = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            adapt_image=image.astype(np.float32),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        assert model._prepared.slq_prior_diagonal is not None
        assert isinstance(model._prepared.slq_prior_diagonal, SecondOrderPriorState)
        theta = model.get_values("flat").astype(jnp.float32)

        bqr_calls = []
        orig_bqr = slq_logdet.factor_2nd_order_bqr
        orig_prior_bqr = slq_logdet._prior_bqr_state

        def spy_bqr(d, **kwargs):
            jax.debug.callback(lambda m: bqr_calls.append(bool(m > 0)), jnp.max(d))
            return orig_bqr(d, **kwargs)

        def forbid_prior_bqr(*args, **kwargs):
            raise AssertionError("runtime prior BQR must never run under static cache")

        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
        monkeypatch.setattr(slq_logdet, "_prior_bqr_state", forbid_prior_bqr)
        jax.clear_caches()
        request.addfinalizer(jax.clear_caches)

        val_cr, grad_cr = jax.jit(jax.value_and_grad(model))(theta)
        theta2 = theta.at[0].add(0.015).at[1].add(1.2)
        val_cr2, grad_cr2 = jax.jit(jax.value_and_grad(model))(theta2)
        jax.effects_barrier()
        assert bool(jnp.isfinite(val_cr)) and bool(jnp.all(jnp.isfinite(grad_cr)))
        assert bool(jnp.isfinite(val_cr2)) and bool(jnp.all(jnp.isfinite(grad_cr2)))
        assert bqr_calls == []
        monkeypatch.setattr(slq_logdet, "_prior_bqr_state", orig_prior_bqr)

        # Even if posterior CR fails dynamically, fallback runs 1 posterior BQR and 0 prior BQR.
        orig_cr = slq_logdet.try_second_order_cr

        def fail_posterior_cr(d):
            return orig_cr(-d - 1000.0)

        monkeypatch.setattr(slq_logdet, "try_second_order_cr", fail_posterior_cr)
        jax.clear_caches()
        bqr_calls.clear()

        val_fb, grad_fb = jax.jit(jax.value_and_grad(model))(theta)
        jax.effects_barrier()
        assert bool(jnp.isfinite(val_fb)) and bool(jnp.all(jnp.isfinite(grad_fb)))
        assert bqr_calls == [True]  # 1 posterior BQR, 0 prior BQR!
        assert abs(float(val_fb) - float(val_cr)) < 0.35

    with jax.experimental.enable_x64(True):
        image64, noise64, psf64, dpix64, mask64, phys64, bbox64 = _make_problem(
            n_src=12, reg_type="second-order", adaptive_rho=1.5,
        )
        model64 = PixelizedImageProbModelOperator(
            image64.astype(np.float64),
            noise64.astype(np.float64),
            psf64.astype(np.float64),
            dpix64,
            phys64,
            mask=mask64,
            fixed_source_bbox=bbox64,
            adapt_image=image64.astype(np.float64),
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        jax.clear_caches()
        val_fb64, grad_fb64 = jax.jit(jax.value_and_grad(model64))(
            theta.astype(jnp.float64)
        )
        jax.effects_barrier()
        np.testing.assert_allclose(float(val_fb), float(val_fb64), rtol=0.0, atol=5e-3)
        np.testing.assert_allclose(np.asarray(grad_fb), np.asarray(grad_fb64), rtol=2e-2, atol=2e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "k_steps",
    [
        2,
        pytest.param(5, marks=pytest.mark.slow),
        pytest.param(12, marks=pytest.mark.slow),
        16,
        pytest.param(48, marks=pytest.mark.slow),
    ],
)
def test_probing_gk_checkpoint_matches_exact_values_and_gradients(monkeypatch, request, k_steps):
    """P1.3: checkpointed Golub-Kahan scan preserves machine-precision primal and vmap(grad) parity."""
    with jax.experimental.enable_x64():
        n_vec = 6
        rng = np.random.default_rng(300 + k_steps)
        Q, _ = np.linalg.qr(rng.standard_normal((n_vec, n_vec)))
        Q_j = jnp.asarray(Q, dtype=jnp.float64)
        base_s = jnp.asarray([0.3, 0.7, 1.1, 1.8, 2.5, 4.0], dtype=jnp.float64)
        probes = jnp.eye(n_vec, dtype=jnp.float64)

        def loss(scale):
            s = base_s * scale
            G = (Q_j * s[None, :]) @ Q_j.T
            return probing_gk_slq_trace_log(
                lambda v: G @ v, lambda u: G.T @ u, probes, lanczos_steps=k_steps, u_size=n_vec,
            )

        scales = jnp.asarray([0.8, 1.5, 2.2], dtype=jnp.float64)
        vals, grads = jax.jit(jax.vmap(jax.value_and_grad(loss)))(scales)

        # Compare against un-checkpointed reference to machine precision.
        monkeypatch.setattr(jax, "checkpoint", lambda fn, *a, **kw: fn)
        jax.clear_caches()
        request.addfinalizer(jax.clear_caches)
        ref_vals, ref_grads = jax.jit(jax.vmap(jax.value_and_grad(loss)))(scales)
        np.testing.assert_allclose(np.asarray(vals), np.asarray(ref_vals), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(grads), np.asarray(ref_grads), rtol=1e-12, atol=1e-12)

        # Scaling G -> scale * G shifts log|B^T B| by 2 * n_vec * log(scale) for any k.
        expected_grads = 2.0 * n_vec / scales
        np.testing.assert_allclose(np.asarray(grads), np.asarray(expected_grads), rtol=1e-10, atol=1e-10)
        if k_steps >= n_vec:
            expected_vals = 2.0 * jnp.sum(jnp.log(base_s[None, :] * scales[:, None]), axis=1)
            np.testing.assert_allclose(np.asarray(vals), np.asarray(expected_vals), rtol=1e-10, atol=1e-10)


@pytest.mark.unit
def test_jax_dispatch_vectorized_branches_skips_cold_vmap_and_preserves_grad():
    """P1.3 & P2.3: vectorized_branches skips compiling vmap for cold branches while preserving exact grad."""
    def _count_custom_calls_outside_scan(jaxpr, target_marker):
        """Count occurrences of a marker shape outside scan bodies."""
        direct = 0
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "scan":
                continue
            for v in eqn.outvars:
                if getattr(v.aval, "shape", None) == target_marker:
                    direct += 1
            for param in eqn.params.values():
                items = param if isinstance(param, (tuple, list)) else (param,)
                for item in items:
                    if hasattr(item, "jaxpr"):
                        direct += _count_custom_calls_outside_scan(item.jaxpr, target_marker)
                    elif hasattr(item, "eqns"):
                        direct += _count_custom_calls_outside_scan(item, target_marker)
        return direct

    def cold_branch(x):
        # Distinct intermediate shape (13, 13) to verify no batched (4, 13, 13) outside scan.
        m = jnp.broadcast_to(x, (13, 13))
        return jnp.sum(jnp.sin(m))

    def hot_branch(x):
        m = jnp.broadcast_to(x, (7, 7))
        return jnp.sum(m * m)

    def run_switch(idx, x):
        return proposal_switch(idx, (cold_branch, hot_branch), x, vectorized_branches=(1,))

    size = 4
    xs = jnp.asarray([0.5, 1.0, -0.7, 1.3], dtype=jnp.float32)
    idx_hot = jnp.asarray([1, 1, 1, 1], dtype=jnp.int32)
    idx_cold = jnp.asarray([0, 0, 0, 0], dtype=jnp.int32)
    idx_mixed = jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)

    closed = jax.make_jaxpr(jax.vmap(jax.value_and_grad(run_switch, argnums=1)))(idx_mixed, xs)
    assert _count_custom_calls_outside_scan(closed.jaxpr, (size, 13, 13)) == 0
    assert _count_custom_calls_outside_scan(closed.jaxpr, (size, 7, 7)) >= 1

    vg_scalar = jax.jit(jax.value_and_grad(run_switch, argnums=1))
    vg_vmap = jax.jit(jax.vmap(jax.value_and_grad(run_switch, argnums=1)))
    for idxs in (idx_hot, idx_cold, idx_mixed, idx_mixed[:1]):
        x_in = xs[: idxs.shape[0]]
        vals, grads = vg_vmap(idxs, x_in)
        for i in range(idxs.shape[0]):
            v_i, g_i = vg_scalar(idxs[i], x_in[i])
            np.testing.assert_allclose(float(vals[i]), float(v_i), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(float(grads[i]), float(g_i), rtol=1e-6, atol=1e-6)

    # Verify proposal_cond(vectorized_false=False) and partition_array_leaves roundtrip.
    def run_cond(flag, x):
        return proposal_cond(flag, hot_branch, cold_branch, x, vectorized_true=True, vectorized_false=False)

    flags = jnp.asarray([True, False, True, False])
    vc, gc = jax.jit(jax.vmap(jax.value_and_grad(run_cond, argnums=1)))(flags, xs)
    vm, gm = vg_vmap(jnp.where(flags, 1, 0), xs)
    np.testing.assert_allclose(np.asarray(vc), np.asarray(vm), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gc), np.asarray(gm), rtol=1e-6, atol=1e-6)

    tree = (jnp.asarray(1.5, dtype=jnp.float32), jnp.asarray(3, dtype=jnp.int32), None, 2.5, "meta")
    diff, nondiff, static, kinds, treedef = partition_array_leaves(tree)
    assert len(diff) == 2 and len(nondiff) == 1 and static == ["meta"]
    rebuilt = unpartition_array_leaves(diff, nondiff, static, kinds, treedef)
    assert rebuilt[2] is None and rebuilt[4] == "meta"
    np.testing.assert_allclose(float(rebuilt[0]), 1.5)
    assert int(rebuilt[1]) == 3
    np.testing.assert_allclose(float(rebuilt[3]), 2.5)


def _collect_scans_and_remats(jaxpr):
    """Recursively collect ``scan`` (length, out_shapes) and ``remat2`` counts."""
    scans = []
    remats = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            scans.append((
                eqn.params.get("length"),
                tuple(getattr(v.aval, "shape", ()) for v in eqn.outvars),
            ))
        elif eqn.primitive.name == "remat2":
            remats += 1
        for param in eqn.params.values():
            items = param if isinstance(param, (tuple, list)) else (param,)
            for item in items:
                if hasattr(item, "jaxpr"):
                    sub_scans, sub_remats = _collect_scans_and_remats(item.jaxpr)
                    scans.extend(sub_scans)
                    remats += sub_remats
                elif hasattr(item, "eqns"):
                    sub_scans, sub_remats = _collect_scans_and_remats(item)
                    scans.extend(sub_scans)
                    remats += sub_remats
    return scans, remats


@pytest.mark.unit
@pytest.mark.parametrize("driver", ["gk", "lanczos"])
@pytest.mark.parametrize("k_steps, expected_bwd_batch", [(16, 4), (24, 2)])
def test_probing_slq_decouples_forward_vmap_from_checkpointed_backward_chunking(
    driver, k_steps, expected_bwd_batch,
):
    """Ticket 01: forward runs all probes via vmap without basis VJP residuals; backward uses checkpointed lax.map."""
    with jax.experimental.enable_x64():
        n_vec = 8
        n_probes = 8
        rng = np.random.default_rng(400 + k_steps)
        Q, _ = np.linalg.qr(rng.standard_normal((n_vec, n_vec)))
        Q_j = jnp.asarray(Q, dtype=jnp.float64)
        base_s = jnp.linspace(0.4, 2.5, n_vec, dtype=jnp.float64)
        probes = jnp.eye(n_vec, dtype=jnp.float64)

        def loss(scale):
            s = base_s * scale
            G = (Q_j * s[None, :]) @ Q_j.T
            if driver == "gk":
                return probing_gk_slq_trace_log(
                    lambda v: G @ v, lambda u: G.T @ u, probes, lanczos_steps=k_steps, u_size=n_vec,
                )
            return probing_slq_trace_log(lambda v: G @ v, probes, lanczos_steps=k_steps)

        scale0 = jnp.asarray(1.5, dtype=jnp.float64)

        fwd_jaxpr = jax.make_jaxpr(loss)(scale0).jaxpr
        fwd_scans, fwd_remats = _collect_scans_and_remats(fwd_jaxpr)
        assert fwd_remats == 0
        assert len(fwd_scans) == 1
        assert fwd_scans[0][0] == k_steps
        assert (n_probes, k_steps, n_vec) in fwd_scans[0][1]

        _, pullback = jax.vjp(loss, scale0)
        assert not any(
            k_steps in getattr(leaf, "shape", ()) for leaf in jax.tree.leaves(pullback)
        )

        vg_jaxpr = jax.make_jaxpr(jax.value_and_grad(loss))(scale0).jaxpr
        vg_scans, vg_remats = _collect_scans_and_remats(vg_jaxpr)
        assert vg_remats >= 1
        expected_n_chunks = n_probes // expected_bwd_batch
        assert any(
            length == expected_n_chunks and (expected_n_chunks, expected_bwd_batch, n_vec) in shapes
            for length, shapes in vg_scans
        )

        val, grad = jax.jit(jax.value_and_grad(loss))(scale0)
        factor = 2.0 if driver == "gk" else 1.0
        expected_val = factor * jnp.sum(jnp.log(base_s * scale0))
        expected_grad = factor * n_vec / scale0
        np.testing.assert_allclose(float(val), float(expected_val), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(float(grad), float(expected_grad), rtol=1e-10, atol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize(
    "driver,sum_mode,k_steps",
    [
        pytest.param("gk", True, 6, id="gk-sum-k6"),
        pytest.param("gk", False, 24, id="gk-mean-k24"),
        pytest.param("lanczos", False, 6, id="lanczos-mean-k6"),
        pytest.param("lanczos", True, 24, id="lanczos-sum-k24"),
    ],
)
def test_probing_slq_custom_vjp_handles_mixed_closures_sum_mode_and_vmap_grad(
    driver, sum_mode, k_steps,
):
    """Ticket 01: custom VJP handles mixed float/int/bool closures, sum_mode, and grad(sum(vmap))."""
    with jax.experimental.enable_x64():
        n_vec = 6
        static_weights = np.array([0.6, 0.9, 1.3, 1.7, 2.1, 2.6], dtype=np.float64)
        rng = np.random.default_rng(701)
        probes_9 = jnp.asarray(rng.choice([-1.0, 1.0], size=(9, n_vec)), dtype=jnp.float64)
        probes_2 = probes_9[:2]

        def make_eval(probes_arr, steps, sm):
            def fn(a, perm, active_mask):
                weights_j = jnp.asarray(static_weights, dtype=jnp.float64)
                diag = a * weights_j[perm] * jnp.where(active_mask, 1.0, 0.5)
                if driver == "gk":
                    return probing_gk_slq_trace_log(
                        lambda v: diag * v,
                        lambda u: diag * u,
                        probes_arr,
                        lanczos_steps=steps,
                        u_size=n_vec,
                        sum_mode=sm,
                    )
                return probing_slq_trace_log(
                    lambda v: diag * v,
                    probes_arr,
                    lanczos_steps=steps,
                    sum_mode=sm,
                )

            return fn

        a0 = jnp.asarray(1.4, dtype=jnp.float64)
        perm0 = jnp.asarray([2, 0, 5, 1, 4, 3], dtype=jnp.int32)
        mask0 = jnp.asarray([True, False, True, True, False, True], dtype=jnp.bool_)

        a_batch = jnp.asarray([1.1, 1.7, 2.4], dtype=jnp.float64)
        perm_batch = jnp.asarray([
            [2, 0, 5, 1, 4, 3],
            [0, 1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1, 0],
        ], dtype=jnp.int32)
        mask_batch = jnp.asarray([
            [True, False, True, True, False, True],
            [True, True, True, False, False, True],
            [False, True, False, True, True, True],
        ], dtype=jnp.bool_)

        with jax.checking_leaks():
            fn = make_eval(probes_9, k_steps, sum_mode)
            vg_scalar = jax.jit(jax.value_and_grad(fn))
            val, grad_a = vg_scalar(a0, perm0, mask0)
            eps = 1e-6
            v_hi, _ = vg_scalar(a0 + eps, perm0, mask0)
            v_lo, _ = vg_scalar(a0 - eps, perm0, mask0)
            fd_a = float((v_hi - v_lo) / (2.0 * eps))
            np.testing.assert_allclose(float(grad_a), fd_a, rtol=1e-7, atol=1e-8)

            if not sum_mode:
                fn_sum = make_eval(probes_9, k_steps, True)
                val_s, grad_s = jax.jit(jax.value_and_grad(fn_sum))(a0, perm0, mask0)
                scale_expected = 1.0 / probes_9.shape[0]
                np.testing.assert_allclose(
                    float(val), float(val_s) * scale_expected, rtol=1e-12, atol=1e-12,
                )
                np.testing.assert_allclose(
                    float(grad_a), float(grad_s) * scale_expected, rtol=1e-12, atol=1e-12,
                )

            v_vm, g_vm = jax.jit(jax.vmap(jax.value_and_grad(fn)))(a_batch, perm_batch, mask_batch)
            g_sum_vm = jax.jit(
                jax.grad(lambda ab: jnp.sum(jax.vmap(fn)(ab, perm_batch, mask_batch)))
            )(a_batch)
            for i in range(a_batch.shape[0]):
                vi, gi = vg_scalar(a_batch[i], perm_batch[i], mask_batch[i])
                np.testing.assert_allclose(float(v_vm[i]), float(vi), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(float(g_vm[i]), float(gi), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(float(g_sum_vm[i]), float(gi), rtol=1e-12, atol=1e-12)

            if k_steps == 6:
                fn_small = make_eval(probes_2, 6, sum_mode)
                vg_small = jax.jit(jax.value_and_grad(fn_small))
                _, grad_small = vg_small(a0, perm0, mask0)
                s_hi, _ = vg_small(a0 + 1e-6, perm0, mask0)
                s_lo, _ = vg_small(a0 - 1e-6, perm0, mask0)
                np.testing.assert_allclose(
                    float(grad_small), float((s_hi - s_lo) / 2e-6), rtol=1e-7, atol=1e-8,
                )


@pytest.mark.integration
@pytest.mark.parametrize(
    "reg_type",
    [
        pytest.param("zero-order", marks=pytest.mark.slow),
        pytest.param("first-order", marks=pytest.mark.slow),
        "second-order",
    ],
)
def test_slq_operator_decoupled_vjp_preserves_scalar_batched_and_vmap_grad_parity(reg_type):
    """Ticket 01: end-to-end operator SLQ preserves Float64 FD and vmap(grad) parity."""
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_problem(
            n_src=8, reg_type=reg_type, adaptive_rho=0.8, with_lens=False,
        )
        op = PixelizedImageProbModelOperator(
            image,
            noise,
            psf,
            dpix,
            phys,
            mask=mask,
            nsub=1,
            solver_type="pcg",
            fixed_source_bbox=bbox,
            adapt_image=image,
            evidence_logdet="slq",
            preconditioner_type="gmg",
            slq_probing_stride=2,
            slq_lanczos_steps=5,
        )
        op.pcg_rtol = 1e-11
        theta = op.get_values("flat").astype(jnp.float64)

        vg = jax.jit(jax.value_and_grad(op))
        val, grad = vg(theta)
        assert bool(jnp.isfinite(val)) and bool(jnp.all(jnp.isfinite(grad)))

        eps = 1e-5
        fd = []
        for i in range(theta.size):
            e = jax.nn.one_hot(i, theta.size, dtype=jnp.float64)
            v_hi, _ = vg(theta + eps * e)
            v_lo, _ = vg(theta - eps * e)
            fd.append(float((v_hi - v_lo) / (2.0 * eps)))
        np.testing.assert_allclose(grad, fd, rtol=1e-3, atol=1e-4)

        proposals = jnp.stack([
            theta,
            theta + jnp.asarray([0.02, -0.3], dtype=jnp.float64),
        ])
        vals_vm, grads_vm = jax.jit(jax.vmap(jax.value_and_grad(op)))(proposals)
        for i in range(proposals.shape[0]):
            vi, gi = vg(proposals[i])
            np.testing.assert_allclose(float(vals_vm[i]), float(vi), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(grads_vm[i]), np.asarray(gi), rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "reg_type, default_stride, default_steps, override_stride, override_steps",
    [
        ("zero-order", 4, 12, 3, 6),
        ("first-order", 3, 12, 4, 10),
        ("second-order", 3, 8, 4, 12),
    ],
)
def test_slq_default_probe_budgets_and_explicit_overrides(
    reg_type, default_stride, default_steps, override_stride, override_steps,
):
    """Ticket 02: default SLQ probe budgets are recalibrated and explicit overrides apply."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=8, reg_type=reg_type,
    )
    common = dict(
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
    )

    model_default = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        **common,
    )
    assert model_default.slq_probing_stride == default_stride
    assert model_default.slq_lanczos_steps == default_steps
    assert model_default._slq_logdet._stride == default_stride
    assert model_default._slq_logdet._lanczos_steps == default_steps

    model_override = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        **common,
        slq_probing_stride=override_stride,
        slq_lanczos_steps=override_steps,
    )
    assert model_override.slq_probing_stride == override_stride
    assert model_override.slq_lanczos_steps == override_steps
    assert model_override._slq_logdet._stride == override_stride
    assert model_override._slq_logdet._lanczos_steps == override_steps


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "reg_type, batch_sizes",
    [
        ("first-order", (1, 5)),
        ("second-order", (1, 3)),
        ("zero-order", (1, 5)),
    ],
)
def test_slq_batched_likelihood_matches_scalar_on_remainder_and_unit_batches(
    reg_type, batch_sizes,
):
    """Ticket 02: make_likelihood matches scalar across unit and non-divisible remainder batches."""
    image, noise, psf, dpix, mask, phys, bbox = _make_problem(
        n_src=10, reg_type=reg_type,
    )
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
    )
    chunk_size = default_vectorized_chunk_size(model)
    assert chunk_size is not None and chunk_size < max(batch_sizes)
    assert max(batch_sizes) % chunk_size != 0
    theta0 = model.get_values("flat").astype(jnp.float32)
    max_n = max(batch_sizes)
    all_points = jnp.stack([
        theta0 + jnp.asarray([0.003 * i, -0.08 * (i - 2)], dtype=jnp.float32)
        for i in range(max_n)
    ])

    ll_scalar = make_likelihood(model, vectorized=False)
    ll_vec = make_likelihood(model, vectorized=True)
    ll_c1 = make_likelihood(model, vectorized=True, vectorized_chunk_size=1)
    scalar_vals = np.asarray([ll_scalar(pt) for pt in all_points], dtype=np.float32)
    assert np.all(np.isfinite(scalar_vals))

    for bs in batch_sizes:
        batched = np.asarray(ll_vec(all_points[:bs]))
        assert batched.shape == (bs,)
        assert np.all(np.isfinite(batched))
        np.testing.assert_allclose(batched, scalar_vals[:bs], rtol=1e-4, atol=1e-3)

    c1_vals = np.asarray(ll_c1(all_points))
    assert c1_vals.shape == (max_n,)
    np.testing.assert_allclose(c1_vals, scalar_vals, rtol=1e-4, atol=1e-3)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "reg_type, expected_stride, expected_steps",
    [
        ("zero-order", 4, 12),
        ("first-order", 3, 12),
        ("second-order", 3, 8),
    ],
)
def test_slq_recalibrated_defaults_float64_accuracy_and_gradients(
    reg_type, expected_stride, expected_steps,
):
    """Ticket 02: recalibrated SLQ defaults pass Float64 Dense parity, FD grads, and vmap(grad)."""
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_problem(
            n_src=12, reg_type=reg_type, adaptive_rho=1.0, with_lens=True,
        )
        dense = PixelizedImageProbModel(
            image,
            noise,
            psf,
            dpix,
            phys,
            mask=mask,
            nsub=2,
            solver_type="cholesky",
            fixed_source_bbox=bbox,
            adapt_image=image,
        )
        op = PixelizedImageProbModelOperator(
            image,
            noise,
            psf,
            dpix,
            phys,
            mask=mask,
            nsub=2,
            solver_type="pcg",
            fixed_source_bbox=bbox,
            adapt_image=image,
            evidence_logdet="slq",
            preconditioner_type="gmg",
        )
        assert op.slq_probing_stride == expected_stride
        assert op.slq_lanczos_steps == expected_steps
        op.pcg_rtol = 1e-11
        op.pcg_max_iter = 800
        theta = op.get_values("flat").astype(jnp.float64)

        ev_dense = float(dense(theta))
        res_op, diag_op = op.evaluate_with_diagnostics(theta)
        assert diag_op.valid and diag_op.evidence_valid
        assert abs(float(res_op.log_evidence) - ev_dense) < 1.5

        op_eval = jax.jit(op)
        vg = jax.jit(jax.value_and_grad(op))
        val, grad = vg(theta)
        assert bool(jnp.isfinite(val)) and bool(jnp.all(jnp.isfinite(grad)))

        eps = 1e-5
        fd = [
            float((op_eval(theta + eps * jax.nn.one_hot(i, theta.size, dtype=jnp.float64))
                   - op_eval(theta - eps * jax.nn.one_hot(i, theta.size, dtype=jnp.float64))) / (2.0 * eps))
            for i in range(theta.size)
        ]
        np.testing.assert_allclose(grad, fd, rtol=1e-3, atol=1e-4)

        proposals = jnp.stack([
            theta,
            theta + jnp.asarray([0.015, -0.25], dtype=jnp.float64),
        ])
        vals_vm, grads_vm = jax.jit(jax.vmap(jax.value_and_grad(op)))(proposals)
        for i in range(proposals.shape[0]):
            vi, gi = vg(proposals[i])
            np.testing.assert_allclose(float(vals_vm[i]), float(vi), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(grads_vm[i]), np.asarray(gi), rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "reg_type,n_src,envelope",
    [
        pytest.param("zero-order", 4, "asinh", id="zero-n4-asinh"),
        pytest.param("first-order", 8, "pow1", id="first-n8-pow1"),
    ],
)
def test_slq_small_and_large_grid_rejects_overflowed_scale_with_nan_grad(
    reg_type, n_src, envelope,
):
    """Overflowed scale invalidates SLQ evidence (including small exact & large z-space grids)."""
    with jax.experimental.enable_x64(False):
        image, noise, psf, dpix, mask, phys_base, bbox = _make_problem(
            n_src=n_src, reg_type=reg_type, adaptive_rho=2.0,
        )
        src = PixelizedSourceModel(
            n=n_src,
            log_lambda_reg=ParamU("log_lambda_reg", -3.0),
            regularization_type=reg_type,
            adaptive_reg_rho=ParamU("adaptive_reg_rho", 2.0),
            adaptive_reg_envelope=envelope,
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        src.log_lambda_reg.to_dynamic()
        src.adaptive_reg_rho.to_dynamic()
        phys = phys_base.__class__(lens_mass=phys_base.lens_mass, source_light=[src])
        adapt_ref = image.astype(np.float32).copy()
        adapt_ref[:, :adapt_ref.shape[1] // 2] = 0.0
        model = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            adapt_image=adapt_ref,
            evidence_logdet="slq",
            slq_probing_stride=2,
            slq_lanczos_steps=4,
        )
        # Ensure adaptive_reg_rho slot receives 200.0 regardless of dynamic param ordering.
        names = [p.name for p in model.get_dynamic_params()]
        ov_map = {"theta_E": 0.65, "log_lambda_reg": -3.0, "adaptive_reg_rho": 200.0}
        ov = jnp.asarray([ov_map[name] for name in names], dtype=jnp.float32)
        res, diag = model.evaluate_with_diagnostics(ov)
        score, grad = jax.jit(jax.value_and_grad(model))(ov)
        assert not bool(res.solver_info.converged) and not diag.valid and not diag.evidence_valid
        assert float(score) == -1.0e10
        assert bool(jnp.all(jnp.isnan(grad)))
