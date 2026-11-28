"""Unit and integration tests for Galerkin GMG and operator kernel optimizations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation.LensImage._pixelized_psf import (
    prepare_permuted_stencil,
    render_source,
    render_source_adjoint,
    render_source_adjoint_permuted,
    render_source_permuted,
)
from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized_operator import PixelizedLensOperator
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    GaussianEllipse,
    PhysicalModel,
    PixelizedSourceModel,
    SIE,
    SersicEllipse,
)
from TinyLensGpu.utils.cg_solver import (
    BlockSchurPreconditioner,
    FastBlockDiagPreconditioner,
    apply_preconditioner,
    preconditioner_diagonal,
)
from TinyLensGpu.utils.gmg_preconditioner import (
    StaticGMGHierarchy,
    apply_gmg,
    build_gmg_preconditioner,
)
from TinyLensGpu.utils.lensing.mapping import lens_mapping_operator_from


def _make_lens_scene(*, n_src=16, reg_type="first-order", adaptive_rho=0.0, lens_mode="none"):
    npix = 24
    dpix = 0.1
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r2 = cx**2 + cy**2

    # Simple smooth Gaussian PSF
    py, px = np.indices((7, 7)) - 3.0
    psf = np.exp(-0.5 * (px**2 + py**2) / 1.1**2)
    psf = (psf / psf.sum()).astype(np.float32)

    # Mock lensed arc + optional lens light
    ring = 0.8 * np.exp(-0.5 * ((np.sqrt(r2) - 0.65) / 0.12) ** 2)
    lens_comp = 0.5 * np.exp(-r2 / (2.0 * 0.25**2)) if lens_mode != "none" else 0.0
    rng = np.random.default_rng(123)
    noise = np.full((npix, npix), 0.03, dtype=np.float32)
    image = (ring + lens_comp + 0.01 * rng.standard_normal((npix, npix))).astype(np.float32)
    mask = np.sqrt(r2) > 1.05

    sie = SIE(
        theta_E=ParamU("theta_E", 0.65),
        e1=0.08,
        e2=-0.04,
        center_x=0.0,
        center_y=0.0,
    )
    sie.theta_E.to_dynamic()
    src = PixelizedSourceModel(
        n=n_src,
        log_lambda_reg=ParamU("log_lambda_reg", -3.0),
        regularization_type=reg_type,
        interpolation="cubic_hermite",
        adaptive_reg_rho=adaptive_rho,
    )
    src.log_lambda_reg.to_dynamic()

    lens_light = []
    if lens_mode == "sersic":
        ll = SersicEllipse(
            R_sersic=0.35, n_sersic=2.0, e1=0.02, e2=-0.01, center_x=0.0, center_y=0.0, Ie=1.0,
        )
        ll.Ie.to_static(1.0)
        lens_light = [ll]
    elif lens_mode == "mge":
        for sig in (0.12, 0.22, 0.38, 0.60):
            g = GaussianEllipse(flux=1.0, sigma=sig, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
            g.flux.to_static(1.0)
            lens_light.append(g)

    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=lens_light)
    bbox = (-0.6, 0.6, -0.6, 0.6)
    return image, noise, psf, dpix, mask, phys, bbox


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("n", [10, 15, 25, 32])
@pytest.mark.parametrize("adaptive", [False, True])
def test_gmg_operator_is_symmetric_positive_definite(reg_type, n, adaptive):
    rng = np.random.default_rng(7)
    d_2d = jnp.asarray(rng.uniform(0.5, 25.0, size=(n, n)), dtype=jnp.float32)
    scale_2d = (
        jnp.asarray(np.exp(rng.uniform(0.0, 2.5, size=(n, n))), dtype=jnp.float32)
        if adaptive
        else None
    )
    hier = StaticGMGHierarchy(n, reg_type)
    gmg = build_gmg_preconditioner(
        hier, d_2d, jnp.asarray(1e-2, dtype=jnp.float32), jnp.asarray(1.2, dtype=jnp.float32),
        scale_2d,
    )

    x = jnp.asarray(rng.standard_normal(n * n), dtype=jnp.float32)
    y = jnp.asarray(rng.standard_normal(n * n), dtype=jnp.float32)
    mx = apply_gmg(gmg, x)
    my = apply_gmg(gmg, y)

    assert jnp.all(jnp.isfinite(mx))
    assert float(jnp.dot(x, mx)) > 0.0
    assert float(jnp.dot(y, my)) > 0.0
    lhs = float(jnp.dot(x, my))
    rhs = float(jnp.dot(y, mx))
    scale = max(float(jnp.linalg.norm(x) * jnp.linalg.norm(my)), 1.0)
    assert abs(lhs - rhs) <= 1e-4 * scale
    assert preconditioner_diagonal(gmg, n * n).shape == (n * n,)
    assert jnp.all(preconditioner_diagonal(gmg, n * n) > 0.0)


@pytest.mark.unit
def test_gmg_hierarchy_float64_factorization_stable_on_64x64_second_order():
    hier = StaticGMGHierarchy(64, "second-order")
    assert hier.sizes == (64, 32, 16, 8)
    eigs = np.linalg.eigvalsh(hier._Rc_f64)
    assert float(np.min(eigs)) > 0.0

    rng = np.random.default_rng(11)
    d_2d = jnp.asarray(rng.uniform(0.0, 50.0, size=(64, 64)), dtype=jnp.float32)
    x = jnp.asarray(rng.standard_normal(64 * 64), dtype=jnp.float32)
    for log_lam in (-12.0, -5.0, 2.0):
        gmg = build_gmg_preconditioner(
            hier, d_2d, jnp.exp(jnp.asarray(log_lam, dtype=jnp.float32)),
            jnp.asarray(1.5, dtype=jnp.float32),
        )
        mx = apply_gmg(gmg, x)
        assert jnp.all(jnp.isfinite(mx))
        assert float(jnp.dot(x, mx)) > 0.0


@pytest.mark.unit
def test_permuted_stencil_matches_reference_and_preserves_knot_autodiff():
    with jax.experimental.enable_x64():
        n = 6
        x_min, x_max, y_min, y_max = -0.5, 0.5, -0.5, 0.5
        # Include exact grid knots (t=0 where Catmull-Rom w_0 == 0, dw_0/dt != 0)
        # and out-of-support rays.
        base_beta = jnp.asarray(
            [
                [-0.5, -0.5],
                [-0.1, 0.1],
                [0.0, 0.0],
                [0.25, -0.25],
                [2.5, 2.5],     # out of support
                [-3.0, 0.0],    # out of support
                [0.3, 0.3],
                [0.1, -0.1],
            ],
            dtype=jnp.float64,
        )
        source = jnp.linspace(0.2, 1.8, n * n, dtype=jnp.float64)
        brightness = jnp.asarray([0.7, -0.4], dtype=jnp.float64)
        groups = jnp.asarray([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
        parents = jnp.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=jnp.int32)

        for interp in ("bilinear", "cubic_hermite"):
            def fwd_ref(shift):
                w, idx, _ = lens_mapping_operator_from(
                    base_beta + shift, x_min, x_max, y_min, y_max, n, interpolation=interp,
                )
                return jnp.dot(
                    brightness,
                    render_source(source, w, idx, parents, 2, 2, groups),
                )

            def fwd_perm(shift):
                w, idx, sup = lens_mapping_operator_from(
                    base_beta + shift, x_min, x_max, y_min, y_max, n, interpolation=interp,
                )
                wp, ip = prepare_permuted_stencil(w, idx, sup, groups, 2, 2, n * n)
                return jnp.dot(brightness, render_source_permuted(source, wp, ip))

            def adj_ref(shift):
                w, idx, _ = lens_mapping_operator_from(
                    base_beta + shift, x_min, x_max, y_min, y_max, n, interpolation=interp,
                )
                return jnp.dot(source, render_source_adjoint(brightness, w, idx, parents, 2, n * n))

            def adj_perm(shift):
                w, idx, sup = lens_mapping_operator_from(
                    base_beta + shift, x_min, x_max, y_min, y_max, n, interpolation=interp,
                )
                wp, ip = prepare_permuted_stencil(w, idx, sup, groups, 2, 2, n * n)
                return jnp.dot(source, render_source_adjoint_permuted(brightness, wp, ip, n * n))

            s0 = jnp.asarray(0.0, dtype=jnp.float64)
            np.testing.assert_allclose(fwd_perm(s0), fwd_ref(s0), atol=1e-13)
            np.testing.assert_allclose(adj_perm(s0), adj_ref(s0), atol=1e-13)
            np.testing.assert_allclose(jax.grad(fwd_perm)(s0), jax.grad(fwd_ref)(s0), atol=1e-12)
            np.testing.assert_allclose(jax.grad(adj_perm)(s0), jax.grad(adj_ref)(s0), atol=1e-12)


@pytest.mark.unit
def test_one_solve_block_schur_matches_legacy_two_solve():
    with jax.experimental.enable_x64():
        rng = np.random.default_rng(19)
        n_blocks, b, n_l = 4, 4, 3
        n_s = n_blocks * b
        chols = []
        for _ in range(n_blocks):
            m = rng.standard_normal((b, b))
            a = m @ m.T + 2.0 * np.eye(b)
            chols.append(np.linalg.cholesky(a))
        chols = jnp.asarray(np.stack(chols, axis=0), dtype=jnp.float64)
        masks = jnp.arange(n_s, dtype=jnp.int32).reshape(n_blocks, b)
        cross = jnp.asarray(0.1 * rng.standard_normal((n_s, n_l)), dtype=jnp.float64)

        eye_b = jnp.eye(b, dtype=jnp.float64)
        linvs = jax.vmap(lambda L: jax.scipy.linalg.solve_triangular(L, eye_b, lower=True))(chols)
        fast_blk = FastBlockDiagPreconditioner(chols, linvs, masks)
        inv_cross = jax.vmap(
            lambda col: apply_preconditioner(fast_blk, col), in_axes=1, out_axes=1
        )(cross)
        lens_mat = 5.0 * jnp.eye(n_l, dtype=jnp.float64) + cross.T @ inv_cross
        schur = lens_mat - cross.T @ inv_cross
        schur_chol = jnp.linalg.cholesky(schur)
        schur_linv = jax.scipy.linalg.solve_triangular(
            schur_chol, jnp.eye(n_l, dtype=jnp.float64), lower=True
        )

        legacy = BlockSchurPreconditioner(chols, masks, cross, schur_chol)
        fast = BlockSchurPreconditioner(
            fast_blk, None, cross, schur_chol, inv_cross=inv_cross, schur_linv=schur_linv,
        )

        rhs = jnp.asarray(rng.standard_normal(n_s + n_l), dtype=jnp.float64)
        np.testing.assert_allclose(
            apply_preconditioner(fast, rhs), apply_preconditioner(legacy, rhs), atol=1e-12
        )
        np.testing.assert_allclose(
            preconditioner_diagonal(fast, n_s + n_l),
            preconditioner_diagonal(legacy, n_s + n_l),
            atol=1e-12,
        )


@pytest.mark.integration
@pytest.mark.parametrize("lens_mode, x64, cached", [
    ("sersic", False, True), ("mge", False, False), ("mge", True, True),
])
def test_joint_pcg_prepares_inverse_schur_factor(monkeypatch, lens_mode, x64, cached):
    with jax.experimental.enable_x64(x64):
        image, noise, psf, dpix, mask, phys, bbox = _make_lens_scene(
            n_src=14, lens_mode=lens_mode,
        )
        dtype = np.float64 if x64 else np.float32
        model = PixelizedImageProbModelOperator(
            image.astype(dtype), noise.astype(dtype), psf.astype(dtype), dpix, phys,
            mask=mask, fixed_source_bbox=bbox, solver_type="pcg",
        )
        build = model._build_block_schur_preconditioner

        def check_factor(*args):
            preconditioner, cross = build(*args)
            assert (preconditioner.schur_linv is not None) == cached
            if cached:
                rhs = jnp.linspace(-1.0, 1.0, sum(cross.shape), dtype=cross.dtype)
                np.testing.assert_allclose(
                    apply_preconditioner(preconditioner, rhs),
                    apply_preconditioner(preconditioner._replace(schur_linv=None), rhs),
                    rtol=5e-5, atol=1e-7,
                )
            return preconditioner, cross

        monkeypatch.setattr(model, "_build_block_schur_preconditioner", check_factor)
        result = model.evaluate(model.get_values())
        assert result.solver_info.converged


@pytest.mark.unit
@pytest.mark.parametrize("n_src,block_size", [(12, 4), (10, 5), (11, 4)])
def test_build_data_blocks_uniform_and_ragged(n_src, block_size):
    image, noise, psf, dpix, mask, phys, bbox = _make_lens_scene(n_src=n_src)
    cfg = SimulatorConfig(dpix=dpix, npix=image.shape[0], psf_kernel=psf, nsub=2, mask=mask)
    sim = PixelizedLensOperator(phys, cfg)
    noise_1d = jnp.asarray(noise[~mask])
    blocks, pixels = sim.build_data_blocks(noise_1d, *bbox, block_size=block_size)
    if n_src % block_size == 0:
        nb = n_src // block_size
        assert blocks.shape == (nb * nb, block_size**2, block_size**2)
        assert pixels.shape == (nb * nb, block_size**2)
        # Symmetric (within float32 GPU atomic-add tolerance) and PSD blocks
        np.testing.assert_allclose(blocks, jnp.swapaxes(blocks, -1, -2), rtol=1e-5, atol=1e-5)
        assert float(jnp.min(jnp.linalg.eigvalsh(blocks))) >= -1e-5
    else:
        assert isinstance(blocks, list) and isinstance(pixels, list)
        assert sum(int(p.size) for p in pixels) == n_src * n_src


@pytest.mark.integration
@pytest.mark.parametrize("solver_type", ["pcg", "pnpg", "schur_apg"])
@pytest.mark.parametrize("lens_mode", ["none", "sersic", "mge"])
def test_gmg_matches_block_preconditioner_across_solvers(solver_type, lens_mode):
    image, noise, psf, dpix, mask, phys, bbox = _make_lens_scene(
        n_src=14, reg_type="first-order", lens_mode=lens_mode,
    )
    common = dict(
        mask=mask,
        nsub=2,
        block_size=7,
        solver_type=solver_type,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
        pnpg_rtol=5e-3,
        schur_apg_rtol=5e-3,
    )
    m_gmg = PixelizedImageProbModelOperator(
        image, noise, psf, dpix, phys, **common, preconditioner_type="gmg",
    )
    m_blk = PixelizedImageProbModelOperator(
        image, noise, psf, dpix, phys, **common, preconditioner_type="block",
    )
    m_gmg.pcg_rtol = m_blk.pcg_rtol = 1e-6
    theta = m_gmg.get_values("flat")

    r_gmg = m_gmg.evaluate(theta)
    r_blk = m_blk.evaluate(theta)

    assert bool(r_gmg.solver_info.converged)
    assert bool(r_blk.solver_info.converged)
    atol = 1e-3 if solver_type == "pcg" else 5e-2
    np.testing.assert_allclose(r_gmg.model_image, r_blk.model_image, atol=atol, rtol=1e-2)
    np.testing.assert_allclose(r_gmg.log_evidence, r_blk.log_evidence, atol=0.5, rtol=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_gmg_pcg_vmap_and_implicit_grad(reg_type):
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_lens_scene(
            n_src=12, reg_type=reg_type, adaptive_rho=1.0, lens_mode="sersic",
        )
        model = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            adapt_image=image,
            preconditioner_type="gmg",
            evidence_logdet="slq",
        )
        model.pcg_rtol = 1e-10
        theta0 = model.get_values("flat").astype(jnp.float64)
        batch = jnp.stack([theta0, theta0 + jnp.asarray([0.02, 0.5], dtype=jnp.float64)])
        res = jax.jit(jax.vmap(model.evaluate))(batch)
        assert bool(jnp.all(res.solver_info.converged))
        assert bool(jnp.all(jnp.isfinite(res.log_evidence)))

        g_ad = jax.grad(model)(theta0)
        assert bool(jnp.all(jnp.isfinite(g_ad)))
        eps = 1e-5
        g_fd = []
        for i in range(theta0.size):
            e = jax.nn.one_hot(i, theta0.size, dtype=jnp.float64)
            g_fd.append(float((model(theta0 + eps * e) - model(theta0 - eps * e)) / (2 * eps)))
        np.testing.assert_allclose(g_ad, g_fd, rtol=5e-3, atol=1e-4)


@pytest.mark.unit
def test_gmg_coarse_assembly_matches_between_eager_and_jit_on_128x128():
    """Regression: coarse SPD assembly stays finite and identical under JIT on GPU."""
    hier = StaticGMGHierarchy(128, "second-order")

    def build_coarse_linv(lam_log):
        d = jnp.zeros((128, 128), dtype=jnp.float32)
        lam = jnp.exp(lam_log)
        span = jnp.asarray(1.5, dtype=jnp.float32)
        scale = jnp.full((128, 128), float(np.exp(5.5)), dtype=jnp.float32)
        return build_gmg_preconditioner(hier, d, lam, span, scale).coarse_linv

    ll = jnp.asarray(0.0, dtype=jnp.float32)
    linv_eager = build_coarse_linv(ll)
    linv_jit = jax.jit(build_coarse_linv)(ll)
    assert bool(jnp.all(jnp.isfinite(linv_eager)))
    assert bool(jnp.all(jnp.isfinite(linv_jit)))
    np.testing.assert_allclose(np.asarray(linv_jit), np.asarray(linv_eager), rtol=1e-4, atol=1e-6)
