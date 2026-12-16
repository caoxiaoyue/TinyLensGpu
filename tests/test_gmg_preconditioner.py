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
from TinyLensGpu.ForwardSimulation.LensImage import pixelized_operator as pix_op_mod
from TinyLensGpu.ForwardSimulation.LensImage.pixelized_operator import (
    PixelizedLensOperator,
    _weighted_first_order_matvec_jit,
    _weighted_second_order_matvec_jit,
)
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
    Shear,
)
from TinyLensGpu.utils import generate_radial_basis_knots
from TinyLensGpu.utils.cg_solver import (
    BlockSchurPreconditioner,
    FastBlockDiagPreconditioner,
    apply_preconditioner,
    preconditioner_diagonal,
)
from TinyLensGpu.utils.gmg_preconditioner import (
    GMGPreconditioner,
    StaticGMGHierarchy,
    apply_gmg,
    build_gmg_preconditioner,
)
from TinyLensGpu.utils.inversion._reg_stencils import (
    build_dense_reg_2d,
    make_1d_reg_factor_f64,
    reg_diag_2d,
    reg_matvec_2d,
)
from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
    adaptive_reg_scale,
)
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
    RegData,
)
from TinyLensGpu.utils.lensing import mapping
from TinyLensGpu.utils.lensing.mapping import lens_mapping_operator_from


def _make_lens_scene(
    *,
    n_src=16,
    reg_type="first-order",
    adaptive_rho=0.0,
    lens_mode="none",
    interpolation="cubic_hermite",
):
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
        log_lambda_reg=ParamU("log_lambda_reg", 1.5),
        regularization_type=reg_type,
        interpolation=interpolation,
        adaptive_reg_rho=adaptive_rho,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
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
        hier, d_2d, jnp.asarray(1e-2, dtype=jnp.float32),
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
    ("sersic", False, True),
    ("mge", False, False),
    pytest.param("mge", True, True, marks=pytest.mark.slow),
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
            evidence_logdet="block",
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
@pytest.mark.parametrize(
    "solver_type,lens_mode,evidence_logdet",
    [
        pytest.param("pcg", "none", "block", id="pcg-none"),
        pytest.param("pcg", "sersic", "slq", id="pcg-sersic-slq"),
        pytest.param("pnpg", "sersic", "block", id="pnpg-sersic"),
        pytest.param("pnpg", "mge", "block", id="pnpg-mge"),
        pytest.param("schur_apg", "mge", "block", id="schur_apg-mge"),
        pytest.param("pcg", "mge", "slq", id="pcg-mge", marks=pytest.mark.slow),
        pytest.param("pnpg", "none", "slq", id="pnpg-none", marks=pytest.mark.slow),
        pytest.param("schur_apg", "none", "slq", id="schur_apg-none", marks=pytest.mark.slow),
        pytest.param("schur_apg", "sersic", "slq", id="schur_apg-sersic", marks=pytest.mark.slow),
    ],
)
def test_gmg_matches_block_preconditioner_across_solvers(
    solver_type, lens_mode, evidence_logdet,
):
    image, noise, psf, dpix, mask, phys, bbox = _make_lens_scene(
        n_src=10, reg_type="first-order", lens_mode=lens_mode,
    )
    slq_kw = (
        {"slq_probing_stride": 2, "slq_lanczos_steps": 4}
        if evidence_logdet == "slq"
        else {}
    )
    common = dict(
        mask=mask,
        nsub=2,
        block_size=5,
        solver_type=solver_type,
        fixed_source_bbox=bbox,
        evidence_logdet=evidence_logdet,
        pnpg_rtol=5e-3,
        schur_apg_rtol=5e-3,
        **slq_kw,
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
@pytest.mark.slow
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
        scale = jnp.full((128, 128), float(np.exp(5.5)), dtype=jnp.float32)
        return build_gmg_preconditioner(hier, d, lam, scale).coarse_linv

    ll = jnp.asarray(0.0, dtype=jnp.float32)
    linv_eager = build_coarse_linv(ll)
    linv_jit = jax.jit(build_coarse_linv)(ll)
    assert bool(jnp.all(jnp.isfinite(linv_eager)))
    assert bool(jnp.all(jnp.isfinite(linv_jit)))
    np.testing.assert_allclose(np.asarray(linv_jit), np.asarray(linv_eager), rtol=1e-4, atol=1e-6)


@pytest.mark.unit
def test_static_gmg_hierarchy_equality_hashing_and_jit_cache_reuse():
    """Value-based equality/hashing prevents redundant JIT recompilations."""
    h1 = StaticGMGHierarchy(32, "first-order")
    h2 = StaticGMGHierarchy(32, "first-order")
    h3 = StaticGMGHierarchy(32, "first-order", sizes=(32, 16, 8))
    h_diff_n = StaticGMGHierarchy(24, "first-order")
    h_diff_reg = StaticGMGHierarchy(32, "second-order")
    h_diff_sizes = StaticGMGHierarchy(32, "first-order", sizes=(32, 16))

    assert h1 is not h2
    assert h1 == h2 == h3
    assert hash(h1) == hash(h2) == hash(h3)
    assert len({h1, h2, h3}) == 1
    assert h1 != h_diff_n
    assert h1 != h_diff_reg
    assert h1 != h_diff_sizes
    assert h1 != ("not", "a", "hierarchy")

    rng = np.random.default_rng(101)
    d_2d = jnp.asarray(rng.uniform(0.5, 10.0, size=(32, 32)), dtype=jnp.float32)
    lam = jnp.asarray(1e-2, dtype=jnp.float32)
    r = jnp.asarray(rng.standard_normal(32 * 32), dtype=jnp.float32)

    build_traces = 0

    def _build(hier, d, strength):
        nonlocal build_traces
        build_traces += 1
        return build_gmg_preconditioner(hier, d, strength)

    build_jit = jax.jit(_build, static_argnums=(0,))
    gmg1 = build_jit(h1, d_2d, lam)
    gmg2 = build_jit(h2, d_2d, lam)
    assert build_traces == 1
    gmg_diff = build_jit(h_diff_sizes, d_2d, lam)
    assert build_traces == 2

    apply_traces = 0

    @jax.jit
    def _apply(gmg, vec):
        nonlocal apply_traces
        apply_traces += 1
        return apply_gmg(gmg, vec)

    out1 = _apply(gmg1, r)
    out2 = _apply(gmg2, r)
    assert apply_traces == 1
    np.testing.assert_allclose(np.asarray(out1), np.asarray(out2), rtol=1e-6, atol=1e-6)

    out_diff = _apply(gmg_diff, r)
    assert apply_traces == 2
    assert bool(jnp.all(jnp.isfinite(out_diff)))


@pytest.mark.unit
def test_static_gmg_hierarchy_arrays_for_dtype_caching_and_tracer_safety():
    """arrays_for_dtype caches concrete arrays per dtype across jit/vmap/x64."""
    hier = StaticGMGHierarchy(16, "second-order")
    assert hier._dtype_cache == {}

    rng = np.random.default_rng(202)
    d_batch_f32 = jnp.asarray(rng.uniform(0.5, 10.0, size=(3, 16, 16)), dtype=jnp.float32)
    r_batch_f32 = jnp.asarray(rng.standard_normal((3, 16 * 16)), dtype=jnp.float32)
    lam_f32 = jnp.asarray(1e-2, dtype=jnp.float32)

    def _build_and_apply(d_2d, r_vec):
        gmg = build_gmg_preconditioner(hier, d_2d, lam_f32)
        return apply_gmg(gmg, r_vec)

    # First materialization occurs inside jit(vmap) on a cold cache.
    out_f32 = jax.jit(jax.vmap(_build_and_apply))(d_batch_f32, r_batch_f32)
    assert out_f32.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out_f32)))
    assert bool(jnp.all(jnp.sum(r_batch_f32 * out_f32, axis=1) > 0.0))

    # Cached leaves must be concrete arrays (never leaked tracers).
    assert len(hier._dtype_cache) == 1
    for entry in hier._dtype_cache.values():
        for leaf in jax.tree_util.tree_leaves(entry):
            assert not isinstance(leaf, jax.core.Tracer)
            assert isinstance(leaf, jax.Array)

    m1 = hier.arrays_for_dtype(jnp.float32)
    m2 = hier.arrays_for_dtype(np.float32)
    assert m1["P1ds"][0] is m2["P1ds"][0]
    assert m1["Rc_unit"] is m2["Rc_unit"]
    assert m1["Rc_unit"].dtype == jnp.float32

    # Mutating the returned shallow dict must not corrupt the cache.
    m1["Rc_unit"] = None
    assert hier.arrays_for_dtype(jnp.float32)["Rc_unit"] is m2["Rc_unit"]

    with jax.experimental.enable_x64():
        d_batch_f64 = d_batch_f32.astype(jnp.float64)
        r_batch_f64 = r_batch_f32.astype(jnp.float64)
        lam_f64 = jnp.asarray(1e-2, dtype=jnp.float64)

        def _build_and_apply_f64(d_2d, r_vec):
            gmg = build_gmg_preconditioner(hier, d_2d, lam_f64)
            return apply_gmg(gmg, r_vec)

        out_f64 = jax.jit(jax.vmap(_build_and_apply_f64))(d_batch_f64, r_batch_f64)
        assert out_f64.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(out_f64)))
        eager_0 = _build_and_apply_f64(d_batch_f64[0], r_batch_f64[0])
        np.testing.assert_allclose(np.asarray(out_f64[0]), np.asarray(eager_0), rtol=1e-12, atol=1e-12)

        m64 = hier.arrays_for_dtype(jnp.float64)
        m64_repeat = hier.arrays_for_dtype(np.float64)
        assert m64["Rc_unit"] is m64_repeat["Rc_unit"]
        assert m64["Rc_unit"].dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(m64["Rc_unit"]), hier._Rc_f64)
        assert hier.arrays_for_dtype(jnp.float32)["Rc_unit"].dtype == jnp.float32
        for entry in hier._dtype_cache.values():
            for leaf in jax.tree_util.tree_leaves(entry):
                assert not isinstance(leaf, jax.core.Tracer)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["first-order", "second-order"])
@pytest.mark.parametrize("n", [2, 7])
@pytest.mark.parametrize("adaptive", [False, True])
def test_unified_stencils_and_precomputed_reg_data_match_direct_and_autodiff(
    reg_type, n, adaptive,
):
    """Symmetric congruence stencils & RegData inv_scale match dense paths and AD."""
    with jax.experimental.enable_x64():
        builder = FiniteDifferenceRegularization(n, reg_type, adaptive_reg_weighting_scheme="node")
        scale = (
            jnp.exp(jnp.linspace(-0.8, 2.4, n * n, dtype=jnp.float64))
            if adaptive
            else None
        )
        s = jnp.sin(jnp.arange(n * n, dtype=jnp.float64) * 1.1 + 0.3)

        reg_data = builder.make_reg_data(scale=scale)
        reg_legacy = RegData(scale=scale)
        assert reg_legacy.inv_scale is None
        if adaptive:
            assert reg_data.inv_scale is not None
            np.testing.assert_allclose(
                np.asarray(reg_data.inv_scale), np.asarray(1.0 / scale), rtol=1e-13,
            )
        else:
            assert reg_data.inv_scale is None

        matvec_jit = (
            _weighted_first_order_matvec_jit
            if reg_type == "first-order"
            else _weighted_second_order_matvec_jit
        )

        dense_mat = builder.matrix(scale=scale, dtype=jnp.float64)
        dense_res = dense_mat @ s
        free_res = builder.matvec_free(s, scale=scale)
        jit_res = matvec_jit(s, reg_data.scale, n)

        res_atol = 1e-11 * max(1.0, float(jnp.max(jnp.abs(dense_res))))
        np.testing.assert_allclose(np.asarray(free_res), np.asarray(dense_res), rtol=1e-12, atol=res_atol)
        np.testing.assert_allclose(np.asarray(jit_res), np.asarray(dense_res), rtol=1e-12, atol=res_atol)

        # Exact diagonal parity between shared helper, diag_R, and dense diagonal.
        scale_2d = None if scale is None else scale.reshape(n, n)
        diag_shared = reg_diag_2d(n, reg_type, scale_2d, dtype=jnp.float64).ravel()
        diag_builder = builder.diag_R(scale=scale, dtype=jnp.float64)
        dense_diag = jnp.diag(dense_mat)
        diag_atol = 1e-11 * max(1.0, float(jnp.max(jnp.abs(dense_diag))))
        np.testing.assert_allclose(np.asarray(diag_shared), np.asarray(dense_diag), rtol=1e-12, atol=diag_atol)
        np.testing.assert_allclose(np.asarray(diag_builder), np.asarray(dense_diag), rtol=1e-12, atol=diag_atol)

        # Congruence energy equivalence: s^T (D Q0 D) s == z^T Q0 z with z = d * s.
        if adaptive:
            z = scale * s
            e_phys = jnp.dot(s, free_res)
            e_z = jnp.dot(z, matvec_jit(z, None, n))
            np.testing.assert_allclose(float(e_phys), float(e_z), rtol=1e-12)

            def _energy_free(sc):
                return jnp.dot(s, builder.matvec_free(s, scale=sc))

            def _energy_jit(sc):
                return jnp.dot(s, matvec_jit(s, sc, n))

            g_free = jax.grad(_energy_free)(scale)
            g_jit = jax.grad(_energy_jit)(scale)
            grad_atol = 1e-11 * max(1.0, float(jnp.max(jnp.abs(g_free))))
            np.testing.assert_allclose(np.asarray(g_jit), np.asarray(g_free), rtol=1e-11, atol=grad_atol)


@pytest.mark.unit
@pytest.mark.parametrize(
    "reg_type,envelope",
    [
        pytest.param("first-order", "asinh", id="first-asinh"),
        pytest.param("second-order", "pow1", id="second-pow1"),
    ],
)
def test_extreme_rho_float32_stencils_and_grad_do_not_overflow(reg_type, envelope):
    """High-rho Float32 z-space curvature and GMG V-cycles never overflow and match Float64 AD."""
    n = 6
    bbox_f32 = (-2.5, 2.5, -2.5, 2.5)
    u_np = np.linspace(0.0, 1.0, n * n, dtype=np.float64)
    y_np = np.sin(np.arange(n * n, dtype=np.float64) * 1.3 + 0.4)
    rho_val = 12.0

    with jax.experimental.enable_x64(False):
        u_f32 = jnp.asarray(u_np, dtype=jnp.float32)
        y_f32 = jnp.asarray(y_np, dtype=jnp.float32)
        hier = StaticGMGHierarchy(n, reg_type)

        def _z_objective_f32(rho):
            sc = adaptive_reg_scale(u_f32, rho, envelope=envelope)
            w_2d = (1.0 / sc).reshape(n, n)
            d_lfull = jnp.linspace(0.5, 4.0, n * n, dtype=jnp.float32).reshape(n, n)
            gmg = build_gmg_preconditioner(
                hier,
                d_lfull * (w_2d * w_2d),
                jnp.asarray(1e-2, dtype=jnp.float32),
            )
            z = apply_gmg(gmg, w_2d.ravel() * y_f32)
            return jnp.dot(y_f32, w_2d.ravel() * z) + jnp.sum(
                reg_matvec_2d(z.reshape(n, n), reg_type, None) ** 2
            )

        v32, g32 = jax.value_and_grad(_z_objective_f32)(jnp.asarray(rho_val, dtype=jnp.float32))
        assert bool(jnp.isfinite(v32)) and bool(jnp.isfinite(g32))

        # Even at rho = 50 (where d^2 would overflow Float32), z-space W = 1/d stays in (0, 1].
        sc50 = adaptive_reg_scale(u_f32, jnp.asarray(50.0, dtype=jnp.float32), envelope=envelope)
        w50 = (1.0 / sc50).reshape(n, n)
        gmg50 = build_gmg_preconditioner(
            hier,
            jnp.ones((n, n), dtype=jnp.float32) * (w50 * w50),
            jnp.asarray(1e-2, dtype=jnp.float32),
        )
        z50 = apply_gmg(gmg50, w50.ravel() * y_f32)
        assert bool(jnp.all(jnp.isfinite(z50)))

    with jax.experimental.enable_x64(True):
        u_f64 = jnp.asarray(u_np, dtype=jnp.float64)
        y_f64 = jnp.asarray(y_np, dtype=jnp.float64)
        hier64 = StaticGMGHierarchy(n, reg_type)

        def _z_objective_f64(rho):
            sc = adaptive_reg_scale(u_f64, rho, envelope=envelope)
            w_2d = (1.0 / sc).reshape(n, n)
            d_lfull = jnp.linspace(0.5, 4.0, n * n, dtype=jnp.float64).reshape(n, n)
            gmg = build_gmg_preconditioner(
                hier64,
                d_lfull * (w_2d * w_2d),
                jnp.asarray(1e-2, dtype=jnp.float64),
            )
            z = apply_gmg(gmg, w_2d.ravel() * y_f64)
            return jnp.dot(y_f64, w_2d.ravel() * z) + jnp.sum(
                reg_matvec_2d(z.reshape(n, n), reg_type, None) ** 2
            )

        v64, g64 = jax.value_and_grad(_z_objective_f64)(jnp.asarray(rho_val, dtype=jnp.float64))

    np.testing.assert_allclose(float(v32), float(v64), rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(float(g32), float(g64), rtol=5e-4, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["first-order", "second-order"])
def test_gmg_uses_unit_spacing_and_wraps_standalone_physical_scale(reg_type):
    """build_gmg_preconditioner uses unit pixel spacing and wraps standalone scale_2d symmetrically."""
    with jax.experimental.enable_x64(True):
        n = 8
        hier = StaticGMGHierarchy(n, reg_type)
        d_lfull = jnp.linspace(1.0, 5.0, n * n, dtype=jnp.float64).reshape(n, n)
        d_diag = jnp.linspace(0.8, 4.0, n * n, dtype=jnp.float64).reshape(n, n)
        lam = jnp.asarray(0.15, dtype=jnp.float64)
        scale_2d = jnp.exp(jnp.linspace(-0.5, 1.5, n * n, dtype=jnp.float64)).reshape(n, n)

        gmg = build_gmg_preconditioner(
            hier,
            d_lfull,
            lam,
            scale_2d,
            diag_data_2d=d_diag,
        )
        assert gmg.inv_node_scale is not None
        np.testing.assert_allclose(
            np.asarray(gmg.inv_node_scale), np.asarray(1.0 / scale_2d.ravel()), rtol=1e-13,
        )
        expected_r_diag = reg_diag_2d(
            n, reg_type, scale_2d, dtype=jnp.float64,
        )
        expected_diag = (d_diag + lam * expected_r_diag).ravel()
        np.testing.assert_allclose(np.asarray(gmg.diag_flat), np.asarray(expected_diag), rtol=1e-12)

        M_inv = jax.vmap(lambda e: apply_gmg(gmg, e))(jnp.eye(n * n, dtype=jnp.float64))
        np.testing.assert_allclose(M_inv, M_inv.T, rtol=1e-12, atol=1e-12)
        assert float(jnp.min(jnp.linalg.eigvalsh(0.5 * (M_inv + M_inv.T)))) > 0.0


@pytest.mark.unit
def test_high_rho_float32_gmg_pcg_converges_and_matches_block():
    """High-rho (rho=12) Float32 GMG-PCG converges on adapted n=16 grid and matches Block evidence."""
    envelope = "asinh"
    n = 16
    image, noise, psf, dpix, mask, phys_base, bbox = _make_lens_scene(
        n_src=n, reg_type="second-order", adaptive_rho=12.0,
    )
    src = PixelizedSourceModel(
        n=n,
        log_lambda_reg=ParamU("log_lambda_reg", -3.0),
        regularization_type="second-order",
        interpolation="cubic_hermite",
        adaptive_reg_rho=12.0,
        adaptive_reg_envelope=envelope,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    src.log_lambda_reg.to_dynamic()
    phys = PhysicalModel(lens_mass=phys_base.lens_mass, source_light=[src], lens_light=[])
    adapt_img = np.maximum(image, 0.0)
    model_gmg = PixelizedImageProbModelOperator(
        image, noise, psf, dpix, phys,
        mask=mask,
        fixed_source_bbox=bbox,
        adapt_image=adapt_img,
        preconditioner_type="gmg",
        evidence_logdet="block",
        solver_type="pcg",
    )
    model_blk = PixelizedImageProbModelOperator(
        image, noise, psf, dpix, phys,
        mask=mask,
        fixed_source_bbox=bbox,
        adapt_image=adapt_img,
        preconditioner_type="block",
        evidence_logdet="block",
        solver_type="pcg",
    )
    theta = jnp.asarray(model_gmg.get_values(), dtype=jnp.float32)
    res_gmg, diag_gmg = model_gmg.evaluate_with_diagnostics(theta)
    res_blk, _ = model_blk.evaluate_with_diagnostics(theta)
    assert bool(res_gmg.solver_info.converged) and diag_gmg.valid and diag_gmg.evidence_valid
    assert diag_gmg.adaptive_reg_envelope == envelope
    np.testing.assert_allclose(
        np.asarray(res_gmg.source_pixels), np.asarray(res_blk.source_pixels), rtol=2e-3, atol=2e-4,
    )
    np.testing.assert_allclose(float(res_gmg.log_evidence), float(res_blk.log_evidence), rtol=1e-3, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize("nsub", [1, pytest.param(2, marks=pytest.mark.slow)])
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_compute_data_diagonal_consistent_across_nsub_and_stencil_paths(nsub, interpolation):
    """compute_data_diagonal matches exact diag(S^T diag(w) S) across all stencil paths."""
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox = _make_lens_scene(
            n_src=8, interpolation=interpolation,
        )
        cfg = SimulatorConfig(
            dpix=dpix,
            npix=image.shape[0],
            psf_kernel=psf.astype(np.float64),
            nsub=nsub,
            mask=mask,
        )
        sim = PixelizedLensOperator(phys, cfg)
        bbox64 = tuple(jnp.asarray(v, dtype=jnp.float64) for v in bbox)
        op_data = sim.precompute_operator_data(*bbox64)
        noise_1d = jnp.asarray(noise[~mask], dtype=jnp.float64)
        noise_weights = sim._effective_noise_weights(noise_1d)

        # Build the exact native render matrix S (n_render x n_source).
        eye = jnp.eye(sim.n_source_pixels, dtype=jnp.float64)
        S = jax.vmap(
            lambda col: render_source_permuted(col, op_data.w_perm, op_data.i_perm),
            in_axes=1,
            out_axes=1,
        )(eye)
        expected = jnp.sum((S ** 2) * noise_weights[:, None], axis=0)

        d_perm = sim.compute_data_diagonal(op_data, noise_weights)
        d_groups = sim.compute_data_diagonal(
            op_data._replace(w_perm=None, i_perm=None), noise_weights,
        )
        d_parents = sim.compute_data_diagonal(
            op_data._replace(w_perm=None, i_perm=None, render_subpixel_groups=None),
            noise_weights,
        )

        np.testing.assert_allclose(np.asarray(d_perm), np.asarray(expected), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_groups), np.asarray(expected), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_parents), np.asarray(expected), rtol=1e-12, atol=1e-12)

        # Verify jit and vmap compatibility on both permuted and fallback paths.
        op_parents_only = op_data._replace(
            w_perm=None, i_perm=None, render_subpixel_groups=None,
        )
        d_perm_jit = jax.jit(sim.compute_data_diagonal)(op_data, noise_weights)
        d_parents_jit = jax.jit(sim.compute_data_diagonal)(op_parents_only, noise_weights)
        np.testing.assert_allclose(np.asarray(d_perm_jit), np.asarray(expected), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_parents_jit), np.asarray(expected), rtol=1e-12, atol=1e-12)
        nw_batch = jnp.stack([noise_weights, 2.0 * noise_weights])
        d_batch = jax.jit(jax.vmap(lambda nw: sim.compute_data_diagonal(op_data, nw)))(nw_batch)
        d_batch_fb = jax.jit(
            jax.vmap(lambda nw: sim.compute_data_diagonal(op_parents_only, nw))
        )(nw_batch)
        np.testing.assert_allclose(np.asarray(d_batch[0]), np.asarray(expected), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_batch[1]), np.asarray(2.0 * expected), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_batch_fb[0]), np.asarray(expected), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_batch_fb[1]), np.asarray(2.0 * expected), rtol=1e-12, atol=1e-12)

        if nsub > 1:
            # Confirm the scene genuinely has duplicate in-bounds source indices per render pixel.
            i_np = np.asarray(op_data.i_perm)
            w_np = np.asarray(op_data.w_perm)
            has_duplicate = any(
                len(row_idx) > len(set(row_idx.tolist()))
                for row_idx in (
                    row[(row < sim.n_source_pixels) & (w_row != 0.0)]
                    for row, w_row in zip(i_np, w_np)
                )
            )
            assert has_duplicate


@pytest.mark.unit
@pytest.mark.parametrize("n_src,block_size", [(8, 4), (7, 4)])
def test_build_data_blocks_uniform_and_ragged_respect_support_mask(monkeypatch, n_src, block_size):
    """Both uniform and ragged build_data_blocks exclude rays with support=False."""
    image, noise, psf, dpix, mask, phys, _ = _make_lens_scene(
        n_src=n_src, interpolation="cubic_hermite",
    )
    cfg = SimulatorConfig(dpix=dpix, npix=image.shape[0], psf_kernel=psf, nsub=1, mask=mask)
    sim = PixelizedLensOperator(phys, cfg)
    noise_1d = jnp.asarray(noise[~mask], dtype=jnp.float32)
    # Small bbox ensures many rays fall outside cubic_hermite support while interior rays remain inside.
    small_bbox = (-0.25, 0.25, -0.25, 0.25)

    ref_blocks, ref_pixels = sim.build_data_blocks(noise_1d, *small_bbox, block_size=block_size)

    orig_mapping = lens_mapping_operator_from
    saw_unsupported = False

    def _perturbed_mapping(*args, **kwargs):
        nonlocal saw_unsupported
        weights, indices, support = orig_mapping(*args, **kwargs)
        saw_unsupported = bool(jnp.any(~support)) and bool(jnp.any(support))
        # Inject large weights onto unsupported rays; the support mask must drop them completely.
        bad_weights = jnp.where(support[:, None], weights, jnp.asarray(10.0, dtype=weights.dtype))
        return bad_weights, indices, support

    monkeypatch.setattr(mapping, "lens_mapping_operator_from", _perturbed_mapping)
    masked_blocks, masked_pixels = sim.build_data_blocks(noise_1d, *small_bbox, block_size=block_size)
    assert saw_unsupported

    if n_src % block_size == 0:
        np.testing.assert_array_equal(np.asarray(masked_pixels), np.asarray(ref_pixels))
        np.testing.assert_allclose(np.asarray(masked_blocks), np.asarray(ref_blocks), rtol=1e-5, atol=1e-5)
    else:
        assert isinstance(masked_blocks, list) and isinstance(ref_blocks, list)
        assert len(masked_blocks) == len(ref_blocks)
        for b_got, b_ref, p_got, p_ref in zip(masked_blocks, ref_blocks, masked_pixels, ref_pixels):
            np.testing.assert_array_equal(np.asarray(p_got), np.asarray(p_ref))
            np.testing.assert_allclose(np.asarray(b_got), np.asarray(b_ref), rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_build_data_blocks_ragged_hermite_zero_weight_knot_matches_dense_reference():
    """Ragged build_data_blocks matches exact principal blocks with Hermite zero-weight knots."""
    with jax.experimental.enable_x64():
        n_src = 7
        block_size = 4
        npix = 13
        dpix = 0.1
        psf = np.zeros((3, 3), dtype=np.float64)
        psf[1, 1] = 1.0
        mask = np.zeros((npix, npix), dtype=bool)
        noise = np.full((npix, npix), 0.05, dtype=np.float64)

        src = PixelizedSourceModel(
            n=n_src,
            log_lambda_reg=ParamU("log_lambda_reg", -2.0),
            regularization_type="first-order",
            interpolation="cubic_hermite",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        # Zero deflection aligns native pixel centers (multiples of 0.1) directly with
        # source-grid knots on [-0.3, 0.3] (spacing 0.1), producing exact zero-weight
        # Catmull-Rom knots (support=True, w==0) alongside out-of-support rays.
        phys = PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[src], lens_light=[])
        cfg = SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf, nsub=1, mask=mask)
        sim = PixelizedLensOperator(phys, cfg)
        bbox = tuple(jnp.asarray(v, dtype=jnp.float64) for v in (-0.3, 0.3, -0.3, 0.3))
        noise_1d = jnp.asarray(noise[~mask], dtype=jnp.float64)
        noise_weights = sim._effective_noise_weights(noise_1d)

        x, y = sim._render_native_coords
        bx, by = sim.phys_model.deflection(x=x, y=y)
        w, idx, sup = lens_mapping_operator_from(
            jnp.stack([bx.ravel(), by.ravel()], axis=1),
            *bbox,
            n_src,
            interpolation="cubic_hermite",
        )
        # Confirm scene has supported rays with exact zero-weight knots AND unsupported rays.
        assert bool(jnp.any(~sup))
        assert bool(jnp.any(sup[:, None] & (w == 0.0)))

        # Build exact full Gram G_ref = sum_{p: sup[p]} nw[p] * (w_p outer w_p).
        n_pix = n_src * n_src
        S_native = jnp.zeros((w.shape[0], n_pix), dtype=jnp.float64)
        rows_ar = jnp.repeat(jnp.arange(w.shape[0], dtype=jnp.int32), w.shape[1])
        S_native = S_native.at[rows_ar, idx.ravel()].add(
            jnp.where(sup[:, None], w, 0.0).ravel()
        )
        G_ref = S_native.T @ (S_native * noise_weights[:, None])

        blocks, pixels = sim.build_data_blocks(
            noise_1d, *bbox, block_size=block_size, noise_weights=noise_weights,
        )
        assert isinstance(blocks, list) and isinstance(pixels, list)
        for blk, pix in zip(blocks, pixels):
            expected_blk = G_ref[jnp.ix_(pix, pix)]
            np.testing.assert_allclose(np.asarray(blk), np.asarray(expected_blk), rtol=1e-12, atol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    "nsub,interpolation",
    [
        pytest.param(1, "bilinear", id="nsub1-bilinear"),
        pytest.param(2, "cubic_hermite", id="nsub2-hermite"),
        pytest.param(3, "bilinear", id="nsub3-bilinear"),
        pytest.param(1, "cubic_hermite", id="nsub1-hermite", marks=pytest.mark.slow),
        pytest.param(2, "bilinear", id="nsub2-bilinear", marks=pytest.mark.slow),
        pytest.param(3, "cubic_hermite", id="nsub3-hermite", marks=pytest.mark.slow),
    ],
)
def test_compute_lumped_data_diagonal_consistent_across_paths_and_loewner_bound(
    nsub, interpolation,
):
    """compute_lumped_data_diagonal matches across all stencil paths and bounds M^T C_n^{-1} M."""
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, _ = _make_lens_scene(
            n_src=8, interpolation=interpolation,
        )
        cfg = SimulatorConfig(
            dpix=dpix,
            npix=image.shape[0],
            psf_kernel=psf.astype(np.float64),
            nsub=nsub,
            mask=mask,
        )
        sim = PixelizedLensOperator(phys, cfg)
        # Tight bbox ensures partially-supported native pixels alongside interior pixels.
        bbox64 = tuple(jnp.asarray(v, dtype=jnp.float64) for v in (-0.25, 0.25, -0.25, 0.25))
        op_data = sim.precompute_operator_data(*bbox64)
        noise_1d = jnp.asarray(noise[~mask], dtype=jnp.float64)
        lumped_noise_weights = sim.prepare_lumped_weights(noise_1d)

        if nsub > 1:
            sub_nonzero = np.any(np.asarray(op_data.weights) != 0.0, axis=1)
            grouped_nonzero = sub_nonzero[np.asarray(op_data.render_subpixel_groups)]
            partially_supported = np.any(grouped_nonzero, axis=1) & ~np.all(
                grouped_nonzero, axis=1
            )
            assert bool(np.any(partially_supported))

        op_groups_only = op_data._replace(w_perm=None, i_perm=None)
        op_parents_only = op_data._replace(
            w_perm=None, i_perm=None, render_subpixel_groups=None,
        )

        d_perm = sim.compute_lumped_data_diagonal(op_data, lumped_noise_weights)
        d_groups = sim.compute_lumped_data_diagonal(op_groups_only, lumped_noise_weights)
        d_parents = sim.compute_lumped_data_diagonal(op_parents_only, lumped_noise_weights)

        np.testing.assert_allclose(np.asarray(d_groups), np.asarray(d_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_parents), np.asarray(d_perm), rtol=1e-12, atol=1e-12)

        # Verify jit and vmap compatibility across permuted and fallback paths.
        d_perm_jit = jax.jit(sim.compute_lumped_data_diagonal)(op_data, lumped_noise_weights)
        d_groups_jit = jax.jit(sim.compute_lumped_data_diagonal)(
            op_groups_only, lumped_noise_weights,
        )
        d_parents_jit = jax.jit(sim.compute_lumped_data_diagonal)(
            op_parents_only, lumped_noise_weights,
        )
        np.testing.assert_allclose(np.asarray(d_perm_jit), np.asarray(d_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_groups_jit), np.asarray(d_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_parents_jit), np.asarray(d_perm), rtol=1e-12, atol=1e-12)

        lw_batch = jnp.stack([lumped_noise_weights, 2.5 * lumped_noise_weights])
        d_batch_perm = jax.jit(
            jax.vmap(lambda lw: sim.compute_lumped_data_diagonal(op_data, lw))
        )(lw_batch)
        d_batch_parents = jax.jit(
            jax.vmap(lambda lw: sim.compute_lumped_data_diagonal(op_parents_only, lw))
        )(lw_batch)
        np.testing.assert_allclose(np.asarray(d_batch_perm[0]), np.asarray(d_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_batch_perm[1]), np.asarray(2.5 * d_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_batch_parents[0]), np.asarray(d_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(d_batch_parents[1]), np.asarray(2.5 * d_perm), rtol=1e-12, atol=1e-12)

        # Verify reverse-mode gradients w.r.t. ray positions match across all paths.
        probe = jnp.linspace(0.5, 1.5, sim.n_source_pixels, dtype=jnp.float64)
        rx, ry = sim._render_coords
        bx0, by0 = sim.phys_model.deflection(x=rx, y=ry)

        def _lumped_from_shift(shift, mode):
            od = sim.precompute_operator_data(
                *bbox64, _betas_sub=(bx0 + shift, by0 - 0.5 * shift),
            )
            if mode == "groups":
                od = od._replace(w_perm=None, i_perm=None)
            elif mode == "parents":
                od = od._replace(w_perm=None, i_perm=None, render_subpixel_groups=None)
            return jnp.dot(probe, sim.compute_lumped_data_diagonal(od, lumped_noise_weights))

        s0 = jnp.asarray(0.0, dtype=jnp.float64)
        g_perm = jax.grad(lambda s: _lumped_from_shift(s, "perm"))(s0)
        g_groups = jax.grad(lambda s: _lumped_from_shift(s, "groups"))(s0)
        g_parents = jax.grad(lambda s: _lumped_from_shift(s, "parents"))(s0)
        assert bool(jnp.isfinite(g_perm))
        np.testing.assert_allclose(np.asarray(g_groups), np.asarray(g_perm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(g_parents), np.asarray(g_perm), rtol=1e-12, atol=1e-12)

        # Loewner dominance: diag(D_lfull) >= S^T diag(lumped_noise_weights) S >= M^T C_n^{-1} M.
        eye = jnp.eye(sim.n_source_pixels, dtype=jnp.float64)
        S = jax.vmap(
            lambda col: render_source_permuted(col, op_data.w_perm, op_data.i_perm),
            in_axes=1,
            out_axes=1,
        )(eye)
        G_render = S.T @ (S * lumped_noise_weights[:, None])
        diff_render = jnp.diag(d_perm) - G_render
        diff_render = 0.5 * (diff_render + diff_render.T)
        scale = max(1.0, float(jnp.max(jnp.abs(d_perm))))
        assert float(jnp.min(jnp.linalg.eigvalsh(diff_render))) >= -1e-11 * scale

        M = jax.vmap(
            lambda col: sim.forward_model(col, *bbox64, op_data=op_data),
            in_axes=1,
            out_axes=1,
        )(eye)
        G_full = M.T @ (M / (noise_1d[:, None] ** 2))
        diff_full = jnp.diag(d_perm) - G_full
        diff_full = 0.5 * (diff_full + diff_full.T)
        assert float(jnp.min(jnp.linalg.eigvalsh(diff_full))) >= -1e-11 * scale


@pytest.mark.unit
def test_compute_lumped_data_diagonal_drops_oob_indices_and_handles_empty():
    """Out-of-bounds indices (-1, n_source) do not pollute row_sum or wrap around."""
    with jax.experimental.enable_x64():
        image, _, psf, dpix, mask, phys, _ = _make_lens_scene(n_src=4)
        cfg = SimulatorConfig(
            dpix=dpix, npix=image.shape[0], psf_kernel=psf.astype(np.float64),
            nsub=2, mask=mask,
        )
        sim = PixelizedLensOperator(phys, cfg)
        n_src = sim.n_source_pixels
        # 1 native pixel with 4 subpixels; subpixels 1..3 have OOB indices with large weights.
        weights = jnp.asarray(
            [
                [0.4, -0.6],
                [5.0, 5.0],
                [7.0, 0.0],
                [0.0, 9.0],
            ],
            dtype=jnp.float64,
        )
        indices = jnp.asarray(
            [
                [1, 3],
                [-1, n_src],
                [n_src + 2, 0],
                [0, -3],
            ],
            dtype=jnp.int32,
        )
        groups = jnp.asarray([[0, 1, 2, 3]], dtype=jnp.int32)
        parents = jnp.asarray([0, 0, 0, 0], dtype=jnp.int32)
        w_perm = (weights[groups] / 4.0).reshape(1, -1)
        i_perm = indices[groups].reshape(1, -1)
        lw = jnp.asarray([2.0], dtype=jnp.float64)

        op_perm = pix_op_mod.LensOperatorData(
            weights=weights, indices=indices, n_source=n_src, nsub=2,
            render_parents=parents, n_render=1, render_subpixel_groups=groups,
            w_perm=w_perm, i_perm=i_perm,
        )
        op_groups = op_perm._replace(w_perm=None, i_perm=None)
        op_parents = op_perm._replace(w_perm=None, i_perm=None, render_subpixel_groups=None)

        # Valid entries in native pixel 0: (idx=1, w=0.1), (idx=3, w=-0.15) -> row_sum = 0.25.
        expected = np.zeros(n_src, dtype=np.float64)
        expected[1] = 0.1 * 0.25 * 2.0
        expected[3] = 0.15 * 0.25 * 2.0
        for od in (op_perm, op_groups, op_parents):
            got = sim.compute_lumped_data_diagonal(od, lw)
            np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-13, atol=1e-13)

        # Empty stencil returns zeros with promoted dtype across all paths.
        empty_w = jnp.zeros((0, 4), dtype=jnp.float32)
        empty_i = jnp.zeros((0, 4), dtype=jnp.int32)
        empty_p = jnp.zeros((0,), dtype=jnp.int32)
        empty_g = jnp.zeros((0, 4), dtype=jnp.int32)
        empty_lw = jnp.zeros((0,), dtype=jnp.float64)
        op_empty_perm = pix_op_mod.LensOperatorData(
            weights=empty_w, indices=empty_i, n_source=n_src, nsub=2,
            render_parents=empty_p, n_render=0, render_subpixel_groups=empty_g,
            w_perm=empty_w, i_perm=empty_i,
        )
        op_empty_groups = op_empty_perm._replace(w_perm=None, i_perm=None)
        op_empty_parents = op_empty_perm._replace(
            w_perm=None, i_perm=None, render_subpixel_groups=None,
        )
        for od in (op_empty_perm, op_empty_groups, op_empty_parents):
            got_empty = sim.compute_lumped_data_diagonal(od, empty_lw)
            assert got_empty.dtype == jnp.float64
            assert got_empty.shape == (n_src,)
            np.testing.assert_array_equal(np.asarray(got_empty), np.zeros(n_src, dtype=np.float64))


@pytest.mark.unit
@pytest.mark.parametrize("n_src,block_size", [(8, 4), (7, 4)])
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_build_data_blocks_mixed_dtype_promotion(
    monkeypatch, n_src, block_size, interpolation,
):
    """build_data_blocks promotes float32 weights + float64 noise_weights to float64."""
    with jax.experimental.enable_x64(False):
        image, noise, psf, dpix, mask, phys, _ = _make_lens_scene(
            n_src=n_src, interpolation=interpolation,
        )
        cfg = SimulatorConfig(
            dpix=dpix, npix=image.shape[0], psf_kernel=psf, nsub=1, mask=mask,
        )
        sim = PixelizedLensOperator(phys, cfg)
        bbox_f32 = tuple(jnp.asarray(v, dtype=jnp.float32) for v in (-0.3, 0.3, -0.3, 0.3))
        noise_1d_f32 = jnp.asarray(noise[~mask], dtype=jnp.float32)

    with jax.experimental.enable_x64(True):
        orig_mapping = lens_mapping_operator_from
        captured = {}

        def _f32_weights_mapping(*args, **kwargs):
            w_raw, idx_raw, sup_raw = orig_mapping(*args, **kwargs)
            w_f32 = w_raw.astype(jnp.float32)
            captured["stencil"] = (w_f32, idx_raw, sup_raw)
            return w_f32, idx_raw, sup_raw

        monkeypatch.setattr(mapping, "lens_mapping_operator_from", _f32_weights_mapping)

        n_render = sim.psf_response.n_render
        noise_weights_f64 = jnp.asarray(
            1.0 + 1.23456789e-9 * np.arange(n_render, dtype=np.float64),
            dtype=jnp.float64,
        )

        blocks, pixels = sim.build_data_blocks(
            noise_1d_f32, *bbox_f32, block_size=block_size, noise_weights=noise_weights_f64,
        )
        w, idx, sup = captured["stencil"]
        sup = sup & ~cfg.arc_mask.ravel()[sim.psf_response.render_indices]
        assert w.dtype == jnp.float32

        n_pix = n_src * n_src
        w64 = jnp.where(sup[:, None], w.astype(jnp.float64), jnp.asarray(0.0, dtype=jnp.float64))
        rows_ar = jnp.repeat(jnp.arange(n_render, dtype=jnp.int32), w.shape[1])
        S_native = jnp.zeros((n_render, n_pix), dtype=jnp.float64).at[
            rows_ar, idx.ravel()
        ].add(w64.ravel())
        G_ref = S_native.T @ (S_native * noise_weights_f64[:, None])

        if n_src % block_size == 0:
            assert blocks.dtype == jnp.float64
            for blk, pix in zip(blocks, pixels):
                np.testing.assert_allclose(
                    np.asarray(blk), np.asarray(G_ref[jnp.ix_(pix, pix)]),
                    rtol=1e-12, atol=1e-12,
                )
        else:
            assert isinstance(blocks, list) and isinstance(pixels, list)
            assert all(blk.dtype == jnp.float64 for blk in blocks)
            for blk, pix in zip(blocks, pixels):
                np.testing.assert_allclose(
                    np.asarray(blk), np.asarray(G_ref[jnp.ix_(pix, pix)]),
                    rtol=1e-12, atol=1e-12,
                )

        # Weights exceeding float32 max (3.4e38) must remain finite and exact in float64.
        huge_scale = jnp.asarray(2.0 ** 133, dtype=jnp.float64)
        huge_blocks, huge_pixels = sim.build_data_blocks(
            noise_1d_f32, *bbox_f32, block_size=block_size,
            noise_weights=huge_scale * noise_weights_f64,
        )
        iter_blocks = huge_blocks if isinstance(huge_blocks, list) else list(huge_blocks)
        for blk, pix in zip(iter_blocks, huge_pixels):
            assert blk.dtype == jnp.float64
            assert bool(jnp.all(jnp.isfinite(blk)))
            expected_huge = np.asarray(huge_scale * G_ref[jnp.ix_(pix, pix)])
            huge_atol = 1e-12 * max(1.0, float(np.max(np.abs(expected_huge))))
            np.testing.assert_allclose(
                np.asarray(blk), expected_huge, rtol=1e-12, atol=huge_atol,
            )

        # Implicit noise_weights from float64 noise_1d also promotes to float64.
        noise_1d_f64 = jnp.asarray(noise[~mask], dtype=jnp.float64)
        nw_implicit = sim._effective_noise_weights(noise_1d_f64)
        assert nw_implicit.dtype == jnp.float64
        G_ref_implicit = S_native.T @ (S_native * nw_implicit[:, None])
        imp_blocks, imp_pixels = sim.build_data_blocks(
            noise_1d_f64, *bbox_f32, block_size=block_size,
        )
        if n_src % block_size == 0:
            assert imp_blocks.dtype == jnp.float64
        else:
            assert all(blk.dtype == jnp.float64 for blk in imp_blocks)
        for blk, pix in zip(imp_blocks, imp_pixels):
            np.testing.assert_allclose(
                np.asarray(blk), np.asarray(G_ref_implicit[jnp.ix_(pix, pix)]),
                rtol=1e-12, atol=1e-12,
            )


@pytest.mark.unit
@pytest.mark.parametrize("n", [16, 25, 32])
def test_gmg_keys_cubic_cauchy_schwarz_loewner_bound_1d_and_2d(n):
    """Cauchy-Schwarz restriction Q satisfies P^T diag(d) P <= diag(Q^T d) in 1D & 2D."""
    rng = np.random.default_rng(2026 + n)
    hier = StaticGMGHierarchy(n, "second-order")
    assert hier.prolong_order == 3
    assert len(hier._P1ds_f64) == len(hier._Q1ds_f64) >= 1

    for lvl, (P, Q) in enumerate(zip(hier._P1ds_f64, hier._Q1ds_f64)):
        expected_Q = np.abs(P) * np.sum(np.abs(P), axis=1, keepdims=True)
        np.testing.assert_allclose(Q, expected_Q, rtol=0.0, atol=1e-15)

        nf, nc = P.shape
        d1_cases = [
            ("ones", np.ones(nf, dtype=np.float64), True),
            ("uniform", rng.uniform(0.1, 50.0, size=nf), True),
            ("high_contrast", np.exp(rng.uniform(-5.0, 5.0, size=nf)), True),
            (
                "sparse_nonneg",
                np.where(rng.random(nf) < 0.35, rng.uniform(1.0, 20.0, size=nf), 0.0),
                False,
            ),
        ]
        for label, d1, strictly_pos in d1_cases:
            q_diag = Q.T @ d1
            G1 = P.T @ (d1[:, None] * P)
            diff1 = np.diag(q_diag) - G1
            diff1 = 0.5 * (diff1 + diff1.T)
            scale1 = max(1.0, float(np.max(np.abs(q_diag))))
            min_eig1 = float(np.min(np.linalg.eigvalsh(diff1)))
            assert min_eig1 >= -1e-12 * scale1, f"1D Loewner fail lvl={lvl} {label}: {min_eig1}"
            if strictly_pos:
                inv_s = 1.0 / np.sqrt(q_diag)
                M1 = (inv_s[:, None] * G1) * inv_s[None, :]
                max_eig1 = float(np.max(np.linalg.eigvalsh(0.5 * (M1 + M1.T))))
                assert max_eig1 <= 1.0 + 1e-12, f"1D generalized eig fail lvl={lvl} {label}: {max_eig1}"

        # 2D check: P_2d = kron(P, P), D_c = Q^T D_f Q.
        P2 = np.kron(P, P)
        yy, xx = np.indices((nf, nf))
        rr = np.hypot(xx - 0.5 * (nf - 1), yy - 0.5 * (nf - 1))
        ring_d = np.where(np.abs(rr - 0.28 * nf) < 0.12 * nf, 15.0, 0.0).astype(np.float64)
        d2_cases = [
            ("ones", np.ones((nf, nf), dtype=np.float64), True),
            ("uniform", rng.uniform(0.1, 50.0, size=(nf, nf)), True),
            ("high_contrast", np.exp(rng.uniform(-4.0, 4.0, size=(nf, nf))), True),
            ("sparse_ring", ring_d, False),
        ]
        for label, D_f, strictly_pos in d2_cases:
            D_c = Q.T @ D_f @ Q
            dc_flat = D_c.ravel()
            G2 = P2.T @ (D_f.ravel()[:, None] * P2)
            diff2 = np.diag(dc_flat) - G2
            diff2 = 0.5 * (diff2 + diff2.T)
            scale2 = max(1.0, float(np.max(np.abs(dc_flat))))
            min_eig2 = float(np.min(np.linalg.eigvalsh(diff2)))
            assert min_eig2 >= -1e-12 * scale2, f"2D Loewner fail lvl={lvl} {label}: {min_eig2}"
            if strictly_pos:
                inv_s2 = 1.0 / np.sqrt(dc_flat)
                M2 = (inv_s2[:, None] * G2) * inv_s2[None, :]
                max_eig2 = float(np.max(np.linalg.eigvalsh(0.5 * (M2 + M2.T))))
                assert max_eig2 <= 1.0 + 1e-12, f"2D generalized eig fail lvl={lvl} {label}: {max_eig2}"

        # Confirm the old P**2 formula genuinely violated Loewner order on Keys cubic.
        if lvl == 0:
            Q_old = P ** 2
            D_old = (Q_old.T @ np.ones((nf, nf), dtype=np.float64) @ Q_old).ravel()
            G_ones = P2.T @ P2
            inv_s_old = 1.0 / np.sqrt(D_old)
            M_old = (inv_s_old[:, None] * G_ones) * inv_s_old[None, :]
            assert float(np.max(np.linalg.eigvalsh(0.5 * (M_old + M_old.T)))) > 1.4

    # Linear prolongation (1st-order) also satisfies the Loewner bound with Q == P.
    hier_lin = StaticGMGHierarchy(n, "first-order")
    for P, Q in zip(hier_lin._P1ds_f64, hier_lin._Q1ds_f64):
        np.testing.assert_array_equal(Q, P)
        d1 = rng.uniform(0.1, 20.0, size=P.shape[0])
        diff = np.diag(Q.T @ d1) - P.T @ (d1[:, None] * P)
        assert float(np.min(np.linalg.eigvalsh(0.5 * (diff + diff.T)))) >= -1e-12 * float(np.max(Q.T @ d1))


@pytest.mark.integration
@pytest.mark.slow
def test_gmg_mge20_second_order_cross_scale_healthy_and_fast_pcg(monkeypatch):
    """Regression: MGE-20 + 2nd-order GMG keeps cross_scale=1.0 and converges cleanly."""
    npix = 48
    dpix = 0.06
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r = np.hypot(cx, cy)

    py, px = np.indices((7, 7)) - 3.0
    psf = np.exp(-0.5 * (px**2 + py**2) / 1.0**2)
    psf = (psf / psf.sum()).astype(np.float32)

    ring = 2.0 * np.exp(-0.5 * ((r - 0.72) / 0.12) ** 2)
    lens_gal = 8.0 * np.exp(-(r / 0.35) ** 0.5)
    clean = ring + lens_gal
    rng = np.random.default_rng(77)
    noise = np.sqrt(np.maximum(clean, 0.0) / 100.0 + 0.04**2).astype(np.float32)
    image = (clean + noise * rng.standard_normal((npix, npix))).astype(np.float32)
    mask = r > 1.25

    def _build_mge20_model():
        sie = SIE(
            theta_E=ParamU("theta_E", 0.72),
            e1=0.07,
            e2=-0.03,
            center_x=0.0,
            center_y=0.0,
        )
        sie.theta_E.to_dynamic()

        sigmas = generate_radial_basis_knots(
            dpix=dpix, n_sigmas=20, log_rmin=np.log10(0.05), log_rmax=np.log10(2.0), mode="mge",
        )
        lens_light = []
        for i, sig in enumerate(sigmas):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_mge_{i}", float(sig)),
                center_x=0.0,
                center_y=0.0,
                e1=0.02,
                e2=-0.01,
                flux=ParamU(f"flux_mge_{i}", 1.0),
            )
            g.sigma.to_static(float(sig))
            g.flux.to_static(1.0)
            lens_light.append(g)

        src = PixelizedSourceModel(
            n=24,
            log_lambda_reg=ParamU("log_lambda_reg", 8.0),
            regularization_type="second-order",
            interpolation="cubic_hermite",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        src.log_lambda_reg.to_dynamic()

        phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=lens_light)
        bbox = (-0.45, 0.45, -0.45, 0.45)
        return PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            solver_type="pcg",
            preconditioner_type="gmg",
            evidence_logdet="block",
            block_size=6,
        )

    def _run_with_scale(model_obj, theta):
        orig_build = model_obj._build_block_schur_preconditioner
        scales: list[float] = []

        def _capture(*args, **kwargs):
            precond, raw_cross = orig_build(*args, **kwargs)
            if args and isinstance(args[0], GMGPreconditioner):
                scales.append(float(jnp.linalg.norm(precond.cross) / jnp.linalg.norm(raw_cross)))
            return precond, raw_cross

        with monkeypatch.context() as mp:
            mp.setattr(model_obj, "_build_block_schur_preconditioner", _capture)
            res = model_obj.evaluate(theta)
        assert len(scales) == 1
        return res, scales[0]

    model = _build_mge20_model()
    theta0 = model.get_values("flat")
    param_names = [p.name for p in model.get_dynamic_params()]
    lam_idx = param_names.index("log_lambda_reg")

    qcs_iters_at_mid = None
    for log_lam in (5.0, 8.0, 11.0):
        res, c_scale = _run_with_scale(model, theta0.at[lam_idx].set(log_lam))
        assert bool(res.solver_info.converged), f"PCG failed at log_lam={log_lam}: {res.solver_info}"
        assert not bool(res.solver_info.failed)
        assert bool(jnp.isfinite(res.log_evidence))
        assert c_scale >= 0.999, (
            f"Expected healthy cross_scale ~= 1.0 at log_lam={log_lam}, got {c_scale}"
        )
        assert int(res.solver_info.n_iter) < 220, (
            f"Too many PCG iterations ({int(res.solver_info.n_iter)}) at log_lam={log_lam}"
        )
        if log_lam == 8.0:
            qcs_iters_at_mid = int(res.solver_info.n_iter)

    # Non-vacuous contrast: naive P**2 coarsening degrades cross_scale and slows PCG.
    model_old = _build_mge20_model()
    model_old._gmg_hierarchy._Q1ds_f64 = tuple(P ** 2 for P in model_old._gmg_hierarchy._P1ds_f64)
    model_old._gmg_hierarchy._dtype_cache.clear()
    res_old, c_scale_old = _run_with_scale(model_old, theta0.at[lam_idx].set(8.0))
    assert c_scale_old < 0.98, f"Expected P**2 cross_scale degradation, got {c_scale_old}"
    assert qcs_iters_at_mid < int(res_old.solver_info.n_iter)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_reg_stencils_1d_factor_and_dense_2d_consistency_including_n1(reg_type):
    """make_1d_reg_factor_f64, build_dense_reg_2d, matvec, and diag agree for all n >= 1."""
    # Explicit n=1 edge consistency: first-order and second-order vanish, zero-order is sqrt(0.5).
    L1 = make_1d_reg_factor_f64(1, reg_type)
    assert L1.shape == (1, 1) and L1.dtype == np.float64
    if reg_type == "zero-order":
        np.testing.assert_allclose(L1, [[np.sqrt(0.5)]], rtol=0.0, atol=1e-15)
    else:
        np.testing.assert_array_equal(L1, np.zeros((1, 1), dtype=np.float64))

    L0 = make_1d_reg_factor_f64(0, reg_type)
    assert L0.shape == (0, 0) and L0.dtype == np.float64

    with jax.experimental.enable_x64():
        for n in (1, 2, 3, 6):
            L = make_1d_reg_factor_f64(n, reg_type)
            T = L.T @ L
            eye_n = np.eye(n, dtype=np.float64)
            R_kron = np.kron(eye_n, T) + np.kron(T, eye_n)

            R_dense = np.asarray(build_dense_reg_2d(n, reg_type, None, dtype=jnp.float64))
            eye_2d = jnp.eye(n * n, dtype=jnp.float64).reshape(n * n, n, n)
            R_mv = np.asarray(
                jax.vmap(lambda e: reg_matvec_2d(e, reg_type, None).ravel())(eye_2d)
            ).T
            diag_ref = np.asarray(reg_diag_2d(n, reg_type, None, dtype=jnp.float64)).ravel()

            atol = 1e-12 * max(1.0, float(np.max(np.abs(R_kron))))
            np.testing.assert_allclose(R_dense, R_kron, rtol=1e-13, atol=atol)
            np.testing.assert_allclose(R_mv, R_kron, rtol=1e-13, atol=atol)
            np.testing.assert_allclose(diag_ref, np.diag(R_kron), rtol=1e-13, atol=atol)

        # Adaptive build_dense_reg_2d matches FiniteDifferenceRegularization.matrix for n >= 2.
        for n in (2, 5):
            builder = FiniteDifferenceRegularization(n, reg_type, adaptive_reg_weighting_scheme="node")
            scale = jnp.exp(jnp.linspace(-0.7, 1.8, n * n, dtype=jnp.float64))
            R_built = np.asarray(
                build_dense_reg_2d(
                    n, reg_type, scale.reshape(n, n), dtype=jnp.float64,
                )
            )
            R_ref = np.asarray(builder.matrix(scale=scale, dtype=jnp.float64))
            atol = 1e-12 * max(1.0, float(np.max(np.abs(R_ref))))
            np.testing.assert_allclose(R_built, R_ref, rtol=1e-12, atol=atol)

            L_sym = make_1d_reg_factor_f64(n, reg_type)
            if reg_type == "first-order":
                assert L_sym.shape == (n + 1, n)
            elif reg_type == "second-order":
                assert L_sym.shape == (n + 2, n)
            else:
                assert L_sym.shape == (n, n)

    with pytest.raises(ValueError):
        make_1d_reg_factor_f64(-1, reg_type)
    with pytest.raises(ValueError):
        make_1d_reg_factor_f64(1, "invalid-order")
    with pytest.raises(ValueError):
        build_dense_reg_2d(1, "invalid-order", None)
