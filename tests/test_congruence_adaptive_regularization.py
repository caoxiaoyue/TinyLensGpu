"""Cross-backend regression tests for congruence adaptive regularization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel.LensImage import _slq_logdet as slq_logdet
from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
    adaptive_reg_scale,
)
from TinyLensGpu.ObservationModel.LensImage._slq_logdet import SecondOrderPriorState
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    PhysicalModel,
    PixelizedSourceModel,
    SIE,
    SersicEllipse,
)
from TinyLensGpu.utils.inversion.regularization import (
    ADAPTIVE_REG_ASINH_OMEGA,
    FiniteDifferenceRegularization,
)


def _build_fixture(
    *,
    n_src: int = 8,
    npix: int = 16,
    reg_type: str = "second-order",
    envelope: str = "asinh",
    rho: float = 1.5,
    dynamic_rho: bool = True,
    dynamic_mass: bool = True,
    dynamic_lambda: bool = True,
    with_lens: bool = False,
    dark_half: bool = False,
    dtype=np.float64,
):
    dpix = 0.1
    coords = (np.arange(npix, dtype=np.float64) - (npix - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    r2 = xx * xx + yy * yy
    mask = np.sqrt(r2) > (0.45 * npix * dpix)

    py, px = np.indices((5, 5), dtype=np.float64) - 2.0
    psf = np.exp(-0.5 * (px * px + py * py) / 0.9**2)
    psf /= psf.sum()

    sie = SIE(
        theta_E=ParamU("theta_E", 0.48, limits=[0.1, 1.5]) if dynamic_mass else 0.48,
        e1=0.06,
        e2=-0.03,
        center_x=0.01,
        center_y=-0.01,
    )
    if dynamic_mass:
        sie.theta_E.to_dynamic()

    default_log_lam = {"zero-order": -2.5, "first-order": 1.6, "second-order": 5.5}[reg_type]
    log_lam = (
        ParamU("log_lambda_reg", default_log_lam, limits=[-6.0, 12.0])
        if dynamic_lambda
        else default_log_lam
    )
    if dynamic_lambda:
        log_lam.to_dynamic()

    if dynamic_rho:
        rho_param = ParamU("adaptive_reg_rho", rho, limits=[0.0, 250.0])
        rho_param.to_dynamic()
    else:
        rho_param = rho

    src = PixelizedSourceModel(
        n=n_src,
        log_lambda_reg=log_lam,
        regularization_type=reg_type,
        source_grid_type="uniform",
        regularization_geometry="pixel",
        adaptive_reg_weighting_scheme="node",
        interpolation="cubic_hermite",
        adaptive_reg_rho=rho_param,
        adaptive_reg_envelope=envelope,
    )

    lens_light = []
    if with_lens:
        lens = SersicEllipse(
            R_sersic=0.35, n_sersic=2.0, e1=0.04, e2=-0.02, center_x=0.0, center_y=0.0, Ie=1.0,
        )
        lens.Ie.to_static(1.0)
        lens_light = [lens]

    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=lens_light)
    bbox = (-0.45, 0.45, -0.45, 0.45)

    sim_cfg = SimulatorConfig(dpix=dpix, npix=npix, nsub=2, psf_kernel=psf, mask=mask)
    sim = PixelizedLensSimulator(phys, sim_cfg)
    gy, gx = np.meshgrid(
        np.linspace(-0.45, 0.45, n_src),
        np.linspace(-0.45, 0.45, n_src),
    )
    true_src = 0.08 + 0.9 * np.exp(-0.5 * ((gx - 0.05) ** 2 + (gy + 0.04) ** 2) / 0.16**2)
    mock = np.asarray(
        sim.simulate(
            jnp.asarray(true_src.ravel(), dtype=dtype),
            source_bbox=bbox,
            lens_light_amplitudes=jnp.asarray([0.6], dtype=dtype) if with_lens else None,
        ),
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)
    noise = np.full((npix, npix), 0.03, dtype=np.float64)
    image = mock + 0.005 * rng.standard_normal((npix, npix))
    adapt_ref = mock.copy()
    if dark_half:
        adapt_ref[:, : int(0.75 * npix)] = 0.0

    return (
        image.astype(dtype),
        noise.astype(dtype),
        psf.astype(dtype),
        dtype(dpix),
        mask,
        phys,
        tuple(dtype(v) for v in bbox),
        adapt_ref.astype(dtype),
    )


@pytest.mark.unit
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
def test_congruence_envelope_ad_smooth_at_zero_and_positive_rho(envelope):
    """AC 2(a): smooth finite AD of asinh and pow1 at rho = 0 and rho > 0."""
    with jax.experimental.enable_x64():
        u = jnp.asarray([0.0, 0.02, 0.15, 0.6, 1.0], dtype=jnp.float64)
        weights = jnp.asarray([0.7, 1.3, 0.9, 1.1, 0.5], dtype=jnp.float64)

        def scalar_fn(rho_val):
            scale = adaptive_reg_scale(u, rho_val, envelope=envelope)
            return jnp.sum(weights * scale)

        val_and_grad = jax.jit(jax.value_and_grad(scalar_fn))
        v0, g0 = val_and_grad(jnp.asarray(0.0, dtype=jnp.float64))
        assert bool(jnp.isfinite(v0)) and bool(jnp.isfinite(g0))
        np.testing.assert_allclose(float(v0), float(jnp.sum(weights)), rtol=1e-14, atol=1e-14)

        if envelope == "asinh":
            omega = ADAPTIVE_REG_ASINH_OMEGA
            u_eff = jnp.arcsinh(u / omega) / jnp.arcsinh(1.0 / omega)
        else:
            u_eff = u
        expected_g0 = jnp.sum(weights * 0.5 * (1.0 - u_eff))
        np.testing.assert_allclose(float(g0), float(expected_g0), rtol=1e-12, atol=1e-12)

        eps_zero = 1e-6
        fd_right = (
            float(scalar_fn(jnp.asarray(eps_zero, dtype=jnp.float64))) - float(v0)
        ) / eps_zero
        np.testing.assert_allclose(float(g0), fd_right, rtol=1e-5, atol=1e-6)

        eps = 1e-6
        for rho_pt in (1.5, 6.0):
            r = jnp.asarray(rho_pt, dtype=jnp.float64)
            v, g = val_and_grad(r)
            assert bool(jnp.isfinite(v)) and bool(jnp.isfinite(g))
            fd = (float(scalar_fn(r + eps)) - float(scalar_fn(r - eps))) / (2.0 * eps)
            np.testing.assert_allclose(float(g), fd, rtol=1e-8, atol=1e-9)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
@pytest.mark.parametrize(
    "backend",
    ["dense", "op_pcg_slq", "op_pcg_overlap", "op_schur_apg_slq"],
)
def test_congruence_end_to_end_gradients_match_finite_differences(envelope, backend):
    """AC 2(b): end-to-end AD vs FD for dynamic rho, log_lambda_reg, and lens mass."""
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox, adapt_ref = _build_fixture(
            n_src=6,
            npix=14,
            reg_type="second-order",
            envelope=envelope,
            rho=1.5,
            dynamic_rho=True,
            dynamic_mass=True,
            dynamic_lambda=True,
            dtype=np.float64,
        )
        if backend == "dense":
            model = PixelizedImageProbModel(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=2, solver_type="cholesky",
                fixed_source_bbox=bbox, adapt_image=adapt_ref,
            )
        else:
            solver_type = "schur_apg" if backend == "op_schur_apg_slq" else "pcg"
            evidence_logdet = "overlap" if backend == "op_pcg_overlap" else "slq"
            model = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=2, solver_type=solver_type,
                fixed_source_bbox=bbox, adapt_image=adapt_ref,
                evidence_logdet=evidence_logdet,
                evidence_block_size=2 if evidence_logdet == "overlap" else 10,
                schur_apg_max_iter=3000,
                schur_apg_rtol=1e-10,
            )
            model.pcg_rtol = 1e-12
            model.pcg_max_iter = 1000

        theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float64)
        jit_val = jax.jit(model)
        val, grad = jax.jit(jax.value_and_grad(model))(theta)
        assert bool(jnp.isfinite(val)) and float(val) > -1e9
        assert bool(jnp.all(jnp.isfinite(grad)))

        eps = 1e-4 if backend == "op_schur_apg_slq" else 1e-5
        fd = np.array([
            (float(jit_val(theta.at[i].add(eps))) - float(jit_val(theta.at[i].add(-eps))))
            / (2.0 * eps)
            for i in range(theta.size)
        ])
        assert np.all(np.abs(fd) > 1e-3), f"Expected non-trivial FD signals, got {fd}"
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=1e-3, atol=1e-4)


@pytest.mark.integration
@pytest.mark.parametrize(
    "envelope,with_lens",
    [
        pytest.param("asinh", False, id="asinh-source-only"),
        pytest.param("pow1", True, id="pow1-joint"),
        pytest.param("asinh", True, id="asinh-joint", marks=pytest.mark.slow),
        pytest.param("pow1", False, id="pow1-source-only", marks=pytest.mark.slow),
    ],
)
def test_congruence_high_rho_float32_convergence_and_parity(envelope, with_lens):
    """AC 2(c): high-rho (rho=12) Float32 convergence and dense/operator parity."""
    with jax.experimental.enable_x64(False):
        image, noise, psf, dpix, mask, phys, bbox, adapt_ref = _build_fixture(
            n_src=8,
            npix=16,
            reg_type="second-order",
            envelope=envelope,
            rho=12.0,
            dynamic_rho=False,
            dynamic_mass=False,
            dynamic_lambda=False,
            with_lens=with_lens,
            dtype=np.float32,
        )
        dense_chol = PixelizedImageProbModel(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="cholesky",
            fixed_source_bbox=bbox, adapt_image=adapt_ref,
        )
        op_pcg = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=2, solver_type="pcg",
            fixed_source_bbox=bbox, adapt_image=adapt_ref,
            preconditioner_type="gmg", evidence_logdet="block",
        )
        op_pcg.pcg_rtol = 1e-6

        res_dc, diag_dc = dense_chol.evaluate_with_diagnostics()
        res_op, diag_op = op_pcg.evaluate_with_diagnostics()
        assert diag_dc.valid and diag_dc.evidence_valid
        assert bool(res_op.solver_info.converged) and diag_op.valid and diag_op.evidence_valid
        assert diag_op.adaptive_reg_envelope == envelope
        np.testing.assert_allclose(
            np.asarray(res_op.source_pixels),
            np.asarray(res_dc.source_pixels),
            rtol=2e-3,
            atol=5e-4,
        )
        np.testing.assert_allclose(
            np.asarray(res_op.model_image),
            np.asarray(res_dc.model_image),
            rtol=1e-3,
            atol=2e-4,
        )
        if with_lens:
            np.testing.assert_allclose(
                np.asarray(res_op.lens_amplitudes),
                np.asarray(res_dc.lens_amplitudes),
                rtol=2e-3,
                atol=5e-4,
            )

        if not with_lens:
            dense_nnls = PixelizedImageProbModel(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=2, solver_type="nnls",
                fixed_source_bbox=bbox, adapt_image=adapt_ref,
            )
            op_pnpg = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=2, solver_type="pnpg",
                fixed_source_bbox=bbox, adapt_image=adapt_ref,
                preconditioner_type="gmg", evidence_logdet="block",
                pnpg_max_iter=1500, pnpg_rtol=1e-3,
            )
            op_schur_apg = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=2, solver_type="schur_apg",
                fixed_source_bbox=bbox, adapt_image=adapt_ref,
                preconditioner_type="gmg", evidence_logdet="block",
                schur_apg_max_iter=1500, schur_apg_rtol=1e-4,
            )
            res_dn = dense_nnls.evaluate()
            res_pnpg = op_pnpg.evaluate()
            res_apg = op_schur_apg.evaluate()
            assert bool(res_pnpg.solver_info.converged)
            assert bool(res_apg.solver_info.converged)
            assert bool(jnp.all(res_pnpg.source_pixels >= 0.0))
            assert bool(jnp.all(res_apg.source_pixels >= 0.0))
            np.testing.assert_allclose(
                np.asarray(res_pnpg.source_pixels),
                np.asarray(res_dn.source_pixels),
                rtol=2e-2,
                atol=5e-3,
            )
            np.testing.assert_allclose(
                np.asarray(res_apg.source_pixels),
                np.asarray(res_dn.source_pixels),
                rtol=2e-2,
                atol=5e-3,
            )


@pytest.mark.integration
@pytest.mark.parametrize(
    "envelope",
    [
        "asinh",
        pytest.param("pow1", marks=pytest.mark.slow),
    ],
)
def test_congruence_dynamic_rho_reuses_static_slq_prior_cache(monkeypatch, request, envelope):
    """AC 2(d): changing dynamic adaptive_reg_rho reuses cached static SLQ prior with 0 BQR."""
    with jax.experimental.enable_x64(False):
        image, noise, psf, dpix, mask, phys, bbox, adapt_ref = _build_fixture(
            n_src=8,
            npix=12,
            reg_type="second-order",
            envelope=envelope,
            rho=1.0,
            dynamic_rho=True,
            dynamic_mass=True,
            dynamic_lambda=True,
            dtype=np.float32,
        )
        model = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, phys,
            mask=mask, nsub=1, fixed_source_bbox=bbox, adapt_image=adapt_ref,
            preconditioner_type="gmg", evidence_logdet="slq",
            slq_probing_stride=2, slq_lanczos_steps=4,
        )
        cached_state = model._prepared.slq_prior_diagonal
        assert isinstance(cached_state, SecondOrderPriorState)

        bqr_calls = []
        orig_bqr = slq_logdet.factor_2nd_order_bqr

        def spy_bqr(d, **kwargs):
            jax.debug.callback(lambda _: bqr_calls.append(1), jnp.max(d))
            return orig_bqr(d, **kwargs)

        def forbid_prior_bqr(*args, **kwargs):
            raise AssertionError("runtime prior BQR must not run when rho changes dynamically")

        monkeypatch.setattr(slq_logdet, "factor_2nd_order_bqr", spy_bqr)
        monkeypatch.setattr(slq_logdet, "_prior_bqr_state", forbid_prior_bqr)
        jax.clear_caches()
        request.addfinalizer(jax.clear_caches)

        names = [p.name for p in model.get_dynamic_params()]
        rho_idx = names.index("adaptive_reg_rho")
        theta0 = model.get_values("flat").astype(jnp.float32)
        vg = jax.jit(jax.value_and_grad(model))
        scores = []
        for rho_val in (0.5, 2.0, 5.0):
            val, grad = vg(theta0.at[rho_idx].set(np.float32(rho_val)))
            assert bool(jnp.isfinite(val)) and float(val) > -1e9
            assert bool(jnp.all(jnp.isfinite(grad)))
            scores.append(float(val))
        jax.effects_barrier()
        assert len(set(np.round(scores, 4))) == 3
        assert bqr_calls == []
        assert model._get_slq_prior_state() is cached_state


@pytest.mark.unit
@pytest.mark.parametrize(
    "envelope,backend",
    [
        pytest.param("asinh", "dense", id="asinh-dense"),
        pytest.param("pow1", "block", id="pow1-block"),
        pytest.param("asinh", "slq", id="asinh-slq"),
        pytest.param("pow1", "overlap", id="pow1-overlap"),
        pytest.param("asinh", "evidence_floor", id="asinh-evidence_floor"),
    ],
)
def test_congruence_overflowed_scale_rejects_across_all_backends(envelope, backend):
    """AC 2(e): overflowed scale (rho=200 on dark pixels) yields -1e10 penalty and NaN grad."""
    with jax.experimental.enable_x64(False):
        image, noise, psf, dpix, mask, phys, bbox, dark_ref = _build_fixture(
            n_src=7,
            npix=10,
            reg_type="second-order",
            envelope=envelope,
            rho=1.0,
            dynamic_rho=True,
            dynamic_mass=False,
            dynamic_lambda=True,
            dark_half=True,
            dtype=np.float32,
        )
        if backend == "dense":
            model = PixelizedImageProbModel(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=1, solver_type="cholesky",
                fixed_source_bbox=bbox, adapt_image=dark_ref,
            )
            floor_kw = {}
        else:
            mode = "slq" if backend == "evidence_floor" else backend
            extra_kw = (
                {"slq_probing_stride": 2, "slq_lanczos_steps": 4}
                if mode == "slq"
                else {}
            )
            model = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, phys,
                mask=mask, nsub=1, solver_type="pcg",
                fixed_source_bbox=bbox, adapt_image=dark_ref,
                preconditioner_type="block" if mode == "block" else "gmg",
                evidence_logdet=mode,
                evidence_block_size=3 if mode == "overlap" else 10,
                **extra_kw,
            )
            floor_kw = {"evidence_floor": -1.0e5} if backend == "evidence_floor" else {}

        names = [p.name for p in model.get_dynamic_params()]
        theta_bad = jnp.asarray(
            [200.0 if n == "adaptive_reg_rho" else -2.5 for n in names],
            dtype=jnp.float32,
        )
        if backend == "evidence_floor":
            def evidence_and_convergence(th):
                res = model.evaluate(th, **floor_kw)
                return res.log_evidence, res.solver_info.converged

            (score, converged), grad = jax.jit(
                jax.value_and_grad(evidence_and_convergence, has_aux=True)
            )(theta_bad)
            assert not bool(converged)
        else:
            res, diag = model.evaluate_with_diagnostics(theta_bad)
            assert not diag.valid and not diag.evidence_valid
            assert float(res.log_evidence) == -1.0e10
            if backend == "overlap":
                assert "overflow" not in (diag.evidence_invalid_reason or "").lower()
            score, grad = jax.jit(jax.value_and_grad(model))(theta_bad)
        assert float(score) == -1.0e10
        assert bool(jnp.all(jnp.isnan(grad)))


@pytest.mark.integration
@pytest.mark.parametrize("backend, expected_score", [
    ("cholesky", 122.3920686026687),
    ("pcg", 125.03134481546249),
])
def test_historical_pixel_prior_fit(backend, expected_score):
    """Replay 8c3e3a5 with both legacy masks set to the fit in float64. Block and exact scores have distinct baselines."""
    with jax.experimental.enable_x64():
        image, noise, psf, dpix, mask, phys, bbox, reference = _build_fixture(
            n_src=4, npix=16, reg_type="second-order", envelope="asinh", rho=1.5,
            dynamic_mass=False, dynamic_lambda=False, dynamic_rho=False,
        )
        options = dict(
            mask=mask, nsub=2, solver_type=backend,
            fixed_source_bbox=bbox, adapt_image=reference,
        )
        if backend == "pcg":
            model = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, phys, **options,
                evidence_logdet="block", block_size=4, evidence_block_size=10,
            )
            model.pcg_rtol = 1e-9
        else:
            model = PixelizedImageProbModel(image, noise, psf, dpix, phys, **options)

        result, diagnostics = model.evaluate_with_diagnostics()
        assert diagnostics.valid and diagnostics.evidence_valid
        expected_source = [
            0.101876126537, 0.107034544503, 0.085222778842, 0.052403591109,
            0.221237239255, 0.422621721074, 0.309997194638, 0.101658716680,
            0.281238113141, 0.619274450632, 0.450199316338, 0.130904790655,
            0.193306102770, 0.280677452048, 0.228050590573, 0.114294376468,
        ]
        # Allow iterative solve error and backend differences in reduction order.
        np.testing.assert_allclose(result.source_pixels, expected_source, rtol=1e-7, atol=1e-8)
        prior = FiniteDifferenceRegularization(4, "second-order", adaptive_reg_weighting_scheme="node")
        energy = diagnostics.lambda_reg * prior.quadratic_form_free(
            result.source_pixels, scale=diagnostics.regularization_scale.ravel(),
        )
        np.testing.assert_allclose(energy, 527.5033570240931, rtol=1e-7)
        np.testing.assert_allclose(result.log_evidence, expected_score, rtol=1e-7)
