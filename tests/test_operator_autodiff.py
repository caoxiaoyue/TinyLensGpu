"""Gradients of reconstructions and evidence on a fixed source grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, SIE, SersicEllipse, PhysicalModel
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import (
    PixelizedSourceModel,
)


def _build_model(solver, joint=False, adaptive=False, interpolation="bilinear"):
    sie = SIE(theta_E=0.12, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
    sie.theta_E.to_dynamic()
    lam = ParamU("log_lambda_reg", 3.8)
    lam.to_dynamic()
    rho = 0.0
    if adaptive:
        rho = ParamU(
            "adaptive_reg_rho", 1.0, prior_type="uniform",
            prior_settings=[0.0, 3.0], limits=[0.0, 3.0],
        )
        rho.to_dynamic()
    source = PixelizedSourceModel(
        n=5, log_lambda_reg=lam, regularization_type="first-order",
        adaptive_reg_rho=rho, interpolation=interpolation,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    lens_light = []
    if joint:
        lens = SersicEllipse(
            R_sersic=0.5, n_sersic=1.0, Ie=1.0,
            e1=0.0, e2=0.0, center_x=0.02, center_y=0.0,
        )
        lens.Ie.to_static(1.0)
        lens.center_x.to_dynamic()
        lens_light = [lens]
    phys = PhysicalModel(lens_mass=[sie], source_light=[source], lens_light=lens_light)
    psf = jnp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    config = SimulatorConfig(
        dpix=0.08, npix=10, nsub=1, psf_kernel=psf, source_bbox_padding=0.05,
    )
    simulator = PixelizedLensSimulator(phys, config)
    source_pixels = jnp.abs(jnp.linspace(-1.0, 1.0, 25))
    mock = simulator.simulate(
        source_pixels, lens_light_amplitudes=jnp.array([0.5]) if joint else None,
    )
    reference = simulator.simulate(source_pixels) if adaptive else None
    model = PixelizedImageProbModelOperator(
        mock, jnp.full_like(mock, 0.05), psf, 0.08, phys,
        solver_type=solver, fixed_source_bbox=(-0.3, 0.3, -0.3, 0.3),
        adapt_image=reference, evidence_logdet="block",
        position_likelihood=dict(
            positions=[[-0.2, 0.0], [0.2, 0.0]],
            threshold_arcsec=1.0, min_log_like=-10.0,
        ),
    )
    if solver == "pcg":
        # Float32 finite differences at 1e-3 amplify forward-solve error.
        # Tighten both the forward and implicit-adjoint solves in this
        # verification fixture, without changing model defaults or assertions.
        model.pcg_rtol = 1e-9
    # Use caskade's public vector interface, not mutation of parameters in a
    # traced Python closure. Its dynamic parameter ordering is authoritative.
    steps = [
        1e-2 if (p is lam or p is rho) else 1e-3 for p in model.get_dynamic_params()
    ]
    return model, model.get_values(), jnp.asarray(steps)


def _check_reconstruction_and_evidence_jacobian(solver, joint, adaptive, interpolation):
    model, theta, steps = _build_model(solver, joint, adaptive, interpolation)
    weights = jnp.linspace(0.5, 1.5, 25)

    def observables(result):
        values = [weights @ result.source_pixels, result.log_evidence]
        if joint:
            values.append(result.lens_amplitudes[0])
        return jnp.stack(values)

    assert model.evaluate(theta).solver_info.converged
    jacobian = jax.jacrev(lambda parameters: observables(model.evaluate(parameters)))
    actual = jax.jit(jacobian)(theta)
    columns = []
    for i, step in enumerate(steps):
        delta = jnp.zeros_like(theta).at[i].set(step)
        upper = model.evaluate(theta + delta)
        lower = model.evaluate(theta - delta)
        assert upper.solver_info.converged and lower.solver_info.converged
        columns.append((observables(upper) - observables(lower)) / (2 * step))
    expected = jnp.stack(columns, axis=1)
    assert jnp.all(jnp.isfinite(actual))
    # Both the source derivative and the likelihood derivative are checked:
    # the envelope theorem can hide a missing solution derivative in evidence.
    assert jnp.max(jnp.abs(expected[0])) > 1.0
    np.testing.assert_allclose(actual, expected, rtol=0.05, atol=0.03)


@pytest.mark.integration
@pytest.mark.parametrize(
    "solver,joint,adaptive",
    [
        pytest.param("pcg", False, False, id="pcg-source-uniform"),
        pytest.param("pcg", True, True, id="pcg-joint-adaptive"),
        pytest.param("pnpg", False, True, id="pnpg-source-adaptive"),
        pytest.param("pnpg", True, False, id="pnpg-joint-uniform"),
        pytest.param("pcg", False, True, id="pcg-source-adaptive", marks=pytest.mark.slow),
        pytest.param("pcg", True, False, id="pcg-joint-uniform", marks=pytest.mark.slow),
        pytest.param("pnpg", False, False, id="pnpg-source-uniform", marks=pytest.mark.slow),
        pytest.param("pnpg", True, True, id="pnpg-joint-adaptive", marks=pytest.mark.slow),
    ],
)
def test_operator_reconstruction_and_evidence_jacobian(solver, joint, adaptive):
    _check_reconstruction_and_evidence_jacobian(solver, joint, adaptive, "bilinear")


@pytest.mark.integration
@pytest.mark.parametrize(
    "solver",
    [
        "pcg",
        pytest.param("pnpg", marks=pytest.mark.slow),
    ],
)
def test_hermite_operator_reconstruction_and_evidence_jacobian(solver):
    with jax.experimental.enable_x64():
        _check_reconstruction_and_evidence_jacobian(solver, True, True, "cubic_hermite")


def _build_overlap_model(solver, joint):
    n, size, dpix, nsub = 5, 7, 0.125, 2
    bbox = tuple(np.float64(value) for value in (-0.375, 0.375, -0.375, 0.375))
    lens_mass = SIE(theta_E=0.12, e1=0.1, e2=0.02, center_x=0.015, center_y=-0.025)
    lens_mass.theta_E.to_dynamic()
    rho = ParamU("adaptive_reg_rho", 1.2, limits=(0., 3.))
    rho.to_dynamic()
    source = PixelizedSourceModel(
        n=n, log_lambda_reg=np.log(0.025), adaptive_reg_rho=rho,
        regularization_type="first-order", interpolation="cubic_hermite",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    source.log_lambda_reg.to_dynamic()
    lens_light = []
    if joint:
        lens = SersicEllipse(
            R_sersic=0.35, n_sersic=1.0, Ie=1.0, e1=0.05, e2=0.02, center_x=0.02, center_y=0.0,
        )
        lens.Ie.to_static(1.0)
        lens.center_x.to_dynamic()
        lens_light = [lens]
    physical = PhysicalModel(lens_mass=[lens_mass], source_light=[source], lens_light=lens_light)
    y, x = np.indices((size, size))
    mask = ((x == 0) & (y == 1)) | ((x == 3) & (y == 5))
    psf = np.array([[0., 0.04, 0.], [0.09, 0.65, 0.12], [0.06, 0.04, 0.]])
    config = SimulatorConfig(dpix=dpix, npix=size, nsub=nsub, psf_kernel=psf, mask=mask)
    simulator = PixelizedLensSimulator(physical, config)
    mock = simulator.simulate(
        jnp.linspace(-0.4, 0.8, n**2), source_bbox=bbox,
        lens_light_amplitudes=jnp.array([0.4]) if joint else None,
    )
    source_y, source_x = np.indices((n, n))
    reference = simulator.simulate(
        jnp.exp(-((source_x - 2.1)**2 + (source_y - 1.7)**2) / 2).ravel(),
        source_bbox=bbox, lens_light_amplitudes=jnp.zeros(1) if joint else None,
    )
    model = PixelizedImageProbModelOperator(
        mock, 0.05 + 0.003 * x + 0.002 * y, psf, dpix, physical, mask=mask, nsub=nsub,
        solver_type=solver, fixed_source_bbox=bbox, adapt_image=reference,
        block_size=2, evidence_logdet="overlap", evidence_block_size=2,
        lens_light_regularization=0.001, pnpg_max_iter=3000, pnpg_rtol=1e-10,
        position_likelihood=dict(
            positions=[(-0.2, 0.), (0.2, 0.)], threshold_arcsec=0.1, min_log_like=-10.,
        ),
    )
    model.pcg_rtol = 1e-12
    return model


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("solver,joint", [("pcg", False), ("pcg", True), ("pnpg", True)])
def test_hermite_overlap_derivatives_follow_mass_and_adaptive_strengths(solver, joint):
    with jax.experimental.enable_x64():
        model = _build_overlap_model(solver, joint)
        theta = jnp.asarray(model.get_values(), dtype=jnp.float64)
        source_weights = jnp.linspace(0.5, 1.5, 25)
        image_weights = jnp.linspace(0.3, 1.2, 49).reshape(7, 7)

        def observables(result):
            values = [
                result.log_evidence,
                source_weights @ result.source_pixels,
                jnp.sum(image_weights * result.model_image),
            ]
            if joint:
                values.append(result.lens_amplitudes[0])
            return jnp.stack(values)

        def evaluate_valid(parameters):
            result, diagnostics = model.evaluate_with_diagnostics(parameters)
            assert result.log_evidence.dtype == jnp.float64
            assert diagnostics.valid and diagnostics.evidence_valid
            assert diagnostics.position.max_separation > 0.11
            assert diagnostics.position.penalty < 0.0
            return result

        center = evaluate_valid(theta)
        if solver == "pnpg":
            active = center.source_pixels == 0
            assert jnp.any(active) and jnp.any(~active)
            assert center.solver_info.min_active_residual > 0.0

        step = 2e-5
        columns = []
        for offset in step * jnp.eye(theta.size):
            upper, lower = evaluate_valid(theta + offset), evaluate_valid(theta - offset)
            if solver == "pnpg":
                np.testing.assert_array_equal(upper.source_pixels == 0, active)
                np.testing.assert_array_equal(lower.source_pixels == 0, active)
            columns.append((observables(upper) - observables(lower)) / (2 * step))
        expected = jnp.stack(columns, axis=1)
        actual = jax.jit(jax.jacrev(lambda p: observables(model.evaluate(p))))(theta)
        assert jnp.all(jnp.isfinite(actual))
        assert jnp.all(jnp.abs(expected[0]) > 1e-3)
        np.testing.assert_allclose(actual, expected, rtol=4e-4, atol=3e-5)


@pytest.mark.integration
@pytest.mark.parametrize("solver", ["pcg", "pnpg"])
def test_operator_batched_value_and_grad_matches_individual_calls(solver):
    model, theta, steps = _build_model(solver, joint=True)
    points = jnp.stack([theta, theta + 0.1 * steps])
    value_and_grad = jax.jit(jax.value_and_grad(model))
    expected = [value_and_grad(point) for point in points]
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(model)))(points)
    assert jnp.all(jnp.isfinite(gradients))
    np.testing.assert_allclose(values, jnp.stack([v for v, _ in expected]), rtol=2e-5)
    np.testing.assert_allclose(
        gradients, jnp.stack([g for _, g in expected]), rtol=2e-3, atol=2e-3,
    )


@pytest.mark.integration
@pytest.mark.parametrize("solver", ["pcg", "pnpg"])
def test_operator_failed_forward_keeps_penalty_and_rejects_gradient(solver):
    model, theta, _ = _build_model(solver)
    if solver == "pcg":
        model.pcg_max_iter = 0
    else:
        setattr(model, solver + "_max_iter", 0)
        if solver == "pnpg":
            # A projected PCG warm start can already pass PNPG's forward gate.
            model.pnpg_rtol = 0.0
    result = model.evaluate(theta)
    assert not result.solver_info.converged
    assert float(result.log_evidence) == -1e10
    np.testing.assert_array_equal(result.source_pixels, 0.0)
    np.testing.assert_array_equal(result.model_image, 0.0)
    gradient = jax.jit(jax.grad(model))(theta)
    assert jnp.all(jnp.isnan(gradient))


def _build_chromatic_overlap_model(
    *,
    joint: bool = False,
    assembly: str | None = None,
    use_epl: bool = False,
    source_n: int = 24,
    tile: int = 3,
    size: int = 35,
    envelope: str = "asinh",
):
    dpix, nsub = 0.05, 1
    coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    mask = np.hypot(xx, yy) > 0.88
    ax = (np.arange(5, dtype=np.float64) - 2.0) * dpix
    px, py = np.meshgrid(ax, ax, indexing="xy")
    psf = np.exp(-0.5 * ((px - 0.2 * dpix) ** 2 + (py + 0.1 * dpix) ** 2) / 0.04**2)
    psf = (psf / psf.sum()).astype(np.float64)

    if use_epl:
        mass = EPL(
            theta_E=0.32, gamma=2.0, e1=0.08, e2=-0.03, center_x=0.01, center_y=-0.01,
        )
        mass.theta_E.to_dynamic()
        mass.gamma.to_dynamic()
    else:
        mass = SIE(
            theta_E=0.32, e1=0.08, e2=-0.03, center_x=0.01, center_y=-0.01,
        )
        mass.theta_E.to_dynamic()
        mass.e1.to_dynamic()

    rho = ParamU("adaptive_reg_rho", 0.9, limits=(0.0, 3.0))
    rho.to_dynamic()
    lam = ParamU("log_lambda_reg", 4.2)
    lam.to_dynamic()
    source = PixelizedSourceModel(
        n=source_n,
        log_lambda_reg=lam,
        adaptive_reg_rho=rho,
        regularization_type="first-order",
        interpolation="cubic_hermite",
        adaptive_reg_envelope=envelope,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    lens_light = []
    if joint:
        lens = SersicEllipse(
            R_sersic=0.35,
            n_sersic=2.0,
            Ie=1.0,
            e1=0.05,
            e2=-0.02,
            center_x=0.02,
            center_y=-0.01,
        )
        lens.Ie.to_static(1.0)
        lens.R_sersic.to_dynamic()
        lens.center_x.to_dynamic()
        lens_light = [lens]

    phys = PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=lens_light)
    bbox = (-0.55, 0.55, -0.55, 0.55)
    cfg = SimulatorConfig(dpix=dpix, npix=size, nsub=nsub, psf_kernel=psf, mask=mask)
    sim = PixelizedLensSimulator(phys, cfg)
    gy, gx = np.meshgrid(
        np.linspace(-0.55, 0.55, source_n),
        np.linspace(-0.55, 0.55, source_n),
    )
    true_src = jnp.asarray(
        np.exp(-0.5 * ((gx - 0.04) ** 2 + (gy + 0.03) ** 2) / 0.12**2).ravel(),
        dtype=jnp.float64,
    )
    mock = sim.simulate(
        true_src,
        source_bbox=bbox,
        lens_light_amplitudes=jnp.array([0.8]) if joint else None,
    )
    ref = sim.simulate(
        true_src,
        source_bbox=bbox,
        lens_light_amplitudes=jnp.zeros(1) if joint else None,
    )
    noise = (0.04 + 0.005 * np.hypot(xx, yy)).astype(np.float64)
    model = PixelizedImageProbModelOperator(
        mock,
        noise,
        psf,
        np.float64(dpix),
        phys,
        mask=mask,
        nsub=nsub,
        fixed_source_bbox=bbox,
        adapt_image=ref,
        lens_light_regularization=1e-3,
        evidence_logdet="overlap",
        evidence_block_size=tile,
    )
    model.pcg_max_iter = 2000
    model.pcg_rtol = 1e-11
    if assembly is not None:
        model._overlap_logdet._assembly = assembly
    return model


@pytest.mark.integration
@pytest.mark.parametrize(
    "joint,assembly",
    [
        pytest.param(False, "masked_gemm", id="source-only-masked_gemm"),
        pytest.param(True, "compact_gemm", id="joint-compact_gemm"),
        pytest.param(False, "compact_gemm", id="source-only-compact_gemm", marks=pytest.mark.slow),
        pytest.param(True, "masked_gemm", id="joint-masked_gemm", marks=pytest.mark.slow),
    ],
)
def test_chromatic_overlap_float64_grad_and_vmap_grad_match_finite_differences(
    joint, assembly,
):
    with jax.experimental.enable_x64():
        model = _build_chromatic_overlap_model(
            joint=joint,
            assembly=None if assembly == "compact_gemm" else assembly,
        )
        ov = model._overlap_logdet
        assert ov._unmasked is False and ov._color_stride < model.sim_obj.source_n
        assert ov._assembly == assembly

        theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float64)
        jit_vg = jax.jit(jax.value_and_grad(model))
        val, grad = jit_vg(theta)
        assert val.dtype == jnp.float64
        assert np.isfinite(val) and float(val) > -1e10
        assert np.all(np.isfinite(grad))

        eps = 1e-5
        fd = np.array([
            (float(jit_vg(theta.at[i].add(eps))[0]) - float(jit_vg(theta.at[i].add(-eps))[0]))
            / (2.0 * eps)
            for i in range(theta.size)
        ])
        assert np.all(np.abs(fd) > 1e-2)
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=5e-4, atol=1e-5)

        pts = jnp.stack([theta, theta + 0.01 * jnp.ones_like(theta)])
        vvals, vgrads = jax.jit(jax.vmap(jax.value_and_grad(model)))(pts)
        val1, grad1 = jit_vg(pts[1])
        np.testing.assert_allclose(
            np.asarray(vvals), np.array([float(val), float(val1)]), rtol=1e-10, atol=1e-10,
        )
        np.testing.assert_allclose(
            np.asarray(vgrads), np.stack([np.asarray(grad), np.asarray(grad1)]),
            rtol=1e-8, atol=1e-8,
        )


@pytest.mark.integration
@pytest.mark.slow
def test_chromatic_overlap_compact_and_masked_gemm_gradient_parity():
    with jax.experimental.enable_x64():
        m_compact = _build_chromatic_overlap_model(joint=True, assembly=None)
        assert m_compact._overlap_logdet._assembly == "compact_gemm"
        m_masked = _build_chromatic_overlap_model(joint=True, assembly="masked_gemm")

        theta = jnp.asarray(m_compact.get_values("flat"), dtype=jnp.float64)
        val_c, grad_c = jax.jit(jax.value_and_grad(m_compact))(theta)
        val_m, grad_m = jax.jit(jax.value_and_grad(m_masked))(theta)
        np.testing.assert_allclose(float(val_c), float(val_m), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(grad_c), np.asarray(grad_m), rtol=1e-9, atol=1e-9)


@pytest.mark.integration
@pytest.mark.slow
def test_chromatic_overlap_continuous_moving_mass_scan_is_c1_smooth():
    with jax.experimental.enable_x64():
        model = _build_chromatic_overlap_model(joint=True, assembly=None, use_epl=True)
        ov = model._overlap_logdet
        assert ov._unmasked is False and ov._color_stride < model.sim_obj.source_n
        assert ov._assembly == "compact_gemm"

        names = [p.name for p in model.get_dynamic_params()]
        gamma_idx = names.index("gamma")
        theta0 = jnp.asarray(model.get_values("flat"), dtype=jnp.float64)
        dg = 0.001
        gammas = jnp.linspace(1.98, 2.02, 41, dtype=jnp.float64)
        scan_thetas = jnp.broadcast_to(theta0[None, :], (gammas.size, theta0.size)).at[
            :, gamma_idx
        ].set(gammas)

        scores, grads = jax.jit(jax.vmap(jax.value_and_grad(model)))(scan_thetas)
        scores_np = np.asarray(scores, dtype=np.float64)
        grads_np = np.asarray(grads, dtype=np.float64)
        assert np.all(np.isfinite(scores_np)) and np.all(scores_np > -1e10)
        assert np.all(np.isfinite(grads_np))

        d2 = np.abs(np.diff(scores_np, 2))
        max_d2_kink = float(np.max(d2))
        median_d2 = float(np.median(d2))
        assert max_d2_kink < 0.05
        assert max_d2_kink / max(median_d2, 1e-12) < 3.0

        fd_gamma = (scores_np[2:] - scores_np[:-2]) / (2.0 * dg)
        np.testing.assert_allclose(grads_np[1:-1, gamma_idx], fd_gamma, rtol=5e-3, atol=1e-2)


@pytest.mark.integration
def test_chromatic_overlap_overflow_yields_nan_gradient_in_value_and_grad_and_vmap():
    with jax.experimental.enable_x64():
        model = _build_chromatic_overlap_model(joint=True, assembly=None)
        assert model._overlap_logdet._assembly == "compact_gemm"
        model._overlap_logdet._compact_k = 4
        theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float64)

        score, grad = jax.jit(jax.value_and_grad(model))(theta)
        assert float(score) == -1e10
        assert np.all(np.isnan(np.asarray(grad)))

        batch = jnp.stack([theta, theta + 0.01 * jnp.ones_like(theta)])
        scores, grads = jax.jit(jax.vmap(jax.value_and_grad(model)))(batch)
        assert np.all(np.asarray(scores) == -1e10)
        assert np.all(np.isnan(np.asarray(grads)))


@pytest.mark.integration
@pytest.mark.slow
def test_chromatic_overlap_pow1_float64_grad_and_vmap_match_finite_differences():
    with jax.experimental.enable_x64():
        model = _build_chromatic_overlap_model(joint=True, assembly=None, envelope="pow1")
        ov = model._overlap_logdet
        assert ov._unmasked is False and ov._color_stride < model.sim_obj.source_n
        assert ov._assembly == "compact_gemm"

        theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float64)
        jit_val = jax.jit(model)
        jit_vg = jax.jit(jax.value_and_grad(model))
        val, grad = jit_vg(theta)
        assert val.dtype == jnp.float64
        assert np.isfinite(val) and float(val) > -1e10
        assert np.all(np.isfinite(grad))

        eps = 1e-5
        fd = np.array([
            (float(jit_val(theta.at[i].add(eps))) - float(jit_val(theta.at[i].add(-eps))))
            / (2.0 * eps)
            for i in range(theta.size)
        ])
        assert np.all(np.abs(fd) > 1e-2)
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=5e-4, atol=1e-5)

        pts = jnp.stack([theta, theta + 0.01 * jnp.ones_like(theta)])
        vvals, vgrads = jax.jit(jax.vmap(jax.value_and_grad(model)))(pts)
        val1, grad1 = jit_vg(pts[1])
        np.testing.assert_allclose(
            np.asarray(vvals), np.array([float(val), float(val1)]), rtol=1e-10, atol=1e-10,
        )
        np.testing.assert_allclose(
            np.asarray(vgrads), np.stack([np.asarray(grad), np.asarray(grad1)]),
            rtol=1e-8, atol=1e-8,
        )

