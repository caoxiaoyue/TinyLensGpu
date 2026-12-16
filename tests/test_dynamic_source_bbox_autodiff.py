"""Public dynamic source-box gradients and local evidence fits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.Inference.Optimizer import LBFGSBOptimizer
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, SersicEllipse, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel


def _make_models(joint=False, operator=False):
    npix, source_n, dpix, nsub = 18, 8, 0.10, 2
    axis = (np.arange(npix) - (npix - 1) / 2) * dpix
    radius = np.hypot(axis[:, None], axis[None, :])
    mask = radius > 0.85
    arc_mask = mask | (radius < 0.23)
    psf = np.array([[0.0, 0.03, 0.0], [0.11, 0.67, 0.08], [0.0, 0.11, 0.0]])
    geometry = dict(dpix=dpix, nsub=nsub, psf_kernel=psf, mask=mask,
                    arc_mask=arc_mask)

    def physical_model(dynamic):
        theta_e, gamma, log_lambda = 0.47, 2.25, -3.2
        if dynamic:
            theta_e = ParamU("theta_E", 0.49, limits=(0.36, 0.57))
            gamma = ParamU("gamma", 2.13, limits=(1.8, 2.6))
            log_lambda = ParamU("log_lambda_reg", -3.2, limits=(-9.0, 3.0))
            for param in (theta_e, gamma, log_lambda):
                param.to_dynamic()
        mass = EPL(theta_E=theta_e, gamma=gamma, e1=0.11, e2=-0.041,
                   center_x=0.019, center_y=-0.016)
        shear = Shear(gamma1=0.041, gamma2=0.027)
        source = PixelizedSourceModel(
            n=source_n, log_lambda_reg=log_lambda, regularization_type="first-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        lens_light = []
        if joint:
            light = SersicEllipse(R_sersic=0.19, n_sersic=1.4, Ie=1.0, e1=0.08,
                                  e2=0.025, center_x=-0.012, center_y=0.016)
            light.Ie.to_static(1.0)
            lens_light.append(light)
        return PhysicalModel(lens_mass=[mass, shear], source_light=[source], lens_light=lens_light)

    simulator = PixelizedLensSimulator(
        physical_model(False), SimulatorConfig(npix=npix, **geometry),
    )
    yy, xx = np.indices((source_n, source_n))
    source_pixels = np.exp(-0.5 * (((xx - 4.0) / 0.9) ** 2 + ((yy - 3.9) / 1.15) ** 2))
    image = simulator.simulate(
        jnp.asarray(source_pixels.ravel()),
        lens_light_amplitudes=jnp.array([0.35]) if joint else None,
    )
    noise = jnp.full_like(image, 0.024)

    def observation_model(**kwargs):
        shared = dict(image_data=image, noise_map=noise, phys_model=physical_model(True),
                      **geometry, **kwargs)
        if operator:
            model = PixelizedImageProbModelOperator(
                **shared,
                solver_type="pcg",
                evidence_logdet="slq",
                slq_probing_stride=2,
                slq_lanczos_steps=4,
            )
            model.pcg_rtol = 1e-11
            return model
        return PixelizedImageProbModel(**shared, solver_type="cholesky")

    return observation_model()


@pytest.mark.integration
@pytest.mark.parametrize("operator", [False, True], ids=["cholesky", "pcg_slq"])
def test_dynamic_source_bbox_evidence_gradient_matches_finite_difference(operator):
    with jax.experimental.enable_x64():
        model = _make_models(operator=operator)
        theta = model.get_values()
        value_and_grad = jax.jit(jax.value_and_grad(model))
        value, gradient = value_and_grad(theta)
        step = 1e-6
        numeric = jnp.stack([
            (value_and_grad(theta + offset)[0] - value_and_grad(theta - offset)[0]) / (2 * step)
            for offset in step * jnp.eye(theta.size)
        ])

    # CPU float64 reference from 8c3e3a5, both legacy masks equal to arc_mask.
    # PCG uses the same fixed SLQ seed, stride and depth as the old model.
    if operator:
        expected = [130.16947150, -27568.74901273, -380.14722055, 27.74421793]
    else:
        expected = [136.35511099, -27409.33100586, -365.84976996, 27.28812408]
    np.testing.assert_allclose(np.r_[value, gradient], expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(gradient, numeric, rtol=3e-4, atol=2e-4)


@pytest.mark.unit
def test_removed_differentiate_source_bbox_and_detach_bbox_kwargs_rejected():
    model = _make_models(operator=False)
    with pytest.raises(TypeError):
        PixelizedImageProbModel(
            image_data=model.image_data,
            noise_map=model.noise_map,
            psf_kernel=model.sim_obj.sim_config.psf_kernel,
            dpix=model.sim_obj.sim_config.dpix,
            phys_model=model.phys_model,
            differentiate_source_bbox=False,
        )
    with pytest.raises(TypeError):
        PixelizedImageProbModelOperator(
            image_data=model.image_data,
            noise_map=model.noise_map,
            psf_kernel=model.sim_obj.sim_config.psf_kernel,
            dpix=model.sim_obj.sim_config.dpix,
            phys_model=model.phys_model,
            differentiate_source_bbox=False,
        )
    with pytest.raises(TypeError):
        PixelizedLensSimulator(model.phys_model, model.sim_obj.sim_config, detach_bbox=True)


@pytest.mark.integration
@pytest.mark.slow
def test_lbfgsb_improves_joint_pcg_slq_evidence_with_dynamic_source_bbox():
    with jax.experimental.enable_x64():
        model = _make_models(joint=True, operator=True)
        initial = model.get_values()
        optimizer = LBFGSBOptimizer(model)
        names = [param.name for param in model.get_dynamic_params()]
        reg_index = names.index("log_lambda_reg")
        scales = {"theta_E": 0.025, "gamma": 0.20, "log_lambda_reg": 1.0}
        fit = optimizer.run(initial, parameter_scale=[scales[name] for name in names],
                            options={"maxiter": 100, "ftol": 1e-11})
        evaluate = jax.jit(model.evaluate)
        start, result = evaluate(initial), evaluate(fit["x"])

    assert fit["success"], fit["message"]
    assert bool(result.solver_info.converged)
    assert float(result.log_evidence - start.log_evidence) > 1.0
    np.testing.assert_allclose(result.log_evidence, -fit["fun"], rtol=0.0, atol=1e-8)
    assert np.max(np.abs(np.asarray(result.source_bbox) - np.asarray(start.source_bbox))) > 1e-4
    assert abs(fit["x"][reg_index] - initial[reg_index]) > 1e-3
    assert float(result.lens_amplitudes[0]) == pytest.approx(0.35, abs=0.02)
