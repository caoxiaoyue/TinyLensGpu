"""Physical source handoff to fixed-macro potential reconstruction."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import PotentialCorrectionRenderer, SimulatorConfig
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds, MixtureCDFConfig


@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_physical_gradient_of_linear_computational_field(interpolation):
    with jax.experimental.enable_x64():
        n = 11
        seed = jnp.array([-0.1, 0.04, 0.12])
        grid = MixtureCDFConfig(kernels_per_axis=6).grid(
            n, (-0.5, 0.5, -0.5, 0.5), seed, -seed, jnp.array([1.0, 4.0, 2.0])
        )
        renderer = PotentialCorrectionRenderer(
            PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[], lens_light=[]),
            SimulatorConfig(0.06, 3, jnp.ones((1, 1))),
            n,
            MixtureCDFBounds(grid),
            source_interpolation=interpolation,
        )
        u, v = jnp.meshgrid(jnp.linspace(0.0, 1.0, n), jnp.linspace(0.0, 1.0, n))
        source = (2 * u - 3 * v).ravel()
        rays = renderer.macro_mapping
        gradients = renderer.source_spatial_gradient(source)
        for i, (axis, slope) in enumerate(((grid.x_map, 2), (grid.y_map, -3))):
            # Density of the truncated Gaussian mixture on this unit-width box.
            z = (rays[i][:, None] + 0.5 - axis.centers) / axis.width
            density = (
                jnp.exp(-(z**2) / 2)
                @ axis.coefficients
                / (axis.width * np.sqrt(2 * np.pi))
            )
            expected = slope * (1 - axis.fraction + axis.fraction * density)
            np.testing.assert_allclose(gradients[i], expected, atol=1e-12, rtol=0)

            def shifted(h):
                xy = list(rays)
                xy[i] += h
                mapping = renderer.source_mapping(macro_mapping=xy)
                return renderer.source_forward(source, mapping)

            fd = (shifted(1e-6) - shifted(-1e-6)) / 2e-6
            np.testing.assert_allclose(gradients[i], fd, atol=2e-9, rtol=0)
            print(
                interpolation,
                i,
                "gradient max error",
                float(max(abs(fd - gradients[i]))),
            )


@pytest.mark.parametrize("fixed", [False, True])
def test_single_step_matches_physical_normal_equations(fixed):
    from TinyLensGpu.ObservationModel import (
        SingleStepPotentialCorrection,
        PotentialCorrectionStrengths,
    )
    from tests.test_potential_correction_lbfgs import _prior
    from tests.test_dense_source_evidence import DATA, MASK, NOISE, model, precision

    with jax.experimental.enable_x64():
        args = ("mixture_cdf", "metric_energy", 1, "derivative")
        # Keep central differences away from the hard bilinear support edge.
        options = {"source_bbox_padding": 0.08}
        if fixed:
            ref = model(*args, gamma=0.09).evaluate()
            options["fixed_source_grid"] = ref.source_grid
        upstream = model(
            *args,
            interpolation="cubic_hermite" if fixed else "bilinear",
            **options,
        )
        theta = jnp.array([0.13])
        result, diag = upstream.evaluate_with_diagnostics(theta)
        with ck.ActiveContext(upstream):
            upstream.fill_params(theta)
            problem = SingleStepPotentialCorrection.from_inversion(
                upstream, result, diag, lambda_amplitude=1000.0
            )
            design, _ = upstream.sim_obj.design_matrix(source_bbox=result.source_bbox)
        renderer = problem.renderer
        source = result.source_pixels
        np.testing.assert_allclose(
            renderer.source_forward(source),
            result.model_image[~MASK],
            atol=1e-12,
            rtol=0,
        )

        # Difference the full nonlinear PSF image along each potential axis.
        def predict(p):
            return renderer.source_forward(source, renderer.source_mapping(p))

        delta = 1e-7 * jnp.eye(problem.n_potential)
        response = (jax.vmap(predict)(delta) - jax.vmap(predict)(-delta)).T / 2e-7
        a = np.column_stack((design, response))
        q = _prior(
            renderer,
            np.ones(16),
            PotentialCorrectionStrengths(diag.lambda_reg, 10.0, 1000.0),
        )
        q[:16, :16] = precision(
            result.source_grid,
            np.asarray(diag.regularization_scale).ravel(),
            *args[1:],
            diag.lambda_reg,
        )
        w = a.T / NOISE[~MASK] ** 2
        expected = np.linalg.solve(w @ a + q, w @ DATA[~MASK])
        assert np.linalg.norm(expected[16:]) > 1e-5
        for backend in ("dense", "operator"):
            fit = problem.fit(diag.lambda_reg, 10.0, backend=backend, pcg_rtol=1e-11)
            assert fit.success, fit.failure_reason
            np.testing.assert_array_equal(fit.source_x_axis, result.source_grid.x_axis)
            np.testing.assert_array_equal(fit.source_y_axis, result.source_grid.y_axis)
            image = fit.linear_model_image[~MASK]
            print(
                fixed,
                backend,
                "image and perturbation max errors",
                np.max(abs(image - a @ expected)),
                np.max(abs(fit.potential_values - expected[16:])),
            )
            np.testing.assert_allclose(image, a @ expected, atol=2e-8, rtol=0)
            np.testing.assert_allclose(
                fit.potential_values, expected[16:], atol=2e-9, rtol=0
            )


def test_nonlinear_workflows_share_the_operator_inversion_and_prior():
    from TinyLensGpu.ObservationModel import (
        IterativePotentialCorrection,
        LBFGSPotentialCorrection,
        PotentialCorrectionStrengths,
    )
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )
    from tests.test_dense_source_evidence import MASK, model, precision

    with jax.experimental.enable_x64():
        args = ("mixture_cdf", "metric_energy", 2, "node")
        upstream = model(
            *args,
            gamma=0.13,
            interpolation="cubic_hermite",
            backend=PixelizedImageProbModelOperator,
            solver_type="pcg",
            source_support_mask=np.fliplr(MASK),
            evidence_logdet="block",
            block_size=2,
        )
        upstream.pcg_rtol = 1e-11
        result, diag = upstream.evaluate_with_diagnostics()

        strengths = PotentialCorrectionStrengths(diag.lambda_reg, 10.0, 1e5)
        iterative = IterativePotentialCorrection.from_inversion(
            upstream, result, diag, lambda_amplitude=strengths.lambda_amplitude
        )
        np.testing.assert_allclose(
            iterative.forward(iterative.initial_values),
            result.model_image[~MASK],
            atol=1e-11,
            rtol=0,
        )
        q = precision(
            result.source_grid,
            np.asarray(diag.regularization_scale).ravel(),
            *args[1:],
            diag.lambda_reg,
        )
        np.testing.assert_allclose(
            iterative.dense_prior(diag.lambda_reg, 10.0)[:16, :16],
            q,
            rtol=1e-12,
            atol=1e-11,
        )
        lbfgs = LBFGSPotentialCorrection.from_inversion(upstream, result, diag)
        reference = iterative.fit(diag.lambda_reg, 10.0)
        assert reference.success, reference.termination_reason
        assert np.linalg.norm(reference.potential_values) > 1e-6
        for fit in (
            iterative.fit(diag.lambda_reg, 10.0, backend="operator", block_size=8),
            lbfgs.fit(strengths),
            lbfgs.fit(strengths, backend="operator", block_size=8),
        ):
            assert fit.success, fit.failure_reason
            for field, tol in (
                ("potential_values", 1e-9),
                ("nonlinear_image_active", 2e-7),
            ):
                error = np.max(abs(getattr(fit, field) - getattr(reference, field)))
                print(fit.algorithm, fit.backend, field, error)
                assert error < tol


def test_sampled_uniform_joint_handoff_preserves_historical_prior_and_foreground():
    from TinyLensGpu.ObservationModel import IterativePotentialCorrection
    from tests.test_dense_source_evidence import DATA, MASK, model, precision
    from tests.test_operator_joint_positive import foreground

    with jax.experimental.enable_x64():
        args = ("uniform", "pixel", 2, "node")
        upstream = model(*args, lens_light=foreground(), lens_light_regularization=4.0)
        for gamma in (0.08, 0.15):
            result, diag = upstream.evaluate_with_diagnostics(
                jnp.array([gamma]), include_components=True
            )
            macro = PhysicalModel(
                lens_mass=[Shear(gamma, 0.03)], source_light=[], lens_light=[]
            )
            correction = IterativePotentialCorrection.from_inversion(
                upstream, result, diag, macro_model=macro, lambda_amplitude=100.0
            )
            np.testing.assert_allclose(
                correction.forward(correction.initial_values),
                diag.source_image[~MASK],
                atol=1e-11,
                rtol=0,
            )
            np.testing.assert_allclose(
                correction.data_active, (DATA - diag.lens_light_image)[~MASK]
            )
            q = precision(
                result.source_grid,
                np.asarray(diag.regularization_scale).ravel(),
                *args[1:],
                diag.lambda_reg,
            )
            np.testing.assert_allclose(
                correction.dense_prior(diag.lambda_reg, 10.0)[:16, :16], q, atol=1e-11
            )
            assert (
                correction.initialization_provenance["source_initialization"]
                == "inversion_source_pixels"
            )


def test_explicit_fixed_grid_is_preserved_with_plain_renderer_bounds():
    with jax.experimental.enable_x64():
        bounds = (-0.4, 0.4, -0.4, 0.4)
        seed = jnp.array([0.1])
        grid = MixtureCDFConfig().grid(5, bounds, seed, -seed, jnp.ones(1))
        config = SimulatorConfig(0.1, 3, jnp.ones((1, 1)), fixed_source_grid=grid)
        macro = PhysicalModel(
            lens_mass=[Shear(0.0, 0.0)], source_light=[], lens_light=[]
        )
        renderer = PotentialCorrectionRenderer(macro, config, 5, bounds)
        np.testing.assert_array_equal(renderer.source_x_axis, grid.x_axis)
        with pytest.raises(ValueError, match="fixed_source_grid"):
            PotentialCorrectionRenderer(macro, config, 5, (-1.0, 1.0, -1.0, 1.0))
