"""Joint scattered PCG against masked Cholesky and physical Schur references."""

import jax
import numpy as np
import pytest

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.PhysicalModel import GaussianEllipse
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from .test_unstructured_joint import (
    ANCHORS,
    DATA,
    MASK,
    NOISE,
    PRECISION,
    PROFILES,
    fit,
)
from .test_unstructured_slq import fit as shear_fit


@pytest.mark.parametrize("method", ["jacobi", "block"])
def test_joint_reconstruction(method):
    with jax.experimental.enable_x64():
        model = fit(
            backend=PixelizedImageProbModelOperator,
            preconditioner_type=method,
            block_size=3,
        )
        actual = model.reconstruct()
        ref = fit().evaluate()
        assert actual.solver_info.converged
        for name in ("source_pixels", "lens_amplitudes"):
            np.testing.assert_allclose(
                getattr(actual, name), getattr(ref, name), rtol=1e-6
            )

        def residual(result):
            return ((DATA - result.model_image) / NOISE)[~MASK]

        np.testing.assert_allclose(residual(actual), residual(ref), atol=1e-7)


def test_schur_correction_uses_physical_cross_even_when_jacobi_needs_damping():
    with jax.experimental.enable_x64():
        dense = fit(evidence_mode="joint")
        reference = dense.evaluate()
        design, _ = dense.sim_obj.design_matrix()
        f = np.asarray(design) / NOISE[~MASK, None]
        n = len(ANCHORS)
        areas = np.asarray(reference.source_grid.areas)
        prior = np.r_[2.5 * areas / areas.sum(), PRECISION, PRECISION]
        curvature = f.T @ f + np.diag(prior)
        a, b, d = curvature[:n, :n], curvature[:n, n:], curvature[n:, n:]
        approximate = d - b.T @ (b / np.diag(a)[:, None])
        assert np.linalg.eigvalsh(approximate).min() < 0
        correction = np.linalg.slogdet(d - b.T @ np.linalg.solve(a, b))[1]

        def objective(result):
            x = np.r_[result.source_pixels, result.lens_amplitudes]
            return np.sum((f @ x - DATA[~MASK] / NOISE[~MASK]) ** 2) + prior @ (x**2)

        print(
            "minimum approximate eigenvalue",
            np.linalg.eigvalsh(approximate).min(),
            "physical correction",
            correction,
            "objective",
            objective(reference),
        )
        for method in ("jacobi", "block"):
            model = fit(
                backend=PixelizedImageProbModelOperator,
                preconditioner_type=method,
                evidence_mode="joint",
                block_size=n,
            )
            result, diag = model.evaluate_with_diagnostics(include_components=True)
            assert diag.valid and diag.evidence_valid
            np.testing.assert_allclose(
                objective(result), objective(reference), rtol=1e-10
            )
            np.testing.assert_allclose(
                result.log_evidence, reference.log_evidence, atol=1e-8
            )
            np.testing.assert_allclose(diag.scaled_prior_logdet, np.log(prior).sum())
            np.testing.assert_allclose(
                diag.scaled_curvature_logdet - np.linalg.slogdet(a)[1],
                correction,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                diag.source_image + diag.lens_light_image,
                reference.model_image,
                atol=1e-7,
            )


def joint_shear_fit(prior, **options):
    return shear_fit(
        prior,
        lens_light=[
            GaussianEllipse(1.0, sigma, 0.0, 0.0, x, 0.0) for sigma, x in PROFILES
        ],
        lens_light_regularization=PRECISION,
        **options
    )


@pytest.mark.parametrize("prior", ["graph", "mls"])
def test_joint_likelihood_differences_and_gradients(prior):
    def measurements(**options):
        model = joint_shear_fit(prior, **options)
        theta = model.get_values()
        compiled = jax.jit(jax.value_and_grad(make_likelihood(model)))
        score, gradient = compiled(theta)
        delta = compiled(theta + np.array([0.015, -0.12]))[0] - score
        return np.array([score, delta, *gradient])

    with jax.experimental.enable_x64():
        expected = measurements(dense=True)
        actual = measurements(
            preconditioner_type="block",
            block_size=5,
            slq_probe_count=16,
            slq_lanczos_steps=12,
            slq_seed=9,
        )
        print(prior, "dense", expected, "operator", actual)
        assert np.all(np.isfinite(actual)) and actual[0] > -1e10
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("zero_rhs", [False, True])
def test_joint_pcg_failure_distinguishes_primary_and_schur_solves(zero_rhs, tmp_path):
    from TinyLensGpu.ObservationModel import read_source_fits, write_source_fits

    with jax.experimental.enable_x64():
        model = fit(
            backend=PixelizedImageProbModelOperator,
            dynamic=True,
            data=np.zeros_like(DATA) if zero_rhs else DATA,
            evidence_mode="joint",
        )
        model.pcg_max_iter = 1
        theta = model.get_values()
        result, diag = model.evaluate_with_diagnostics(theta)
        assert diag.valid == zero_rhs
        assert bool(result.solver_info.converged) == zero_rhs
        assert bool(result.evaluate_source(0.0, 0.0)[1]) == zero_rhs
        if zero_rhs:
            path = tmp_path / "evidence-only.fits"
            write_source_fits(path, result, intensity_unit="Jy")
            value, supported = read_source_fits(path).evaluate_source(0.0, 0.0)
            assert supported and value == 0
        assert not diag.evidence_valid and diag.gradient_valid is False
        reason = "auxiliary" if zero_rhs else "primary"
        assert reason in diag.evidence_invalid_reason
        assert result.log_evidence == -1e10
        assert not np.any(result.source_pixels)
        assert not np.any(result.lens_amplitudes)
        assert not np.any(result.model_image)
        value, gradient = jax.jit(jax.value_and_grad(model))(theta)
        assert value == -1e10 and np.isnan(gradient).all()


def test_joint_invalid_prior_determinant_preserves_both_components():
    with jax.experimental.enable_x64():
        model = joint_shear_fit("graph", damping=1e-30)
        theta = model.get_values()
        result, diag = model.evaluate_with_diagnostics(theta)
        assert diag.valid and not diag.evidence_valid
        assert not np.isfinite(diag.scaled_prior_logdet)
        assert np.isfinite(diag.scaled_curvature_logdet)
        assert result.log_evidence == -1e10
        reference = model.reconstruct(theta)
        for name in ("source_pixels", "lens_amplitudes", "model_image"):
            values = getattr(result, name)
            assert np.linalg.norm(values) > 0
            np.testing.assert_allclose(values, getattr(reference, name))


def test_joint_schur_uses_physical_coordinates_with_luminosity_weighting():
    with jax.experimental.enable_x64():
        options = dict(rho=1.2, adapt_image=DATA[::-1])
        dense = joint_shear_fit("graph", dense=True, **options)
        model = joint_shear_fit("graph", slq_seed=9, **options)
        theta = dense.get_values()
        expected, ref = dense.evaluate_with_diagnostics(theta)
        actual, diag = model.evaluate_with_diagnostics(theta)
        assert diag.valid and diag.evidence_valid
        assert np.ptp(diag.regularization_scale) > 0
        np.testing.assert_allclose(diag.regularization_scale, ref.regularization_scale)
        np.testing.assert_allclose(
            actual.lens_amplitudes, expected.lens_amplitudes, atol=1e-7
        )
        np.testing.assert_allclose(
            actual.log_evidence, expected.log_evidence, atol=1e-6
        )
