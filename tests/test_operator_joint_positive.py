"""Physical joint and constrained fits on adaptive source grids."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls

from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import GaussianEllipse
from tests.test_dense_source_evidence import DATA, MASK, NOISE, model, precision

ARGS = ("mixture_cdf", "metric_energy", 1, "derivative")
EPSILON = 4.0


def foreground():
    return [
        GaussianEllipse(flux=1.0, sigma=0.14, e1=0.0, e2=0.0, center_x=0.1, center_y=y)
        for y in (-0.3, 0.3)
    ]


@pytest.mark.integration
@pytest.mark.parametrize("solver", ["pnpg", "schur_apg"])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_positive_fit(solver, joint, fixed):
    with jax.experimental.enable_x64():
        theta = jnp.array([0.13])
        weight = "node" if fixed else "derivative"
        args = ("mixture_cdf", "metric_energy", 1, weight)
        grid = model(*args, gamma=0.1).evaluate().source_grid if fixed else None
        dense = model(
            *args,
            fixed_source_grid=grid,
            solver_type="nnls",
            lens_light=foreground() if joint else [],
            lens_light_regularization=EPSILON,
        )
        expected, diag = dense.evaluate_with_diagnostics(theta)
        fit = model(
            *args,
            fixed_source_grid=grid,
            backend=PixelizedImageProbModelOperator,
            solver_type=solver,
            preconditioner_type="block" if fixed else "gmg",
            lens_light=foreground() if joint else [],
            lens_light_regularization=EPSILON,
            block_size=2,
            pnpg_rtol=1e-8,
            schur_apg_rtol=1e-8,
        )
        result = jax.jit(fit.reconstruct)(theta)
        info = result.solver_info
        assert info.converged and not info.failed, info
        assert info.convergence_metric <= 1e-8
        assert info.kkt_violation <= 1e-8 and info.min_active_residual > 0
        s = np.asarray(result.source_pixels)
        assert np.min(s) == 0 and np.max(s) > 0
        np.testing.assert_allclose(s, expected.source_pixels, atol=1e-5)
        if joint:
            a = np.asarray(result.lens_amplitudes)
            assert np.min(a) == 0 and np.max(a) > 0
            np.testing.assert_allclose(a, expected.lens_amplitudes, atol=1e-5)
        else:
            assert result.lens_amplitudes is None
            a = np.empty(0)
        residual = ((DATA - result.model_image) / NOISE)[~MASK]
        np.testing.assert_allclose(
            residual, diag.normalized_residuals[~MASK], atol=1e-5
        )
        r = precision(
            expected.source_grid,
            np.asarray(diag.regularization_scale).ravel(),
            "metric_energy",
            1,
            weight,
            3.7,
        )
        objective = residual @ residual + s @ r @ s + EPSILON * (a @ a)
        target = (
            diag.chi2
            + diag.source_regularization_energy
            + (EPSILON * np.sum(np.asarray(expected.lens_amplitudes)**2) if joint else 0)
        )
        # Dense interior-point iterates approach active bounds from above.
        # Check the optimum more tightly with an independent active-set solve.
        np.testing.assert_allclose(objective, target, rtol=2e-8)
        with ck.ActiveContext(dense):
            dense.fill_params(theta)
            design, _ = dense.sim_obj.design_matrix(source_bbox=expected.source_bbox)
        prior = EPSILON * np.eye(design.shape[1])
        prior[:16, :16] = r
        augmented = np.vstack(
            [design / NOISE[~MASK, None], np.linalg.cholesky(prior).T]
        )
        reference, norm = nnls(
            augmented, np.r_[DATA[~MASK] / NOISE[~MASK], np.zeros(len(prior))]
        )
        np.testing.assert_array_equal(np.r_[s, a] == 0, reference == 0)
        np.testing.assert_allclose(objective, norm**2, rtol=1e-12)
        print(
            solver,
            joint,
            weight,
            int(info.n_iter),
            float(info.convergence_metric),
            float(np.max(np.abs(s - expected.source_pixels))),
            float(np.max(np.abs(residual - diag.normalized_residuals[~MASK]))),
            float(objective - target),
        )


@pytest.mark.integration
@pytest.mark.parametrize("strength", [1e-3, 1e4])
def test_joint_block_schur_preserves_physical_system(strength):
    with jax.experimental.enable_x64():
        grid = model(*ARGS, gamma=0.1).evaluate().source_grid
        options = dict(
            gamma=0.13,
            fixed_source_grid=grid,
            strength=strength,
            lens_light_regularization=EPSILON,
        )
        dense = model(*ARGS, lens_light=foreground(), **options)
        expected, diag = dense.evaluate_with_diagnostics()
        fit = model(
            *ARGS,
            backend=PixelizedImageProbModelOperator,
            solver_type="pcg",
            preconditioner_type="block",
            block_size=1,
            lens_light=foreground(),
            **options,
        )
        fit.pcg_rtol = 1e-11
        result = fit.reconstruct()
        assert result.solver_info.converged, result.solver_info
        design, _ = dense.sim_obj.design_matrix(source_bbox=expected.source_bbox)
        f = np.asarray(design) / NOISE[~MASK, None]
        d = np.asarray(diag.regularization_scale).ravel()
        r = precision(grid, d, "metric_energy", 1, "derivative", strength)
        cross = f[:, :16].T @ f[:, 16:]
        lens = f[:, 16:].T @ f[:, 16:] + EPSILON * np.eye(2)
        # With singleton source blocks the undamped approximate complement
        # can be checked directly in physical coordinates.
        blocks, pixels = fit.sim_obj.build_data_blocks(
            fit.noise_1d, *expected.source_bbox, block_size=1
        )
        diagonal = np.empty(16)
        diagonal[np.asarray(pixels).ravel()] = np.asarray(blocks).ravel()
        diagonal += r.diagonal()
        minimum = np.linalg.eigvalsh(lens - cross.T @ (cross / diagonal[:, None]))[0]
        print(strength, minimum, result.solver_info)
        assert (minimum < 0) == (strength < 1)
        s, a = np.asarray(result.source_pixels), np.asarray(result.lens_amplitudes)
        np.testing.assert_allclose(s, expected.source_pixels, atol=1e-8)
        np.testing.assert_allclose(a, expected.lens_amplitudes, atol=1e-9)
        residual = f @ np.r_[s, a] - DATA[~MASK] / NOISE[~MASK]
        np.testing.assert_allclose(
            f.T @ residual + np.r_[r @ s, EPSILON * a], 0, atol=1e-7
        )


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("solver", ["pnpg", "schur_apg", "pcg"])
def test_exhausted_joint_budget(fixed, solver):
    with jax.experimental.disable_x64():
        grid = model(*ARGS, gamma=0.1).evaluate().source_grid if fixed else None
        fit = model(
            *ARGS,
            backend=PixelizedImageProbModelOperator,
            solver_type=solver,
            lens_light=foreground(),
            fixed_source_grid=grid,
            pnpg_max_iter=0,
            schur_apg_max_iter=0,
        )
        fit.pcg_max_iter = 0
        result = jax.jit(fit.reconstruct)(jnp.array([0.13]))
        info = result.solver_info
        assert not info.converged and info.n_iter == 0
        metric = info.residual_norm if solver == "pcg" else info.convergence_metric
        assert np.isfinite(metric) and metric > 0
        assert result.log_evidence is None
        for values in (
            result.source_pixels,
            result.lens_amplitudes,
            result.model_image,
        ):
            np.testing.assert_array_equal(values, 0)


@pytest.mark.integration
@pytest.mark.parametrize("solver", ["pcg", "pnpg", "schur_apg"])
@pytest.mark.parametrize("mode", ["source_only", "joint"])
def test_joint_score_foreground_schur_convention(solver, mode):
    with jax.experimental.enable_x64():
        theta = jnp.array([0.13])
        dense = model(
            *ARGS,
            solver_type="cholesky" if solver == "pcg" else "nnls",
            evidence_mode=mode,
            lens_light=foreground(),
            lens_light_regularization=EPSILON,
        )
        fit = model(
            *ARGS,
            backend=PixelizedImageProbModelOperator,
            solver_type=solver,
            lens_light=foreground(),
            lens_light_regularization=EPSILON,
            pnpg_rtol=1e-8,
            schur_apg_rtol=1e-8,
            slq_seed=17,
            evidence_mode=mode,
        )
        fit.pcg_rtol = 1e-11
        expected, ref = dense.evaluate_with_diagnostics(theta)
        result, diag = fit.evaluate_with_diagnostics(theta)
        assert diag.valid and diag.evidence_valid
        # Compare the Schur normalization independently of the small objective
        # gap between interior-point NNLS and the projected solution.
        prior = precision(expected.source_grid, np.asarray(ref.regularization_scale).ravel(),
                          "metric_energy", 1, "derivative", 3.7)

        def objective(solution, info):
            s, a = np.asarray(solution.source_pixels), np.asarray(solution.lens_amplitudes)
            return info.chi2 + s @ prior @ s + (EPSILON * (a @ a) if mode == "joint" else 0)

        gap = objective(result, diag) - objective(expected, ref)
        assert abs(gap) < (1e-7 if solver == "pcg" else 1e-5)
        np.testing.assert_allclose(
            result.log_evidence, expected.log_evidence - 0.5 * gap, rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(
            [diag.scaled_prior_logdet, diag.scaled_curvature_logdet],
            [ref.scaled_prior_logdet, ref.scaled_curvature_logdet],
            rtol=0,
            atol=1e-8,
        )
