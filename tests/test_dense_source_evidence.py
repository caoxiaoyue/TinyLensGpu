"""Small physical and scaled Gaussian inversions against independent NumPy solves."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import (
    GaussianEllipse,
    PhysicalModel,
    PixelizedSourceModel,
    Shear,
)

DATA = np.sin(np.arange(36).reshape(6, 6) / 5) + 0.6
NOISE = np.linspace(0.1, 0.4, 36).reshape(6, 6)
MASK = np.eye(6, dtype=bool)
ORDERS = ["zero-order", "first-order", "second-order"]


def model(
    grid,
    geometry,
    order,
    weighting,
    *,
    gamma=None,
    backend=PixelizedImageProbModel,
    n=4,
    rho=2.3,
    envelope="asinh",
    strength=3.7,
    projection=3,
    interpolation="bilinear",
    solver_type="cholesky",
    lens_light=None,
    adapt_image=DATA + 0.5,
    log_strength=None,
    **fixed,
):
    if gamma is None:
        gamma = ParamU("gamma1", 0.1)
        gamma.to_dynamic()
    source = PixelizedSourceModel(
        n,
        log_lambda_reg=np.log(strength) if log_strength is None else log_strength,
        source_grid_type=grid,
        regularization_geometry=geometry,
        regularization_type=ORDERS[order],
        adaptive_reg_weighting_scheme=weighting,
        adaptive_reg_rho=rho,
        adaptive_reg_envelope=envelope,
        adaptive_reg_projection_n=projection,
        interpolation=interpolation,
    )
    return backend(
        image_data=DATA,
        noise_map=NOISE,
        mask=MASK,
        dpix=0.2,
        nsub=2,
        adapt_image=adapt_image,
        psf_kernel=np.array([[0, 1, 0], [1, 6, 1], [0, 1, 0]]) / 10,
        phys_model=PhysicalModel(
            lens_mass=[Shear(gamma, 0.03)], source_light=[source], lens_light=lens_light
        ),
        solver_type=solver_type,
        **fixed,
    )


def precision(grid, d, geometry, order, weighting, strength):
    """Sum outer products of individual physical penalty rows."""
    q = np.zeros((16, 16))
    nodes = np.arange(16).reshape(4, 4)
    metric = geometry == "metric_energy"
    x, y = np.asarray(grid.x_axis), np.asarray(grid.y_axis)
    area = np.ptp(x) * np.ptp(y) if metric else 1.0

    def widths(axis):
        return np.gradient(axis) * [0.5, 1, 1, 0.5] if metric else np.ones(4)

    def add(ids, row, measure=1.0):
        if weighting == "node":
            row = row * d[ids]
        else:
            measure *= np.prod(d[ids]) ** (2 / len(ids))
        q[np.ix_(ids, ids)] += measure * np.outer(row, row)

    if order == 0:
        q = np.diag(d**2 * np.kron(widths(y), widths(x)) / area)
    else:
        for lines, axis, transverse in ((nodes, x, y), (nodes.T, y, x)):
            h = np.diff(axis) if metric else np.ones(3)
            for line, b in zip(lines, widths(transverse)):
                for end in (line, line[::-1]):
                    add(end[:1], [1])
                    if order == 2:
                        add(end[:2], [-1, 1])
                slopes = np.diff(np.eye(4), axis=0) / h[:, None]
                rows = slopes if order == 1 else np.diff(slopes, axis=0)
                measures = h if order == 1 else area / widths(axis)[1:-1]
                for row, measure in zip(rows, measures):
                    active = row != 0
                    add(line[active], row[active], b * measure)
    return strength * q


@pytest.mark.integration
@pytest.mark.parametrize("grid", ["mixture_cdf", "uniform"])
@pytest.mark.parametrize("geometry", ["metric_energy", "pixel"])
@pytest.mark.parametrize("order", [2, 1, 0])
@pytest.mark.parametrize("weighting", ["derivative", "node"])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
def test_dense_physical_solution(grid, geometry, order, weighting, fixed, envelope):
    with jax.experimental.enable_x64():
        options = {}
        if fixed:
            if grid == "uniform":
                options["fixed_source_bbox"] = np.array(
                    [-0.8, 0.8, -0.8, 0.8], dtype=np.float64
                )
            else:
                reference = model(grid, "pixel", 0, "node", gamma=0.1, rho=0.0)
                options["fixed_source_grid"] = reference.evaluate().source_grid
        strength = 3700.0 if order == 1 else 3.7
        fit = model(
            grid,
            geometry,
            order,
            weighting,
            strength=strength,
            envelope=envelope,
            interpolation="cubic_hermite" if fixed else "bilinear",
            projection=[4, 6, 3][order],
            **options,
        )
        theta = jnp.array([0.13])
        result, diag = fit.evaluate_with_diagnostics(theta)
        with ck.ActiveContext(fit):
            fit.fill_params(theta)
            design, _ = fit.sim_obj.design_matrix(source_bbox=result.source_bbox)
        d = np.asarray(diag.regularization_scale).ravel()
        r = precision(result.source_grid, d, geometry, order, weighting, strength)
        f = np.asarray(design) / NOISE[~MASK, None]
        data = DATA[~MASK] / NOISE[~MASK]
        s = np.linalg.solve(f.T @ f + r, f.T @ data)
        np.testing.assert_allclose(result.source_pixels, s, atol=1e-9)
        image = np.asarray(design) @ s
        residual = data - f @ s
        np.testing.assert_allclose(result.model_image[~MASK], image, atol=1e-9)
        np.testing.assert_allclose(
            diag.normalized_residuals[~MASK], residual, atol=1e-9
        )
        np.testing.assert_allclose(diag.chi2, residual @ residual)
        np.testing.assert_allclose(diag.source_regularization_energy, s @ r @ s)

        scaled = f / d
        prior = r / np.outer(d, d)
        curvature = prior + scaled.T @ scaled
        z = np.linalg.solve(curvature, scaled.T @ data)
        np.testing.assert_allclose(d * s, z, atol=1e-9)
        np.testing.assert_allclose(
            diag.scaled_prior_logdet, np.linalg.slogdet(prior)[1]
        )
        np.testing.assert_allclose(
            diag.scaled_curvature_logdet, np.linalg.slogdet(curvature)[1]
        )

        # Marginalize in image space, independently of either MAP system.
        covariance = np.eye(data.size) + f @ np.linalg.solve(r, f.T)
        score = -0.5 * (
            data @ np.linalg.solve(covariance, data)
            + np.linalg.slogdet(covariance)[1]
            + np.log(2 * np.pi * NOISE[~MASK] ** 2).sum()
        )
        np.testing.assert_allclose(result.log_evidence, score, atol=1e-9, rtol=1e-10)


@pytest.mark.integration
@pytest.mark.parametrize("vary", ["geometry", "projection", "rho"])
def test_trial_normalization_matches_fresh_fixed_mass_fit(vary):
    with jax.experimental.enable_x64():
        args = ("mixture_cdf", "metric_energy", 1, "derivative")
        fixed = {}
        if vary != "geometry":
            reference = model(*args, gamma=0.1, rho=0.0).evaluate()
            fixed["fixed_source_grid"] = reference.source_grid
        if vary == "rho":
            rho = ParamU("adaptive_reg_rho", 0.0, limits=[0.0, 10.0])
            rho.to_dynamic()
            fit = model(*args, gamma=0.13, rho=rho, **fixed)
            trials = [0.0, 3.0]
        else:
            rho = 0.0 if vary == "geometry" else 2.3
            fit = model(*args, rho=rho, **fixed)
            trials = [0.04, 0.22]

        evaluate = jax.jit(fit.evaluate)
        determinants = []
        for value in trials:
            theta = jnp.array([value])
            result, diag = fit.evaluate_with_diagnostics(theta)
            cold = model(
                *args,
                gamma=0.13 if vary == "rho" else value,
                rho=value if vary == "rho" else rho,
                **fixed,
            )
            expected, other = cold.evaluate_with_diagnostics()
            np.testing.assert_allclose(
                result.source_pixels, expected.source_pixels, atol=1e-9
            )
            np.testing.assert_allclose(
                result.log_evidence, expected.log_evidence, atol=1e-9
            )
            np.testing.assert_allclose(
                evaluate(theta).log_evidence, expected.log_evidence, atol=1e-9
            )
            np.testing.assert_allclose(
                diag.scaled_prior_logdet, other.scaled_prior_logdet
            )
            determinants.append(diag.scaled_prior_logdet)
        assert not np.isclose(*determinants)


@pytest.mark.integration
@pytest.mark.parametrize("solver", ["nnls", "cholesky"])
@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("weighting", ["derivative", "node"])
@pytest.mark.parametrize("mode", ["source_only", "joint"])
def test_dense_joint_physical_fit(solver, joint, weighting, mode):
    """Compare with an augmented least-squares solve in physical units."""
    with jax.experimental.enable_x64():
        lights = [
            GaussianEllipse(
                flux=1.0, sigma=0.14, e1=0.0, e2=0.0, center_x=0.1, center_y=y
            )
            for y in ((-0.3, 0.3) if joint else ())
        ]
        epsilon = 4.0
        fit = model(
            "mixture_cdf",
            "metric_energy",
            1,
            weighting,
            gamma=0.13,
            solver_type=solver,
            lens_light=lights,
            lens_light_regularization=epsilon,
            evidence_mode=mode,
        )
        result, diag = fit.evaluate_with_diagnostics(include_components=True)
        design, _ = fit.sim_obj.design_matrix(source_bbox=result.source_bbox)
        d = np.asarray(diag.regularization_scale).ravel()
        assert np.ptp(d) > 0.1
        r = precision(result.source_grid, d, "metric_energy", 1, weighting, 3.7)
        n = 16 + len(lights)
        prior = np.zeros((n, n))
        prior[:16, :16] = r
        prior[16:, 16:] = epsilon * np.eye(len(lights))
        f = np.asarray(design) / NOISE[~MASK, None]
        data = DATA[~MASK] / NOISE[~MASK]
        augmented = np.vstack([f, np.linalg.cholesky(prior).T])
        target = np.r_[data, np.zeros(n)]
        if solver == "nnls":
            expected, _ = nnls(augmented, target)
            # Interior-point iterates approach active bounds from above.
            tol = 1e-5
            assert np.any(expected[:16] == 0) and np.any(expected[:16] > 0)
            assert np.all(np.asarray(result.source_pixels) >= 0)
            if joint:
                assert np.any(expected[16:] == 0) and np.any(expected[16:] > 0)
                assert np.all(np.asarray(result.lens_amplitudes) >= 0)
        else:
            expected = np.linalg.lstsq(augmented, target, rcond=None)[0]
            tol = 1e-10
        s, a = expected[:16], expected[16:]
        assert diag.evidence_mode == mode
        count = n if mode == "joint" else 16
        assert diag.valid and diag.evidence_valid
        np.testing.assert_allclose(result.source_pixels, s, atol=tol, rtol=tol)
        if joint:
            np.testing.assert_allclose(result.lens_amplitudes, a, atol=tol, rtol=tol)
        else:
            assert result.lens_amplitudes is None

        image = np.asarray(design) @ expected
        residual = data - f @ expected
        for actual, reference in (
            (result.model_image[~MASK], image),
            (diag.source_image[~MASK], design[:, :16] @ s),
            (diag.lens_light_image[~MASK], design[:, 16:] @ a),
            (diag.normalized_residuals[~MASK], residual),
            (diag.chi2, residual @ residual),
            (diag.source_regularization_energy, s @ r @ s),
            (diag.lens_light_regularization_energy, epsilon * (a @ a) if mode == "joint" else 0),
        ):
            np.testing.assert_allclose(actual, reference, rtol=tol, atol=tol)

        # Only source variables change units. Both full determinants acquire
        # the same Jacobian, even with active non-negativity constraints.
        jacobian = 2 * np.log(d).sum()
        log_prior = np.linalg.slogdet(prior[:count, :count])[1]
        log_curvature = np.linalg.slogdet((f.T @ f + prior)[:count, :count])[1]
        np.testing.assert_allclose(diag.scaled_prior_logdet, log_prior - jacobian)
        np.testing.assert_allclose(
            diag.scaled_curvature_logdet, log_curvature - jacobian
        )
        score = -0.5 * (
            np.linalg.norm(augmented @ expected - target) ** 2
            + log_curvature
            - log_prior
            + np.log(2 * np.pi * NOISE[~MASK] ** 2).sum()
        )
        # Interior-point NNLS stops slightly inside the feasible set. Check
        # the objective gap separately from the evidence normalization.
        fitted = np.r_[result.source_pixels, result.lens_amplitudes] if joint else result.source_pixels
        gap = np.linalg.norm(augmented @ fitted - target) ** 2 - np.linalg.norm(augmented @ expected - target) ** 2
        assert -1e-10 <= gap <= tol
        if mode == "source_only":
            score += 0.5 * epsilon * np.sum(fitted[16:] ** 2)
        np.testing.assert_allclose(result.log_evidence, score - 0.5 * gap, atol=1e-7, rtol=1e-10)
        np.testing.assert_allclose(fit(), result.log_evidence, atol=1e-8)
