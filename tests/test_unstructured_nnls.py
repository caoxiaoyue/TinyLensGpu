"""Constrained dense fits on four fixed scattered nodes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


NODES = np.array([[-0.6, -0.4], [0.55, -0.35], [0.1, 0.65], [0.2, 0.1]])
NOISE = 0.1


def response(order):
    rows = []
    for y in (-0.4, 0, 0.4):
        for x in (-0.4, 0, 0.4):
            offsets = (NODES - [x, y]) / 1.8
            r = np.linalg.norm(offsets, axis=1)
            weights = (1 - r) ** 4 * (1 + 4 * r)
            if order == 0:
                rows.append(weights / weights.sum())
            else:
                plane = np.column_stack((np.ones(4), offsets))
                rhs = plane.T * weights
                ridge = weights.sum() * np.diag([0, 1e-7, 1e-7])
                rows.append(np.linalg.solve(rhs @ plane + ridge, rhs)[0])
    return np.array(rows)


def fit(order, data, *, dynamic=False):
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=4,
        unstructured_config=UnstructuredConfig(mls_order=order),
        regularization_type="zero-order",
        log_lambda_reg=0.0,
    )
    shear = Shear(0.0, 0.0)
    if dynamic:
        shear.gamma1.to_dynamic()
        source.log_lambda_reg.to_dynamic()
    return PixelizedImageProbModel(
        data.reshape(3, 3),
        np.full((3, 3), NOISE),
        np.ones((1, 1)),
        0.4,
        PhysicalModel(lens_mass=[shear], source_light=[source]),
        fixed_source_grid=UnstructuredGrid(NODES, np.full(4, 0.36)),
        solver_type="nnls",
    )


@pytest.mark.parametrize("order", [0, 1])
def test_constrained_fit_matches_augmented_least_squares(order):
    mapping = response(order)
    data = mapping @ [1.0, -0.25, -0.1, 0.15]
    design = np.vstack((mapping / NOISE, 0.5 * np.eye(4)))
    target = np.r_[data / NOISE, np.zeros(4)]
    expected, residual = nnls(design, target)
    assert 0 < np.count_nonzero(expected) < 4
    with jax.experimental.enable_x64():
        result, diagnostics = fit(order, data).evaluate_with_diagnostics()
    solution = np.asarray(result.source_pixels)
    dual = design.T @ (design @ solution - target)
    assert solution.min() >= 0
    assert dual.min() >= -1e-9
    np.testing.assert_allclose(solution * dual, 0, atol=1e-9)
    np.testing.assert_allclose(solution, expected, atol=1e-9)
    np.testing.assert_allclose(
        result.model_image.ravel(), mapping @ expected, atol=1e-9
    )
    if order:
        assert result.model_image.min() < -0.01
    else:
        assert result.model_image.min() >= 0
    objective = diagnostics.chi2 + diagnostics.source_regularization_energy
    np.testing.assert_allclose(objective, residual**2, rtol=1e-10)
    score = -0.5 * (
        residual**2
        + np.linalg.slogdet(design.T @ design)[1]
        - 4 * np.log(0.25)
        + 9 * np.log(2 * np.pi * NOISE**2)
    )
    np.testing.assert_allclose(result.log_evidence, score, atol=1e-9, rtol=0)
    assert diagnostics.evidence_approximation == "unconstrained_curvature"


def test_stable_active_set_source_and_likelihood_derivatives():
    data = response(1) @ [1.0, -0.25, -0.1, 0.15]
    with jax.experimental.enable_x64():
        model = fit(1, data, dynamic=True)
        theta = jnp.array([0.01, 0.04])
        result, diagnostics = model.evaluate_with_diagnostics(theta)
        assert diagnostics.gradient_valid and result.solver_info.converged

        def source(params):
            return model.evaluate(params).source_pixels

        gradient = jax.jit(jax.grad(model))(theta)
        jacobian = jax.jit(jax.jacrev(source))(theta)
        assert np.all(np.abs(gradient) > 1e-4)
        evaluate = jax.jit(model.evaluate)
        for i, direction in enumerate(np.eye(2)):
            for step in (1e-4, 1e-5):
                plus = evaluate(theta + step * direction)
                minus = evaluate(theta - step * direction)
                for trial in (plus, minus):
                    np.testing.assert_array_equal(
                        trial.source_pixels > 0, result.source_pixels > 0
                    )
                np.testing.assert_allclose(
                    jacobian[:, i],
                    (plus.source_pixels - minus.source_pixels) / (2 * step),
                    atol=1e-9,
                    rtol=1e-4,
                )
                np.testing.assert_allclose(
                    gradient[i],
                    (plus.log_evidence - minus.log_evidence) / (2 * step),
                    rtol=1e-4,
                )


def test_failed_solve_cannot_become_a_zero_reconstruction(monkeypatch):
    from TinyLensGpu.ObservationModel.LensImage import pixelized_image_model as dense

    solve = dense.solve_nnls

    def failed_solve(*args):
        x, chol, info = solve(*args)
        return x, chol, info._replace(converged=jnp.asarray(False))

    # Inject a failed certificate independently of device and roundoff.
    monkeypatch.setattr(dense, "solve_nnls", failed_solve)
    model = fit(0, np.ones(9))
    image, pixels = model.forward_model(return_source=True)
    assert np.isnan(pixels).all() and np.isnan(image).all()
    result, diagnostics = model.evaluate_with_diagnostics()
    assert not result.solver_info.converged
    assert not diagnostics.valid and not diagnostics.evidence_valid
    assert float(model()) == -1e10


def test_weakly_active_node_invalidates_gradients_only():
    # Force zero dual margin at node 1 while node 0 remains bright.
    design = response(0) / NOISE
    expected = np.array([1.0, 0.0, 0.0, 0.0])
    rhs = (design.T @ design + 0.25 * np.eye(4)) @ expected - [0, 0, 1, 1]
    data = NOISE * np.linalg.lstsq(design.T, rhs, rcond=None)[0]
    with jax.experimental.enable_x64():
        model = fit(0, data, dynamic=True)
        theta = jnp.zeros(2)
        result, diagnostics = model.evaluate_with_diagnostics(theta)
        assert diagnostics.valid and diagnostics.evidence_valid
        np.testing.assert_allclose(result.source_pixels, expected, atol=1e-10)
        assert not diagnostics.gradient_valid
        assert not result.solver_info.gradient_valid
        assert np.all(np.isnan(jax.jit(jax.grad(model))(theta)))
