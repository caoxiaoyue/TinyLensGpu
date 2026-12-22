"""Constrained scattered fits against independent masked, PSF-blurred NNLS."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.utils.lensing import UnstructuredGrid

from .test_unstructured_joint import ANCHORS, DATA, MASK, NOISE, explicit_design, fit

THETA = np.array([0.42, np.log(2.5)])


def scene(order, joint):
    design, prior, nodes, areas = explicit_design(*THETA, order=order, joint=joint)
    data = np.zeros_like(DATA)
    data[~MASK] = design @ [1, -0.5, 0.3, -0.2, 0.7, 0.2, -0.15][: len(prior)]
    return design, prior, data, UnstructuredGrid(nodes, areas)


def positive(solver, **options):
    if solver == "pnpg":
        options.update(backend=PixelizedImageProbModelOperator)
        options.setdefault("pnpg_rtol", 1e-9)
    return fit(solver_type=solver, dynamic=True, **options)


def reference_nnls(design, prior, data):
    noise = NOISE[~MASK]
    augmented = np.vstack([design / noise[:, None], np.diag(np.sqrt(prior))])
    target = np.r_[data[~MASK] / noise, np.zeros(len(prior))]
    expected, norm = nnls(augmented, target)
    n = len(ANCHORS)
    score = -0.5 * (
        norm**2 - prior[n:] @ (expected[n:] ** 2)
        + np.linalg.slogdet(augmented[:, :n].T @ augmented[:, :n])[1]
        - np.log(prior[:n]).sum()
        + np.log(2 * np.pi * noise**2).sum()
    )
    return expected, norm, score, augmented, target


@pytest.mark.parametrize("solver", ["pnpg", "nnls"])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("fixed", [False, True])
def test_mixed_constraints(solver, order, joint, fixed):
    with jax.experimental.enable_x64():
        design, prior, data, grid = scene(order, joint)
        model = positive(
            solver,
            order=order,
            joint=joint,
            data=data,
            fixed_source_grid=grid if fixed else None,
        )
        result, diag = model.evaluate_with_diagnostics(model.get_values())
        assert diag.evidence_approximation == "unconstrained_curvature"
        assert diag.valid and diag.evidence_valid and diag.gradient_valid
        x = np.asarray(result.source_pixels)
        assert 0 < np.count_nonzero(x) < len(x)
        if joint:
            assert np.count_nonzero(result.lens_amplitudes) == 1
            x = np.r_[x, result.lens_amplitudes]
        expected, norm, score, augmented, target = reference_nnls(design, prior, data)
        residual = augmented @ x - target
        dual = augmented.T @ residual
        assert x.min() >= 0 and dual.min() >= -1e-8
        np.testing.assert_allclose(x * dual, 0, atol=1e-8)
        np.testing.assert_allclose(x, expected, atol=1e-8)
        np.testing.assert_allclose(residual @ residual, norm**2, rtol=1e-9)
        np.testing.assert_allclose(
            result.model_image[~MASK], design @ expected, atol=1e-8
        )
        np.testing.assert_allclose(result.log_evidence, score, atol=1e-7, rtol=0)


@pytest.mark.parametrize("solver", ["pnpg", "nnls"])
@pytest.mark.parametrize("joint", [True, False])
def test_stable_derivatives(solver, joint):
    with jax.experimental.enable_x64():
        _, _, data, _ = scene(1, joint)
        options = (
            {"preconditioner_type": "block", "block_size": 3}
            if solver == "pnpg"
            else {}
        )
        model = positive(solver, order=1, joint=joint, data=data, **options)
        theta = model.get_values()

        def amplitudes(params):
            result = model.evaluate(params)
            if not joint:
                return result.source_pixels
            return jnp.concatenate((result.source_pixels, result.lens_amplitudes))

        jacobian = jax.jit(jax.jacrev(amplitudes))(theta)
        score, gradient = jax.jit(jax.value_and_grad(make_likelihood(model)))(theta)
        print(solver, score, gradient, jacobian)
        assert np.isfinite(jacobian).all() and np.isfinite(gradient).all()

        def reference(params):
            design, prior, *_ = explicit_design(*params, order=1, joint=joint)
            x, _, score, *_ = reference_nnls(design, prior, data)
            return np.r_[x, score]

        center = reference(THETA)
        np.testing.assert_allclose(score, center[-1], atol=1e-7)
        for h in (1e-5, 5e-6):
            for i, step in enumerate(h * np.eye(2)):
                plus, minus = reference(THETA + step), reference(THETA - step)
                for trial in (plus, minus):
                    np.testing.assert_array_equal(trial[:-1] > 0, center[:-1] > 0)
                np.testing.assert_allclose(
                    np.r_[jacobian[:, i], gradient[i]],
                    (plus - minus) / (2 * h),
                    rtol=1e-4,
                    atol=1e-7,
                )


@pytest.mark.parametrize("solver", ["pnpg", "nnls"])
def test_weak_foreground_constraint_retains_fit_but_rejects_gradient(solver):
    with jax.experimental.enable_x64():
        design, prior, data, _ = scene(0, True)
        f = design / NOISE[~MASK, None]
        # The second lens amplitude and its dual are both zero.
        expected = np.array([1, 0, 0.3, 0, 0.7, 0.2, 0])
        rhs = (f.T @ f + np.diag(prior)) @ expected - [0, 1, 0, 1, 0, 0, 0]
        data[~MASK] = NOISE[~MASK] * np.linalg.lstsq(f.T, rhs, rcond=None)[0]
        model = positive(solver, data=data)
        theta = model.get_values()
        result, diag = model.evaluate_with_diagnostics(theta)
        assert diag.valid and diag.evidence_valid and not diag.gradient_valid
        assert not result.solver_info.gradient_valid
        np.testing.assert_allclose(
            np.r_[result.source_pixels, result.lens_amplitudes], expected, atol=1e-8
        )
        score, gradient = jax.jit(jax.value_and_grad(make_likelihood(model)))(theta)
        np.testing.assert_allclose(score, result.log_evidence)
        assert np.isnan(gradient).all()
        derivative = jax.jit(
            jax.grad(lambda p: model.evaluate(p).lens_amplitudes.sum())
        )
        assert np.isnan(derivative(theta)).all()


def test_pnpg_failure_distinguishes_primary_from_auxiliary_solve():
    with jax.experimental.enable_x64():
        _, _, data, _ = scene(0, True)
        for budget in (1, 1000):
            model = positive("pnpg", data=data, pnpg_max_iter=budget, evidence_mode="joint")
            model.pcg_max_iter = 1
            result, diag = model.evaluate_with_diagnostics(model.get_values())
            assert diag.source_record["solver"]["pnpg_max_iter"] == budget
            assert diag.source_record["solver"]["pnpg_rtol"] == 1e-9
            assert not diag.evidence_valid and not diag.gradient_valid
            assert result.log_evidence == -1e10
            assert diag.valid == (budget > 1)
            assert np.any(result.source_pixels) == diag.valid
            assert np.any(result.lens_amplitudes) == diag.valid
            assert (
                "auxiliary" if diag.valid else "primary"
            ) in diag.evidence_invalid_reason


def test_pnpg_adjoint_failure_preserves_solution():
    with jax.experimental.enable_x64():
        _, _, data, _ = scene(0, True)
        model = positive("pnpg", joint=True, data=data)
        model.pcg_backward_max_iter = 1

        def lens_flux(params):
            return model.reconstruct(params).lens_amplitudes.sum()

        flux, gradient = jax.jit(jax.value_and_grad(lens_flux))(model.get_values())
        assert flux > 0
        assert np.isnan(gradient).all()


@pytest.mark.parametrize(
    "name,bad",
    [
        ("pnpg_rtol", np.nan),
        ("pnpg_rtol", np.inf),
        ("pnpg_rtol", -1),
        ("pnpg_power_iter", -1),
        ("pnpg_power_iter", 2.5),
        ("pnpg_max_iter", -1),
        ("pnpg_max_iter", 1.5),
        ("pnpg_max_iter", True),
    ],
)
def test_pnpg_rejects_invalid_controls(name, bad):
    with pytest.raises(ValueError, match=name):
        positive("pnpg", **{name: bad})
