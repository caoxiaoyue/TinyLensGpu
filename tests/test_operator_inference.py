"""End-to-end adaptive likelihoods under repeated inference transforms."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from tests.test_dense_source_evidence import DATA, model
from tests.test_operator_joint_positive import ARGS, EPSILON, foreground

pytestmark = pytest.mark.integration
SOLVERS = ["pcg", "pnpg", "schur_apg"]


def likelihood(
    solver, evidence="slq", joint=True, *, dense=False, budget=(2, 4), **kwargs
):
    rho = ParamU("adaptive_reg_rho", 2.0, limits=[0.0, 10.0])
    rho.to_dynamic()
    strength = ParamU("log_lambda_reg", 1.2)
    strength.to_dynamic()
    options = dict(
        lens_light=foreground() if joint else [],
        lens_light_regularization=EPSILON,
        rho=rho,
        log_strength=strength,
        **kwargs,
    )
    if dense:
        options.update(solver_type="cholesky" if solver == "pcg" else "nnls")
    else:
        tol = 1e-8 if jax.config.x64_enabled else 1e-4
        options.update(
            backend=PixelizedImageProbModelOperator,
            solver_type=solver,
            preconditioner_type="block",
            block_size=2,
            evidence_logdet="slq" if evidence == "floor" else evidence,
            evidence_block_size=1,
            pnpg_rtol=tol,
            schur_apg_rtol=tol,
            slq_seed=17,
            slq_probing_stride=budget[0],
            slq_lanczos_steps=budget[1],
        )
    args = (*ARGS[:2], 2, ARGS[3]) if evidence == "floor" else ARGS
    fit = model(*args, **options)
    if not dense:
        fit.pcg_rtol = 1e-11 if jax.config.x64_enabled else 1e-5
    return fit


@pytest.mark.parametrize("solver", SOLVERS)
def test_joint_score_gradient(solver):
    with jax.experimental.enable_x64():
        theta = jnp.array([0.137, 1.2, 2.3])
        fit = likelihood(solver)
        dense = likelihood(solver, dense=True)
        gradient = jax.jit(jax.grad(fit))(theta)
        # Dense NNLS uses a dynamic interior-point loop (forward AD only).
        expected = jax.jit(jax.jacfwd(dense))(theta)
        evaluate = jax.jit(fit.evaluate)
        center = evaluate(theta)
        h = 1e-5
        diff = []
        for delta in h * jnp.eye(3):
            plus, minus = evaluate(theta + delta), evaluate(theta - delta)
            for result in (plus, minus):
                assert result.solver_info.converged
                if solver != "pcg":
                    for field in ("source_pixels", "lens_amplitudes"):
                        np.testing.assert_array_equal(
                            getattr(result, field) > 0, getattr(center, field) > 0
                        )
            diff.append((plus.log_evidence - minus.log_evidence) / (2 * h))
        print(solver, gradient, gradient - expected, gradient - jnp.array(diff))
        np.testing.assert_allclose(gradient, diff, atol=1e-6, rtol=0)
        # Interior-point iterates approach active bounds from above.
        tolerance = 1e-8 if solver == "pcg" else 3e-5
        np.testing.assert_allclose(gradient, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    "evidence,joint",
    [
        (method, joint)
        for method in ("slq", "block", "overlap")
        for joint in (False, True)
    ]
    + [("floor", False)],
)
@pytest.mark.parametrize("x64", [False, True])
def test_batched_score(solver, evidence, joint, x64):
    with jax.experimental.enable_x64(x64):
        # With pre-PSF clipping the batched FP32 joint solve can need over
        # 1000 PNPG iterations at the same 1e-4 convergence threshold.
        fit = likelihood(solver, evidence, joint, n=8, pnpg_max_iter=3000)
        proposals = jnp.array(
            [
                [0.137, 1.2, 2.3],
                [0.137, 1.2, jnp.nan],
                [0.14, 1.3, 1.8],
                [0.137, 1.2, -0.1],
            ]
        )
        if evidence == "floor":
            # Reduce strength for the stiffer second-order metric prior.
            proposals = proposals.at[:, 1].add(-5.0)
        score = make_likelihood(
            fit,
            vectorized=True,
            vectorized_chunk_size=2,
            evidence_floor=-1e5 if evidence == "floor" else None,
        )
        batch = jax.jit(score).lower(proposals)
        # No full source precision, joint curvature or fitted image design.
        ir = batch.as_text()
        for shape in ("64x64", "66x66", "30x64", "64x30", "30x66", "66x30"):
            assert f"{shape}xf" not in ir
        actual = batch.compile()(proposals)
        individual = np.array([score(p) for p in proposals[::2]])
        print(solver, evidence, joint, x64, actual, actual[::2] - individual)
        assert np.all(np.isfinite(individual) & (individual > -1e9))
        np.testing.assert_allclose(
            actual[::2], individual, atol=2e-3 if not x64 else 1e-7, rtol=0
        )
        np.testing.assert_array_equal(actual[1::2], -1e10)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("evidence", ["slq", "block", "overlap", "floor"])
def test_unconverged_score(solver, evidence):
    with jax.experimental.disable_x64():
        fit = likelihood(
            solver,
            evidence,
            joint=evidence != "floor",
            pnpg_max_iter=0,
            schur_apg_max_iter=0,
        )
        fit.pcg_max_iter = 0
        floor = -1e5 if evidence == "floor" else None
        theta = jnp.array([0.137, 1.2, 2.3])
        result = jax.jit(lambda p: fit.evaluate(p, evidence_floor=floor))(theta)
        assert not result.solver_info.converged
        assert result.solver_info.n_iter == 0
        assert result.log_evidence == -1e10
        np.testing.assert_array_equal(result.source_pixels, 0)
        np.testing.assert_array_equal(result.model_image, 0)


def test_fixed_grid_reuse_and_invalidation():
    with jax.experimental.enable_x64():
        grid = model(*ARGS, gamma=0.1).evaluate().source_grid
        other = model(*ARGS, gamma=0.2).evaluate().source_grid
        theta = jnp.array([0.137, 1.2, 2.3])
        errors = []
        scores = []
        # Rebuild fixed inputs as required by the model contract. Compare
        # each prepared mapping with freshly traced rays and dense evidence.
        for change in (
            {},
            dict(adapt_image=DATA[::-1] + 0.5),
            dict(fixed_source_grid=other),
            dict(projection=4),
            dict(envelope="pow1"),
        ):
            options = dict(fixed_source_grid=grid) | change
            moving = likelihood("pcg", joint=False, **options)
            warm = jax.jit(moving.evaluate)
            baseline = warm(theta)
            scores.append(float(baseline.log_evidence))
            for gamma in (0.137, 0.15):
                prepared = likelihood("pcg", joint=False, gamma=gamma, **options)
                reuse = jax.jit(prepared.evaluate)
                for strength, rho in [(1.2, 2.3), (1.5, 2.3), (1.2, 3.0), (1.2, 2.3)]:
                    cold = model(
                        *ARGS,
                        gamma=gamma,
                        strength=np.exp(strength),
                        rho=rho,
                        **options,
                    ).evaluate()
                    for result in (
                        reuse(jnp.array([strength, rho])),
                        warm(jnp.array([gamma, strength, rho])),
                    ):
                        assert result.solver_info.converged
                        for axis in ("x_axis", "y_axis"):
                            np.testing.assert_array_equal(
                                getattr(result.source_grid, axis),
                                getattr(options["fixed_source_grid"], axis),
                            )
                        np.testing.assert_allclose(
                            result.source_pixels, cold.source_pixels, rtol=0, atol=1e-8
                        )
                        errors.append(float(result.log_evidence - cold.log_evidence))
        print("Fixed grid", scores, max(map(abs, errors)))
        assert np.all(np.abs(np.array(scores[1:]) - scores[0]) > 1e-4)
        np.testing.assert_allclose(errors, 0, atol=1e-8)


@pytest.mark.parametrize("evidence", ["slq", "overlap", "block", "floor"])
def test_approximate_score_gradient(evidence):
    with jax.experimental.enable_x64():
        theta = jnp.array([0.137, 1.2, 2.3])
        joint = evidence != "floor"
        fit = likelihood("pcg", evidence, joint, n=8)
        floor = None if joint else -1e5

        def score(p):
            return fit(p, evidence_floor=floor)

        evaluate = jax.jit(score)
        actual = jax.jit(jax.grad(score))(theta)
        h = 1e-5
        fd = jnp.array(
            [
                (evaluate(theta + d) - evaluate(theta - d)) / (2 * h)
                for d in h * jnp.eye(3)
            ]
        )
        np.testing.assert_allclose(actual, fd, atol=2e-6, rtol=0)
        if evidence == "slq":
            # Separate stochastic/quadrature error from differentiation error.
            dense = likelihood("pcg", dense=True, n=8)
            exact = jax.jit(jax.grad(dense))(theta)
            full = likelihood("pcg", n=8, budget=(8, 32))
            reference = jax.jit(jax.grad(full))(theta)
            print("SLQ gradient errors", actual - exact, reference - exact)
            np.testing.assert_allclose(reference, exact, atol=1e-6, rtol=0)
            assert jnp.linalg.norm(reference - exact) < jnp.linalg.norm(actual - exact)
        print(evidence, "gradient", actual, "FD error", actual - fd)


@pytest.mark.parametrize(
    "values, reason",
    [
        ([0.137, 1.2, -0.5], "adaptive_reg_rho"),
        ([0.137, jnp.inf, 2.3], "lambda_reg"),
    ],
)
def test_invalid_prior_is_identified(values, reason):
    fit = likelihood("pcg", joint=False)
    theta = jnp.array(values)
    result, diag = fit.evaluate_with_diagnostics(theta)
    assert result.solver_info.failed and not result.solver_info.converged
    assert not diag.valid and not diag.evidence_valid
    assert reason in diag.invalid_reason
    assert not jnp.isfinite(jax.jit(jax.grad(fit))(theta)).all()
