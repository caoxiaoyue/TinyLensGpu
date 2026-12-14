"""Public scattered-source likelihood and paired determinant checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig

from .test_unstructured_pcg import DATA, PSF


def fit(
    method, *, dense=False, damping=1e-3, lens_light=None, rho=0.0, reg_width=3, **kwargs
):
    anchors = (np.indices((3, 4)).reshape(2, -1).T - [1, 1.5]) * 0.55
    anchors += np.random.default_rng(7).normal(size=anchors.shape) * 0.04
    mass = Shear(0.1, 0.05)
    mass.gamma1.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(anchors),
        unstructured_config=UnstructuredConfig(
            first_order_method=method,
            first_order_damping=damping,
            max_neighbors=16,
            max_reg_neighbors=16,
            chunk_size=8,
            reg_bandwidth_scale=reg_width,
            bandwidth_scale=3,
        ),
        regularization_type="first-order" if method else "zero-order",
        log_lambda_reg=np.log(25.0),
        adaptive_reg_rho=rho,
    )
    source.log_lambda_reg.to_dynamic()
    cls = PixelizedImageProbModel if dense else PixelizedImageProbModelOperator
    return cls(
        DATA,
        0.2 + DATA / 10,
        PSF,
        0.4,
        PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=lens_light or []),
        mask=DATA == 0.5,
        nsub=2,
        image_plane_anchors=anchors,
        **kwargs,
    )


@pytest.mark.parametrize("method", ["graph", "mls"])
def test_fixed_probe_likelihood_gradient(method):
    with jax.experimental.enable_x64():
        model = fit(method, slq_probe_count=4, slq_lanczos_steps=6, slq_seed=9)
        theta = model.get_values()
        likelihood = make_likelihood(model)
        compiled = jax.jit(jax.value_and_grad(likelihood)).lower(theta).compile()
        value, grad = compiled(theta)
        assert value.shape == () and value > -1e10
        for h in (1e-5, 5e-6):
            fd = [
                (compiled(theta + d)[0] - compiled(theta - d)[0]) / (2 * h)
                for d in h * jnp.eye(2)
            ]
            np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(compiled(theta)[0], value, atol=1e-10, rtol=0)
        print(method, value, grad, fd)

        def objective(x):
            score, gradient = compiled(jnp.asarray(x))
            return -float(score), -np.asarray(gradient)

        opt = minimize(
            objective,
            np.asarray(theta),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-0.1, 0.3), (2, 4)],
        )
        print(method, "optimized", opt.x, -opt.fun, opt.message)
        assert opt.success and -opt.fun > value + 0.1
        assert abs(opt.x[0] - theta[0]) > 1e-3


def measurements(model):
    theta = model.get_values()
    result, diag = model.evaluate_with_diagnostics(theta)
    assert diag.valid and diag.evidence_valid
    value_grad = jax.jit(jax.value_and_grad(model))
    value, grad = value_grad(theta)
    delta = value_grad(theta + jnp.array([0.015, -0.12]))[0] - value
    np.testing.assert_allclose(value, result.log_evidence, atol=1e-8)
    return np.array(
        [diag.scaled_prior_logdet, diag.scaled_curvature_logdet, value, delta, *grad]
    )


@pytest.mark.parametrize("method", ["graph", "mls"])
def test_scores_differences_and_gradients_converge_to_cholesky(method):
    with jax.experimental.enable_x64():
        exact = measurements(fit(method, dense=True))
        print(method, "exact", exact)
        errors = []
        for count, steps in [(4, 6), (16, 12)]:
            model = fit(
                method, slq_probe_count=count, slq_lanczos_steps=steps, slq_seed=9
            )
            error = np.abs(measurements(model) - exact)
            print(method, count, steps, "absolute errors", error)
            errors.append(error)
        assert np.all(errors[1] < errors[0] + 1e-8)
        np.testing.assert_allclose(errors[1], 0, atol=1e-6)


def test_unresolved_prior_determinant_retains_successful_reconstruction():
    with jax.experimental.enable_x64():
        # Damping below roundoff leaves the graph constant mode unresolved.
        # The data still constrain that mode in the posterior.
        model = fit("graph", damping=1e-30, slq_probe_count=16, slq_lanczos_steps=12)
        theta = model.get_values()
        result, diag = model.evaluate_with_diagnostics(theta)
        print("near singular", diag.scaled_prior_logdet, diag.scaled_curvature_logdet)
        assert diag.valid and result.solver_info.converged
        assert not diag.evidence_valid and diag.evidence_invalid_reason
        assert not np.isfinite(diag.scaled_prior_logdet)
        assert np.isfinite(diag.scaled_curvature_logdet)
        assert result.log_evidence == -1e10
        reference = model.reconstruct(theta)
        assert np.linalg.norm(reference.source_pixels) > 0
        np.testing.assert_allclose(result.source_pixels, reference.source_pixels)
        np.testing.assert_allclose(result.model_image, reference.model_image)
        value, grad = jax.jit(jax.value_and_grad(model))(theta)
        assert value == -1e10 and np.isnan(grad).all()


def test_seed_replays_partial_probes_and_full_budget_matches_zero_order():
    with jax.experimental.enable_x64():
        dense = fit(None, dense=True)
        theta = dense.get_values()
        scores = [
            fit(None, slq_seed=seed, slq_probe_count=4, slq_lanczos_steps=6)(theta)
            for seed in (7, 11, 7)
        ]
        np.testing.assert_allclose(scores[0], scores[2], atol=1e-9, rtol=0)
        assert not np.isclose(scores[0], scores[1])
        np.testing.assert_allclose(fit(None)(theta), dense(theta), atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"slq_probe_count": 0},
        {"slq_probe_count": True},
        {"slq_probe_count": 1.5},
        {"slq_probing_stride": 2},
        {"slq_lanczos_steps": 0},
        {"slq_seed": -1},
    ],
)
def test_rejects_invalid_unstructured_budgets(options):
    with pytest.raises(ValueError, match="slq_"):
        fit("graph", **options)


def test_shared_partial_probes_cancel_for_negligible_data_precision():
    with jax.experimental.enable_x64():
        model = fit("graph", slq_seed=8, slq_probe_count=3, slq_lanczos_steps=5)
        theta = model.get_values().at[1].set(np.log(1e16))
        _, diag = model.evaluate_with_diagnostics(theta)
        assert diag.valid and diag.evidence_valid
        np.testing.assert_allclose(
            diag.scaled_prior_logdet, diag.scaled_curvature_logdet, atol=1e-8, rtol=0
        )


def test_spatial_blocks_preserve_physical_score_and_gradient():
    with jax.experimental.enable_x64():
        values = []
        for preconditioner in ("jacobi", "block"):
            model = fit(
                "graph",
                preconditioner_type=preconditioner,
                block_size=5,
                slq_probe_count=4,
                slq_lanczos_steps=6,
            )
            value, grad = jax.jit(jax.value_and_grad(model))(model.get_values())
            assert value > -1e10 and np.isfinite(grad).all()
            values.append([value, *grad])
            if preconditioner == "block":
                _, diag = model.evaluate_with_diagnostics(model.get_values())
                assert diag.source_record["solver"]["block_size"] == 5
        np.testing.assert_allclose(*values, rtol=1e-7, atol=1e-8)
