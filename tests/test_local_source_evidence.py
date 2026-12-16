"""Local determinant approximations for proposal-dependent source priors."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_dense_source_evidence import DATA, MASK, NOISE, model, precision
from tests.test_matrix_free_source import operator_model


ARGS = ("mixture_cdf", "metric_energy", 2, "derivative")


def test_overlap_moving_windows():
    with jax.experimental.enable_x64():
        fit = operator_model(*ARGS, evidence_logdet="overlap", evidence_block_size=1)
        fit.pcg_rtol = 1e-11
        theta = jnp.array([0.13])
        score = jax.jit(fit)
        actual = score(theta)
        dense = model(*ARGS)
        result, diag = dense.evaluate_with_diagnostics(theta)
        with ck.ActiveContext(dense):
            dense.fill_params(theta)
            design, _ = dense.sim_obj.design_matrix(source_bbox=result.source_bbox)
        d = np.asarray(diag.regularization_scale).ravel()
        prior = precision(result.source_grid, d, *ARGS[1:], 3.7)
        f = np.asarray(design) / NOISE[~MASK, None]
        posterior = prior + f.T @ f

        def ratio(ids):
            idx = np.ix_(ids, ids)
            return (
                np.linalg.slogdet(posterior[idx])[1] - np.linalg.slogdet(prior[idx])[1]
            )

        # Complete 2x2 windows minus shared strips plus shared corners.
        nodes = np.arange(16).reshape(4, 4)
        local = sum(
            sign * ratio(nodes[y : y + h, x : x + w].ravel())
            for h, w, sign in [(2, 2, 1), (1, 2, -1), (2, 1, -1), (1, 1, 1)]
            for y in range(2 - h, 3)
            for x in range(2 - w, 3)
        )
        error = 0.5 * (ratio(nodes.ravel()) - local)
        print("Overlap", actual, "dense error", error)
        np.testing.assert_allclose(
            actual, result.log_evidence + error, atol=1e-8, rtol=0
        )


@pytest.mark.parametrize("order,preconditioner", [(2, "block"), (0, "gmg")])
def test_ragged_block_score(order, preconditioner):
    from scipy.signal import convolve2d
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        args = "mixture_cdf", "metric_energy", order, "derivative"
        fit = model(
            *args,
            backend=PixelizedImageProbModelOperator,
            solver_type="pcg",
            evidence_logdet="block",
            block_size=3,
            preconditioner_type=preconditioner,
        )
        fit.pcg_rtol = 1e-11
        theta = jnp.array([0.13])
        actual = jax.jit(fit)(theta)
        result, diag = model(*args).evaluate_with_diagnostics(theta)
        d = np.asarray(diag.regularization_scale).ravel()
        q = precision(result.source_grid, d, *args[1:], 1.0) / np.outer(d, d)
        # Native rays, diagonal of the PSF Gram, no subpixel averaging.
        sim = fit.sim_obj
        with ck.ActiveContext(fit):
            fit.fill_params(theta)
            bx, by = fit.phys_model.deflection(
                x=sim.sim_config.xgrid.ravel(), y=sim.sim_config.ygrid.ravel()
            )
        w, idx, valid = result.source_grid.stencil(bx, by)
        f = np.zeros((36, 16))
        np.add.at(f, (np.arange(36)[:, None], idx), w * valid[:, None])
        f /= d
        weights = convolve2d(
            (~MASK) / NOISE**2, np.asarray(sim.psf_kernel) ** 2, mode="same"
        )
        weights[MASK] = 0
        curvature = 3.7 * q + f.T @ (weights.ravel()[:, None] * f)
        prior_ld = 16 * np.log(3.7)
        post_ld = 0.0
        nodes = np.arange(16).reshape(4, 4)
        for y in (0, 3):
            for x in (0, 3):
                ids = nodes[y : y + 3, x : x + 3].ravel()
                sel = np.ix_(ids, ids)

                def logdet(a, floor):
                    jitter = 1e-6 * max(np.mean(a.diagonal()), floor)
                    return np.linalg.slogdet(a + jitter * np.eye(len(ids)))[1]

                prior_ld += (
                    np.linalg.slogdet(q[sel])[1] if order == 0 else logdet(q[sel], 1)
                )
                post_ld += logdet(curvature[sel], 1e-8)
        error = 0.5 * (
            diag.scaled_curvature_logdet - diag.scaled_prior_logdet - post_ld + prior_ld
        )
        _, local = fit.evaluate_with_diagnostics(theta)
        np.testing.assert_allclose(
            local.scaled_prior_logdet, prior_ld, atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(
            local.scaled_curvature_logdet, post_ld, atol=1e-9, rtol=0
        )
        print("Block", actual, "dense error", error, prior_ld, post_ld)
        np.testing.assert_allclose(
            actual, result.log_evidence + error, atol=1e-8, rtol=0
        )


@pytest.mark.parametrize("fixed", [False, True])
def test_colored_halo_uses_computational_coordinates(fixed):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        n = 11
        args = "mixture_cdf", "metric_energy", 0, "node"
        # The larger observation exercises compact fixed-geometry assembly.
        size = 4 if fixed else 1
        image = np.tile(DATA, (size, size))
        noise = np.tile(NOISE, (size, size))
        mask = np.zeros_like(image, dtype=bool) if fixed else MASK

        def observation(backend, **kwargs):
            def build(**params):
                params.update(
                    image_data=image,
                    noise_map=noise,
                    mask=mask,
                    adapt_image=image + 0.5,
                )
                return backend(**params)

            return model(
                *args, n=n, gamma=0.13 if fixed else None, backend=build, **kwargs
            )

        fit = observation(
            PixelizedImageProbModelOperator,
            solver_type="pcg",
            preconditioner_type="jacobi",
            evidence_logdet="overlap",
            evidence_block_size=1,
        )
        fit.pcg_rtol = 1e-11
        theta = () if fixed else (jnp.array([0.13]),)
        actual = jax.jit(fit)(*theta)
        dense = observation(PixelizedImageProbModel)
        result, diag = dense.evaluate_with_diagnostics(*theta)
        grid = result.source_grid
        with ck.ActiveContext(dense):
            if not fixed:
                dense.fill_params(*theta)
            design, _ = dense.sim_obj.design_matrix(source_bbox=result.source_bbox)
            bx, by = dense.phys_model.deflection(
                x=fit.sim_obj.image_x_active,
                y=fit.sim_obj.image_y_active,
            )
        ux = np.clip(np.asarray(grid.x_map.forward(bx)), 0, 1) * (n - 1)
        uy = np.clip(np.asarray(grid.y_map.forward(by)), 0, 1) * (n - 1)

        def widths(axis):
            h = np.diff(axis)
            return (np.pad(h, (1, 0)) + np.pad(h, (0, 1))) / (2 * h.sum())

        d = np.asarray(diag.regularization_scale).ravel()
        prior = 3.7 * d**2 * np.kron(widths(grid.y_axis), widths(grid.x_axis))
        # Radius 2, stride 8. Sum aliased columns before tapering each window.
        f = np.asarray(design) / noise[~mask, None]
        colors = np.zeros((8, 8, len(f)))
        for i, column in enumerate(f.T):
            colors[(i // n) % 8, (i % n) % 8] += column

        def taper(u, start):
            distance = np.maximum(start - u, u - start - 1)
            return np.cos(np.pi / 2 * np.clip((distance - 1.1) / 0.9, 0, 1)) ** 2

        ratio = 0.0
        for y in range(n - 1):
            for x in range(n - 1):
                rows = np.array([y, y, y + 1, y + 1])
                cols = np.array([x, x + 1, x, x + 1])
                window = colors[rows % 8, cols % 8] * taper(ux, x) * taper(uy, y)
                p = np.diag(prior[rows * n + cols])
                a = p + window @ window.T
                for ids, sign in [
                    ([0, 1, 2, 3], 1),
                    ([0, 1], -bool(y)),
                    ([0, 2], -bool(x)),
                    ([0], bool(x and y)),
                ]:
                    sel = np.ix_(ids, ids)
                    ratio += sign * (
                        np.linalg.slogdet(a[sel])[1] - np.linalg.slogdet(p[sel])[1]
                    )
        error = 0.5 * (diag.scaled_curvature_logdet - diag.scaled_prior_logdet - ratio)
        print("Colored", actual, "dense error", error)
        np.testing.assert_allclose(
            actual, result.log_evidence + error, atol=1e-7, rtol=0
        )


@pytest.mark.parametrize("method", ["overlap", "block"])
def test_moving_score_and_gradient(method):
    from TinyLensGpu.Inference import ParamU

    with jax.experimental.enable_x64():
        rho = ParamU("adaptive_reg_rho", 2.3, limits=[0.0, 10.0])
        rho.to_dynamic()
        args = "mixture_cdf", "metric_energy", 1, "derivative"
        options = dict(evidence_logdet=method, evidence_block_size=1, block_size=2)
        fit = operator_model(*args, rho=rho, **options)
        fit.pcg_rtol = 1e-11
        score = jax.jit(fit)
        theta = jnp.array([0.13, 2.3])
        score(theta).block_until_ready()
        for gamma, weight in [(0.16, 2.3), (0.16, 4.0)]:
            cold = operator_model(*args, gamma=gamma, rho=weight, **options)
            cold.pcg_rtol = 1e-11
            np.testing.assert_allclose(
                score(jnp.array([gamma, weight])), cold(), atol=1e-8, rtol=0
            )
        gradient = jax.jit(jax.grad(fit))(theta)
        h = 1e-5
        fd = jnp.array(
            [(score(theta + v) - score(theta - v)) / (2 * h) for v in h * jnp.eye(2)]
        )
        print(method, "gradient", gradient, "error", gradient - fd)
        np.testing.assert_allclose(gradient, fd, rtol=2e-5, atol=1e-6)
        with pytest.raises(ValueError, match="second-order SLQ"):
            fit.evaluate(theta, evidence_floor=-1e6)


def test_second_order_floor():
    with jax.experimental.enable_x64():
        fit = operator_model(*ARGS, evidence_logdet="slq", slq_seed=42)
        fit.pcg_rtol = 1e-11
        theta = jnp.array([0.13])
        reference = model(*ARGS).evaluate(theta).log_evidence

        def evaluate(t, floor):
            result = fit.evaluate(t, evidence_floor=floor)
            return result.log_evidence, result.solver_info.n_iter

        run = jax.jit(jax.value_and_grad(evaluate, has_aux=True))
        (score, iters), grad = run(theta, reference - 1)
        expected = jax.jit(jax.value_and_grad(fit))(theta)
        np.testing.assert_allclose(score, reference, atol=1e-8, rtol=0)
        np.testing.assert_allclose(score, expected[0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(grad, expected[1], atol=1e-8, rtol=0)
        print("Floor", score, "dense error", score - reference, grad, iters)
        for floor, coarse in [(1e4, True), (-30.0, False)]:
            (score, iters), grad = run(theta, jnp.asarray(floor))
            assert score == -1e10
            assert bool(iters == 0) == coarse
            np.testing.assert_array_equal(grad, 0)


def test_fixed_single_window_reuses_geometry_across_brightness_changes():
    from TinyLensGpu.Inference import ParamU

    with jax.experimental.enable_x64():
        grid = model(*ARGS, gamma=0.1).evaluate().source_grid
        options = dict(
            gamma=0.13, fixed_source_grid=grid, interpolation="cubic_hermite"
        )
        rho = ParamU("adaptive_reg_rho", 2.3, limits=[0.0, 10.0])
        rho.to_dynamic()
        fit = operator_model(
            *ARGS, **options, rho=rho, evidence_logdet="overlap", evidence_block_size=2
        )
        fit.pcg_rtol = 1e-11
        weights = [0.2, 4.0, 0.2]
        actual = jax.jit(jax.vmap(fit))(jnp.asarray(weights)[:, None])
        expected = [
            model(*ARGS, **options, rho=w).evaluate().log_evidence for w in weights
        ]
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


def test_mixed_float32_floor_preserves_surviving_scores():
    with jax.experimental.disable_x64():
        fit = operator_model(*ARGS, evidence_logdet="slq", slq_seed=42)
        theta = jnp.array([[0.13], [0.16], [0.10]])
        floors = jnp.array([-1e4, 1e4, -1e4])
        scores = jax.jit(jax.vmap(lambda t, f: fit(t, evidence_floor=f)))(theta, floors)
        reference = jax.jit(jax.vmap(fit))(theta)
        assert scores[1] == -1e10
        assert jnp.all(reference > -1e9)
        print("Mixed float32", scores, reference)
        np.testing.assert_allclose(scores[::2], reference[::2], atol=2e-3, rtol=0)
