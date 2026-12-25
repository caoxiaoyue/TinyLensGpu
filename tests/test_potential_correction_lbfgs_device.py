"""Independent checks of the device L-BFGS recursion and dense imaging metric."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import PotentialCorrectionRenderer, SimulatorConfig
from TinyLensGpu.ObservationModel import LBFGSPotentialCorrection
from TinyLensGpu.ObservationModel.LensImage import _potential_lbfgs_response as imaging
from TinyLensGpu.ObservationModel.LensImage import _potential_lbfgs_solver as solver
from TinyLensGpu.ObservationModel.LensImage._potential_lbfgs_response import (
    _fixed_cdf,
    _gram,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds, MixtureCDFConfig


@pytest.mark.parametrize("size, spacing, more_data", [(4, 0.1, False), (12, 0.4, True)])
def test_auto_selects_joint_factor_only_on_gpu_with_enough_data(
    size, spacing, more_data
):
    with jax.experimental.enable_x64():
        renderer = PotentialCorrectionRenderer(
            PhysicalModel(
                lens_mass=[Shear(0.01, 0.02)], source_light=[], lens_light=[]
            ),
            SimulatorConfig(0.1, size, np.ones((1, 1))),
            3,
            (-0.2, 0.2, -0.2, 0.2),
            potential_spacing=spacing,
            dtype="float64",
            source_interpolation="cubic_hermite",
        )
        image = np.ones((size, size))
        args = renderer, image, image, np.ones(renderer.n_source)
        auto = LBFGSPotentialCorrection(*args, dense_solver="auto")
        assert (auto.n_joint <= renderer.n_active) == more_data
        use_jax = more_data and jax.default_backend() == "gpu"
        assert auto.dense_solver == ("jax" if use_jax else "scipy")
        assert LBFGSPotentialCorrection(*args).dense_solver == "scipy"


def _two_loop(pairs, gradient):
    """Ordinary chronological L-BFGS recursion with unnormalized pairs."""
    alpha = []
    q = gradient.copy()
    for step, change in reversed(pairs):
        alpha.append((step @ q) / (step @ change))
        q -= alpha[-1] * change
    step, change = pairs[-1]
    result = q * ((step @ change) / (change @ change))
    for step, change in pairs:
        beta = (change @ result) / (step @ change)
        result += step * (alpha.pop() - beta)
    return -result


def test_compact_recursion_matches_two_loop_after_evictions():
    rng = np.random.default_rng(11)
    gradient = rng.normal(size=13)
    matrix = rng.normal(size=(13, 13))
    positive = matrix.T @ matrix + 0.3 * np.eye(13)
    with jax.experimental.enable_x64():
        history = solver._empty_history(jnp.array(gradient), 5)
        np.testing.assert_array_equal(solver._direction(history, gradient), -gradient)
        pairs = []
        for _ in range(17):
            step = rng.normal(size=13)
            change = positive @ step
            pairs.append((step, change))
            history = solver._append(history, jnp.array(step), jnp.array(change))
            np.testing.assert_allclose(
                solver._direction(history, gradient),
                _two_loop(pairs[-5:], gradient),
                rtol=2e-12,
                atol=2e-12,
            )
            np.testing.assert_allclose(
                solver._direction(history.recent(2), gradient),
                _two_loop(pairs[-2:], gradient),
                rtol=2e-12,
                atol=2e-12,
            )


def _minimize(fun, x, **options):
    defaults = {
        "maxiter": 60,
        "maxfun": 100,
        "maxls": 12,
        "maxcor": 5,
        "ftol": 1e-15,
        "gtol": 1e-8,
    }
    with jax.experimental.enable_x64():
        return solver.minimize(
            jax.value_and_grad(fun),
            jnp.array(x, dtype=jnp.float64),
            **{**defaults, **options},
        )


def test_device_stopping_and_failed_search_retain_last_accepted_point():
    target = np.array([0.125, -3.0])

    def quadratic(x):
        return jnp.sum(jnp.array([0.5, 8.0]) * (x - target) ** 2)

    point, nit, calls, status = _minimize(quadratic, target)
    assert (nit, calls, status) == (0, 1, 0)
    point, nit, calls, status = _minimize(quadratic, [10, 0])
    assert status == 0 and 0 < nit < calls
    np.testing.assert_allclose(point.x, target, atol=1e-8)
    point, nit, calls, status = _minimize(quadratic, [10, 0], maxiter=1)
    assert status == 1 and nit == 1 and calls >= 2
    point, nit, calls, status = _minimize(quadratic, [10, 0], maxfun=2)
    assert status != 0 and calls == 2
    # Convergence on the exact iteration or evaluation limit still succeeds.
    def unit_quadratic(x):
        return 0.5 * jnp.sum((x - 1.0) ** 2)

    point, nit, calls, status = _minimize(unit_quadratic, [0.0], maxiter=1)
    assert (nit, calls, status) == (1, 2, 0)
    np.testing.assert_allclose(point.x, [1.0], atol=1e-12)
    point, nit, calls, status = _minimize(unit_quadratic, [0.0], maxfun=2)
    assert (nit, calls, status) == (1, 2, 0)
    np.testing.assert_allclose(point.x, [1.0], atol=1e-12)
    # A linear objective never satisfies the strong Wolfe curvature test.
    point, nit, calls, status = _minimize(lambda x: x.sum(), [1, 2], maxls=3)
    assert status == 2 and calls == 4 and nit == 0
    np.testing.assert_array_equal(point.x, [1, 2])
    point, nit, calls, status = _minimize(lambda x: jnp.log(x[0]), [-1])
    assert status != 0 and nit == 0 and calls == 1


def test_device_trajectory_matches_scipy_on_curved_valley():
    """Include extrapolation, bracketing and eviction of old history pairs."""
    from scipy.optimize import minimize, rosen, rosen_der

    def valley(x):
        return jnp.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

    start = np.array([-1.2, 1.0] * 5)
    options = {"maxiter": 33, "maxcor": 30, "maxls": 80, "ftol": 1e-15, "gtol": 1e-8}
    reference = minimize(
        rosen, start, method="L-BFGS-B", jac=rosen_der, options=options
    )
    point, nit, calls, status = _minimize(
        valley,
        start,
        **{**options, "maxcor": 96},
        initial_maxcor=30,
        history_growth_threshold=1e-8,
    )
    assert status == 1 and nit == reference.nit and calls == reference.nfev
    np.testing.assert_allclose(point.x, reference.x, atol=2e-7, rtol=0)
    np.testing.assert_allclose(point.value, reference.fun, atol=2e-7, rtol=0)


def test_history_growth_changes_directions_without_qualifying_the_fit():
    def loss(x):
        return jnp.sum(jnp.arange(1, 12) ** 2 * x**2)

    start = np.ones(11)
    endpoints = []
    for threshold, active in [(0.0, 2), (1e4, 7)]:
        expected, *_ = _minimize(loss, start, maxiter=9, maxcor=active)
        point, nit, _, status = _minimize(
            loss,
            start,
            maxiter=9,
            maxcor=7,
            initial_maxcor=2,
            history_growth_threshold=threshold,
        )
        assert status == 1 and nit == 9
        np.testing.assert_allclose(point.x, expected.x, atol=1e-11, rtol=1e-10)
        endpoints.append(point.x)
    assert np.linalg.norm(endpoints[0] - endpoints[1]) > 1e-4


def test_roundoff_stop_needs_a_small_full_step_and_curvature():
    with jax.experimental.enable_x64():
        x = jnp.zeros(1, jnp.float64)
        start = solver._Point(x, jnp.asarray(1.0), jnp.full_like(x, 2e-8))

        def search(direction, gradient):
            def rounded(trial):
                return solver._Point(
                    trial, start.value + jnp.finfo(x.dtype).eps, gradient
                )

            return solver._line_search(rounded, start, direction, False, 3, 1e-15)

        result = search(-start.gradient, x)
        assert result.at_tolerance and not result.accepted
        # A large projected decrease or unchanged slope must not be
        # mistaken for convergence even if every loss rounds to a tie.
        assert not search(-jnp.ones_like(x), x).at_tolerance
        assert not search(-start.gradient, start.gradient).at_tolerance


def _grid():
    seed = jnp.array([-0.112, -0.03, 0.0, 0.16])
    return MixtureCDFConfig(kernels_per_axis=9).grid(
        5,
        (-0.25, 0.25, -0.25, 0.25),
        seed,
        -seed,
        jnp.array([0.15, 0.4, 6.0, 2.0]),
    )


def test_frozen_cdf_values_and_derivatives_include_edges_and_continuation():
    with jax.experimental.enable_x64():
        axis = _grid().x_map
        x = jnp.linspace(-0.5, 0.5, 16385)
        table = _fixed_cdf(axis)
        assert table != axis.forward
        tangent = jnp.ones_like(x)
        value, derivative = jax.jvp(table, (x,), (tangent,))
        actual, slope = jax.jvp(axis.forward, (x,), (tangent,))
        np.testing.assert_allclose(value, actual, atol=2e-15, rtol=1e-14)
        np.testing.assert_allclose(derivative, slope, atol=1e-13, rtol=2e-14)
        # A table for an arbitrarily narrow kernel would not fit the bound.
        narrow = axis._replace(width=1e-7)
        assert _fixed_cdf(narrow) == narrow.forward
        broad = axis._replace(width=1e4)
        assert _fixed_cdf(broad) == broad.forward


@pytest.mark.parametrize("nonzeros", [3, 48, 57])
def test_full_gram_for_sparse_exact_capacity_and_overflow(nonzeros):
    rng = np.random.default_rng(407)
    x = np.zeros((60, 29))
    x[:nonzeros] = rng.normal(size=(nonzeros, 29))
    response = rng.normal(size=(19, 29))
    with jax.experimental.enable_x64(), jax.default_matmul_precision("highest"):
        actual = jax.jit(_gram)(jnp.array(x), jnp.array(response.T @ response))
    design = response @ x.T
    np.testing.assert_allclose(actual, design.T @ design, atol=2e-11, rtol=1e-12)


@pytest.mark.integration
@pytest.mark.slow
def test_masked_subpixel_gram_and_objective_match_autodiff_with_asymmetric_psf(
    monkeypatch,
):
    rng = np.random.default_rng(16)
    mask = np.zeros((7, 7), dtype=bool)
    mask[2:5, 2] = True
    arc = mask.copy()
    arc[0, :] = True
    arc[4:, 4:] = True
    kernel = np.array([[1, 2, 0, 1], [3, 4, 2, 1]]) / 14
    with jax.experimental.enable_x64(), jax.default_matmul_precision("highest"):
        renderer = PotentialCorrectionRenderer(
            PhysicalModel(
                lens_mass=[Shear(0.02, 0.01)], source_light=[], lens_light=[]
            ),
            SimulatorConfig(0.1, 7, kernel, nsub=2, mask=mask, arc_mask=arc),
            5,
            MixtureCDFBounds(_grid()),
            source_interpolation="cubic_hermite",
            potential_spacing=0.14,
        )
        p = LBFGSPotentialCorrection(
            renderer,
            rng.normal(size=mask.shape),
            rng.uniform(0.1, 0.5, size=mask.shape),
            rng.normal(size=renderer.n_source),
            dense_solver="jax",
        )
        dense = p._dense_backend
        dense.prepare_reference()
        values = p.initial_values + rng.normal(scale=1.5e-3, size=p.n_joint)
        weights = jnp.array([0.7, 1.3, 22.0])
        objective, gradient = jax.jit(jax.value_and_grad(p._objective))(values, weights)
        (endpoint, (fields, _)), endpoint_grad = p._evaluate_endpoint(values, weights)
        np.testing.assert_allclose(endpoint, objective, rtol=1e-12)
        np.testing.assert_allclose(endpoint_grad, gradient, atol=2e-10, rtol=1e-11)
        np.testing.assert_allclose(
            fields[1], p._forward(values), atol=1e-13, rtol=1e-12
        )

        def compressed(x):
            return p._image_objective(x, weights, dense.response.forward(x))

        current, grad = jax.jit(jax.value_and_grad(compressed))(values)
        np.testing.assert_allclose(current, objective, rtol=1e-12)
        np.testing.assert_allclose(grad, gradient, atol=2e-10, rtol=1e-11)
        # Force the large-image path on the same tiny cutout. Both
        # implementations must include the same asymmetric crop.
        monkeypatch.setattr(imaging, "_MAX_METRIC_BYTES", 0)
        fallback = imaging._Response(p)
        np.testing.assert_allclose(
            fallback.forward(values), p._forward(values), atol=1e-13, rtol=1e-12
        )
        jacobian = jax.jit(jax.jacrev(p._forward))
        native = dense.response.current(values)
        for location, gram in (
            (p.initial_values, dense.reference.gram),
            (values, dense.response.gram(native)),
            (values, fallback.gram(native)),
        ):
            weighted = np.asarray(jacobian(location) / p.noise_active[:, None])
            np.testing.assert_allclose(
                gram, weighted.T @ weighted, atol=2e-9, rtol=1e-11
            )
