"""Adaptive interpolation on sparse bridges and required PSF halo rays."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import InversionResult
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid
from TinyLensGpu.utils.lensing.unstructured import SparseWendlandMapping


@pytest.mark.parametrize("order", [0, 1])
def test_faint_bridge_expands_support_without_attenuation(order):
    with jax.experimental.enable_x64():
        nodes = jnp.array([[-2.0, 0], [-1.05, 0], [1.05, 0], [2.0, 0]])
        grid = UnstructuredGrid(nodes, jnp.ones(4))
        config = UnstructuredConfig(mls_order=order, bandwidth_scale=1)
        result = InversionResult.from_unstructured(
            None,
            jnp.zeros((1, 1)),
            jnp.array([5.0, 0.001, 0.001, 5.0]),
            None,
            grid,
            None,
            config=config,
        )
        values, valid = result.evaluate_source([-0.03, 0, 0.03, 4], 0.0)
        np.testing.assert_array_equal(valid, [True, True, True, False])
        np.testing.assert_allclose(values, [0.001] * 3 + [np.nan], atol=1e-12)


def fit(nodes, width, **options):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(nodes),
        unstructured_config=UnstructuredConfig(
            bandwidth_scale=1,
            max_neighbors=width,
            chunk_size=5,
        ),
        regularization_type="zero-order",
        log_lambda_reg=0.0,
    )
    mask = np.ones((3, 3), bool)
    mask[1, 1] = False
    mass = Shear(0.0, 0.0)
    if options.pop("dynamic", False):
        mass.gamma1.to_dynamic()
        mask[1, 1:] = [True, False]
    return PixelizedImageProbModel(
        np.ones((3, 3)),
        np.ones((3, 3)),
        options.pop("psf", np.ones((1, 1))),
        1.0,
        PhysicalModel(lens_mass=[mass], source_light=[source]),
        mask=options.pop("mask", mask),
        fixed_source_grid=UnstructuredGrid(
            np.array(nodes), np.full(len(nodes), options.pop("area", 1.0))
        ),
        nsub=options.pop("nsub", 1),
        **options,
    )


@pytest.mark.parametrize(
    "kind, extra",
    [
        ("candidate", [[1.5, 1.5]] * 4),
        ("active", [[0.1, 0.0]]),
    ],
)
def test_capacity_failure_at_initialization_and_evaluation(kind, extra):
    nodes = [[0.0, 0.0], *extra]
    model = fit(nodes, 1)
    initial = model.initial_grid_diagnostics
    _, diagnostics = model.evaluate_with_diagnostics()
    assert not diagnostics.valid and not diagnostics.evidence_valid
    assert kind + " overflow" in diagnostics.invalid_reason
    for stats in (
        initial,
        diagnostics.grid_diagnostics,
        jax.jit(model.grid_diagnostics)(),
    ):
        assert stats["candidate_overflow"] == (kind == "candidate")
        assert stats["active_overflow"] == (kind == "active")
        assert stats["uncovered_rays"] == 0
        assert stats["max_candidates"] == len(nodes)
    repaired = fit(nodes, 2)
    assert repaired.initial_grid_diagnostics["valid"]
    assert repaired.evaluate_with_diagnostics()[1].valid


def test_weak_nonzero_normalization_is_uncovered_in_both_precisions():
    for x64 in (True, False):
        with jax.experimental.enable_x64(x64):
            # Just inside the expanded support, the only raw weight is ~1e-11.
            model = fit([[1.179, 0.0]], 1)
            assert model.initial_grid_diagnostics["uncovered_rays"] == 1
            _, diagnostics = model.evaluate_with_diagnostics()
            assert not diagnostics.valid and not diagnostics.evidence_valid
            assert "insufficient coverage" in diagnostics.invalid_reason.lower()


def test_one_missing_arc_subray_invalidates_only_when_required():
    with jax.experimental.enable_x64():
        # Cover 35 of 36 rays, omitting only the outermost lower left corner.
        nodes = (np.indices((6, 6)).reshape(2, -1).T - 2.5)[1:] / 2
        options = dict(mask=np.zeros((3, 3), bool), area=0.04, nsub=2, psf=np.ones((3, 3)) / 9)
        model = fit(nodes, 8, **options)
        _, diagnostic = model.evaluate_with_diagnostics()
        assert not diagnostic.valid
        assert diagnostic.grid_diagnostics["required_rays"] == 36
        assert diagnostic.grid_diagnostics["uncovered_rays"] == 1
        suppress = np.zeros((3, 3), bool)
        suppress[0, 0] = True
        masked = fit(nodes, 8, arc_mask=suppress, **options)
        assert masked.initial_grid_diagnostics["required_rays"] == 32
        assert masked.evaluate_with_diagnostics()[1].valid
        design, _ = masked.sim_obj.design_matrix()
        np.testing.assert_allclose((design @ np.ones(35))[4], 8 / 9, atol=1e-10, rtol=0)


@pytest.mark.parametrize("order", [0, 1])
def test_moving_node_crosses_coincidence_support_and_density_envelope(order):
    from scipy.optimize import brentq

    pixels = np.array([0.2, 1.3, -0.4, 0.7])

    def geometry(x):
        return np.array([[-0.9, 0], [0.9, 0], [0, 0.92], [x, 0]])

    def kernel(q):
        return np.maximum(1 - q, 0) ** 4 * (1 + 4 * q)

    def radius(x):
        density = kernel(np.linalg.norm(geometry(x), axis=1) / 1.2).sum()
        return 1 + 0.18 * max(1 - 4 * density, 0) ** 3

    def reference(x):
        offsets = geometry(x) / radius(x)
        raw = kernel(np.linalg.norm(offsets, axis=1))
        if not order:
            return np.average(pixels, weights=raw)
        basis = np.column_stack((np.ones(4), offsets))
        rhs = basis.T * raw
        ridge = np.diag([0, 1e-7, 1e-7]) * raw.sum()
        return np.linalg.solve(rhs @ basis + ridge, rhs @ pixels)[0]

    def value(x, scale):
        nodes = jnp.asarray(geometry(0)).at[3, 0].set(x) * scale
        grid = UnstructuredGrid(nodes, jnp.ones(4) * scale**2)
        mapping = SparseWendlandMapping(
            grid, UnstructuredConfig(mls_order=order, bandwidth_scale=1)
        )
        return mapping.sample(jnp.zeros(1), jnp.zeros(1), pixels)[0][0]

    with jax.experimental.enable_x64():
        evaluate = jax.jit(jax.value_and_grad(value))
        boundary = brentq(lambda x: x - radius(x), 1, 1.18)
        for center in (0.9, 1.02, boundary, 1.2):
            for x in (center - 1e-6, center, center + 1e-6):
                actual, gradient = evaluate(x, 1.0)
                np.testing.assert_allclose(actual, reference(x), atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    evaluate(x, 100.0), (actual, gradient), atol=1e-10, rtol=0
                )
                for h in (1e-6, 5e-7):
                    fd = (reference(x + h) - reference(x - h)) / (2 * h)
                    np.testing.assert_allclose(gradient, fd, rtol=1e-5, atol=1e-8)


def test_mass_trial_can_overflow_after_a_valid_preflight():
    model = fit([[1.3, 0.0], [-0.15, 0.0]], 1, dynamic=True)
    assert model.initial_grid_diagnostics["valid"]
    check = jax.jit(model.grid_diagnostics)
    for shear, overflow in ((0.5, True), (0.0, False)):
        trial = jnp.array([shear])
        assert check(trial)["active_overflow"] == overflow
        _, diagnostic = model.evaluate_with_diagnostics(trial)
        assert diagnostic.valid != overflow
        assert diagnostic.grid_diagnostics["active_overflow"] == overflow


def test_grid_diagnostics_summarize_node_areas_and_neighbor_use_without_maps():
    model = fit([[0.0, 0.0], [0.1, 0.0], [2.0, 0.0]], 3, area=0.25)
    stats = jax.jit(model.grid_diagnostics)()
    assert all(np.ndim(value) == 0 for value in stats.values())
    assert stats["n_nodes"] == 3
    assert stats["required_rays"] == 1
    assert stats["mean_neighbors"] == stats["max_neighbors"] == 2
    assert stats["min_area"] == stats["mean_area"] == stats["max_area"] == 0.25
    assert stats["total_area"] == 0.75


def test_source_diagnostic_maps_show_support_and_area_independently_of_light():
    grid = UnstructuredGrid(
        jnp.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]]),
        jnp.array([0.5, 1.5, 1.0]),
    )
    result = InversionResult.from_unstructured(
        None,
        jnp.zeros((1, 1)),
        jnp.zeros(3),
        None,
        grid,
        None,
        config=UnstructuredConfig(bandwidth_scale=1, chunk_size=3),
    )
    x = jnp.array([0.5, 4.0, 9.0])
    y = jnp.array([[0.0], [0.1]])
    maps = jax.jit(result.grid_diagnostic_maps)(x, y)
    assert all(field.shape == (2, 3) for field in maps.values())
    np.testing.assert_array_equal(maps["coverage"], result.evaluate_source(x, y)[1])
    np.testing.assert_array_equal(maps["neighbors"][0], [2, 1, 0])
    np.testing.assert_allclose(maps["area"][0], [1, 1, np.nan])
    np.testing.assert_allclose(maps["density"][0, 1:], [1, 0])
    np.testing.assert_allclose(maps["support_radius"][0], [1, 1, 1.18])
    narrow = InversionResult.from_unstructured(
        None,
        result.model_image,
        result.source_pixels,
        None,
        grid,
        None,
        config=UnstructuredConfig(bandwidth_scale=1, max_neighbors=1),
    )
    overflow = narrow.grid_diagnostic_maps(0.5, 0.0)
    assert overflow["active_overflow"] and not overflow["candidate_overflow"]
    assert not overflow["coverage"] and np.isnan(overflow["area"])
