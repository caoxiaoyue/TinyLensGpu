"""Independent checks of bounded scattered interpolation and its transpose."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid
from TinyLensGpu.utils.lensing.unstructured import SparseWendlandMapping


def full_matrix(nodes, rays, radius, order):
    delta = (nodes[None] - rays[:, None]) / radius
    r = np.linalg.norm(delta, axis=-1)
    kernel = np.maximum(1 - r, 0) ** 4 * (4 * r + 1)
    weights = kernel / kernel.sum(axis=1, keepdims=True)
    if not order:
        return weights
    basis = np.concatenate((np.ones_like(weights[..., None]), delta), axis=-1)
    rhs = (weights[..., None] * basis).transpose(0, 2, 1)
    return np.linalg.solve(rhs @ basis + np.diag([0, 1e-7, 1e-7]), rhs)[:, 0]


@pytest.mark.parametrize("order", [0, 1])
def test_local_mapping_across_bin_crossings_and_coincidences(order):
    with jax.experimental.enable_x64():
        nodes = np.indices((10, 10)).reshape(2, -1).T * 0.5 - 2
        nodes[0] = nodes[44]
        rays = np.array([[x, y] for x in (-1e-8, 0, 1e-8, 1) for y in (-1, 0, 0.2)])
        grid = UnstructuredGrid(jnp.asarray(nodes), jnp.ones(len(nodes)))
        for width, chunk in [(16, 5), (32, 9)]:
            config = UnstructuredConfig(
                mls_order=order,
                bandwidth_scale=1,
                max_neighbors=width,
                chunk_size=chunk,
            )
            mapping = SparseWendlandMapping(grid, config)
            weights, indices, valid = mapping.stencil(*rays.T, interpolation=None)
            assert valid.all() and weights.shape == indices.shape == (len(rays), width)
            matrix = np.zeros((len(rays), len(nodes)))
            np.add.at(matrix, (np.arange(len(rays))[:, None], indices), weights)
            np.testing.assert_allclose(
                matrix, full_matrix(nodes, rays, 1, order), atol=1e-10, rtol=1e-10
            )


DATA = np.arange(16).reshape(4, 4) / 10
NOISE = 0.2 + DATA / 10
PSF = np.array([[0, 1, 0], [2, 5, 0], [0, 1, 1]]) / 10
MASK = DATA == 0.5
ANCHORS = (np.indices((9, 9)).reshape(2, -1).T - 4) * 0.3


def fit(order, width, dynamic=False, **geometry):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    mass = Shear(0.1, 0.05)
    if dynamic:
        mass.gamma1.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(ANCHORS),
        unstructured_config=UnstructuredConfig(
            mls_order=order, max_neighbors=width, chunk_size=13, reg_bandwidth_scale=3
        ),
        regularization_type="zero-order",
        log_lambda_reg=np.log(2.5),
    )
    return PixelizedImageProbModel(
        DATA,
        NOISE,
        PSF,
        0.4,
        PhysicalModel(lens_mass=[mass], source_light=[source]),
        mask=MASK,
        nsub=2,
        **geometry,
    )


@pytest.mark.parametrize("order", [0, 1])
def test_render_and_adjoint_with_psf_halo_and_nonuniform_noise(order):
    from TinyLensGpu.ForwardSimulation.LensImage._pixelized_psf import (
        render_source,
        render_source_adjoint,
    )

    with jax.experimental.enable_x64():
        sim = fit(order, 24, image_plane_anchors=ANCHORS).sim_obj
        response = sim.psf_response
        weights, indices, _ = sim.source_stencil()
        assert weights.shape == (64, 24)
        rng = np.random.default_rng(47)
        source = jnp.asarray(rng.normal(size=len(ANCHORS)))
        data = jnp.asarray(rng.normal(size=response.n_fit))
        args = weights, indices, response.render_parents, response.nsub
        rendered = render_source(source, *args, response.n_render)
        projected = response.forward(rendered) / NOISE[~MASK]
        transpose = render_source_adjoint(
            response.adjoint(data / NOISE[~MASK]), *args, len(source)
        )
        np.testing.assert_allclose(
            data @ projected, source @ transpose, atol=1e-10, rtol=1e-10
        )


def test_large_grid_and_rays_fit_local_storage_in_forward_and_reverse():
    config = UnstructuredConfig(
        max_neighbors=24, max_reg_neighbors=24, chunk_size=128, reg_bandwidth_scale=3
    )

    def render(nodes, rays):
        grid = UnstructuredGrid(nodes).with_areas(config)
        mapping = SparseWendlandMapping(grid, config)
        weights, ids, _ = mapping.stencil(*rays.T, interpolation=None)
        return (weights * nodes[ids, 0]).mean(axis=0).sum()

    nodes = jnp.asarray(np.indices((100, 100)).reshape(2, -1).T, jnp.float32)
    rays = jnp.tile(nodes + 0.1, (7, 1))
    for fn in (render, jax.value_and_grad(render)):
        compiled = jax.jit(fn).lower(nodes, rays).compile()
        stats = compiled.memory_analysis()
        # One FP32 node-pair array alone would need 400 MB, rays by nodes 2.8 GB.
        if stats is not None:
            print("Compiled temporary bytes", stats.temp_size_in_bytes)
            assert stats.temp_size_in_bytes < 200_000_000
        for array in jax.tree_util.tree_leaves(compiled(nodes, rays)):
            assert np.isfinite(array).all()


def explicit_fit(shear, order, frozen):
    from scipy.signal import convolve2d

    def trace(points, gamma):
        return points @ np.array([[1 - gamma, -0.05], [-0.05, 1 + gamma]])

    nodes = trace(ANCHORS, 0.1 if frozen else shear)
    radius = 3 * np.linalg.norm(nodes - nodes.mean(axis=0)) / len(nodes)
    r = np.linalg.norm(nodes[:, None] - nodes, axis=-1) / radius
    density = (np.maximum(1 - r, 0) ** 4 * (4 * r + 1)).sum(axis=1)
    areas = np.pi * radius**2 / (7 * density)
    rays = (np.indices((8, 8))[::-1].reshape(2, -1).T - 3.5) / 5
    mapping = full_matrix(nodes, trace(rays, shear), 3 * np.sqrt(areas.mean()), order)
    native = mapping.reshape(4, 2, 4, 2, -1).mean(axis=(1, 3))
    native[MASK] = 0
    blurred = np.stack(
        [convolve2d(col, PSF, "same") for col in np.moveaxis(native, -1, 0)], -1
    )
    response = blurred[~MASK] / NOISE[~MASK, None]
    data = DATA[~MASK] / NOISE[~MASK]
    prior = np.diag(2.5 * areas / areas.sum())
    curvature = response.T @ response + prior
    pixels = np.linalg.solve(curvature, response.T @ data)
    objective = np.linalg.norm(response @ pixels - data) ** 2 + pixels @ prior @ pixels
    logdet = np.linalg.slogdet(curvature)[1] - np.linalg.slogdet(prior)[1]
    evidence = -0.5 * (objective + logdet + np.log(2 * np.pi * NOISE[~MASK] ** 2).sum())
    return np.where(MASK, 0, blurred @ pixels), evidence, nodes


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("frozen", [False, True])
def test_fitted_image_and_mass_gradient_match_exhaustive_fit(order, frozen):
    with jax.experimental.enable_x64():
        image, value, nodes = explicit_fit(0.1, order, frozen)
        geometry = (
            dict(fixed_source_grid=UnstructuredGrid(nodes))
            if frozen
            else dict(image_plane_anchors=ANCHORS)
        )
        theta = jnp.array([0.1])
        gradients = []
        for width in (24, 48):
            model = fit(order, width, dynamic=True, **geometry)
            result = jax.jit(model.evaluate)(theta)
            np.testing.assert_allclose(
                result.model_image, image, atol=1e-10, rtol=1e-10
            )
            score, grad = jax.jit(jax.value_and_grad(model))(theta)
            np.testing.assert_allclose(score, value, atol=1e-10, rtol=1e-10)
            gradients.append(grad[0])
        np.testing.assert_allclose(*gradients, atol=1e-10, rtol=1e-10)
        for h in (1e-5, 5e-6):
            plus, minus = (
                explicit_fit(0.1 + step, order, frozen)[1] for step in (h, -h)
            )
            np.testing.assert_allclose(
                gradients[0], (plus - minus) / (2 * h), rtol=1e-5, atol=1e-8
            )


@pytest.mark.parametrize("extra", [[[0, 0]], [[1.5, 1.5]] * 4])
def test_overflow_invalidates_instead_of_renormalizing_a_subset(extra):
    # At width one either two active nodes or five candidates exceed capacity.
    nodes = jnp.array([[0.0, 0.0], *extra])
    grid = UnstructuredGrid(nodes, jnp.ones(len(nodes)))
    for width in (1, 2):
        mapping = SparseWendlandMapping(
            grid, UnstructuredConfig(max_neighbors=width, bandwidth_scale=1)
        )
        weights, _, valid = mapping.stencil(*nodes[:1].T, interpolation=None)
        assert bool(valid[0]) == (width == 2)
        if width == 1:
            assert jnp.isnan(weights).all()
        else:
            np.testing.assert_allclose(weights.sum(), 1)


def test_runtime_overflow_is_not_reported_as_a_gap_in_coverage():
    with jax.experimental.enable_x64():
        model = fit(0, 2, image_plane_anchors=ANCHORS)
        _, diagnostics = model.evaluate_with_diagnostics()
        assert not diagnostics.valid and not diagnostics.evidence_valid
        assert "overflow" in diagnostics.invalid_reason.lower()


def test_result_queries_respect_stored_capacity_on_a_partial_chunk():
    from TinyLensGpu.ObservationModel import InversionResult

    grid = UnstructuredGrid(
        jnp.array([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]]), jnp.ones(3)
    )
    result = InversionResult.from_unstructured(
        None,
        jnp.zeros((2, 2)),
        jnp.array([1.0, 2.0, 3.0]),
        None,
        grid,
        None,
        config=UnstructuredConfig(max_neighbors=1, chunk_size=2, bandwidth_scale=1),
    )
    values, valid = result.evaluate_source([5, 0, 5], 0)
    np.testing.assert_array_equal(valid, [True, False, True])
    np.testing.assert_allclose(values, [3, np.nan, 3])


@pytest.mark.parametrize("order", [0, 1])
def test_bin_crossing_derivative_matches_full_node_differences(order):
    with jax.experimental.enable_x64():
        grid = UnstructuredGrid(jnp.asarray(ANCHORS), jnp.full(len(ANCHORS), 0.04))
        mapping = SparseWendlandMapping(
            grid, UnstructuredConfig(mls_order=order, max_neighbors=24)
        )
        pixels = np.random.default_rng(23).normal(size=len(ANCHORS))

        def sample(x):
            return mapping.sample(jnp.array([x]), jnp.array([0.0]), pixels)[0][0]

        derivative = jax.jit(jax.grad(sample))
        for x in (-1e-7, 0.0, 1e-7):
            h = 1e-6
            rays = np.array([[x + h, 0], [x - h, 0]])
            plus, minus = full_matrix(ANCHORS, rays, 0.6, order) @ pixels
            np.testing.assert_allclose(
                derivative(x), (plus - minus) / (2 * h), rtol=1e-6, atol=1e-8
            )


def test_kde_capacity_is_independent_of_render_capacity():
    grid = UnstructuredGrid(jnp.asarray(ANCHORS))
    too_small = UnstructuredConfig(max_reg_neighbors=1, reg_bandwidth_scale=3)
    sufficient = UnstructuredConfig(
        max_neighbors=1, max_reg_neighbors=24, reg_bandwidth_scale=3
    )
    assert not grid.with_areas(too_small).valid
    assert grid.with_areas(sufficient).valid
