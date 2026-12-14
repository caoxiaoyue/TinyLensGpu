"""Physical quadrature and the scattered zero-order prior."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.inversion.metric_energy import area_precision_diagonal
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def half_square(side, start):
    cells = np.indices((side // 2, side)).reshape(2, -1).T
    return (cells + 0.5) / side + [start, 0]


def test_refining_one_half_preserves_physical_area_and_linear_field_energy():
    nodes = np.vstack([half_square(32, 0), half_square(64, 0.5)])
    grid = UnstructuredGrid(jnp.asarray(nodes)).with_areas(
        UnstructuredConfig(max_neighbors=1)
    )
    assert grid.valid
    wider = UnstructuredGrid(grid.nodes).with_areas(
        UnstructuredConfig(max_neighbors=128, max_reg_neighbors=96, chunk_size=99)
    )
    np.testing.assert_allclose(grid.areas, wider.areas, rtol=1e-6)
    assert grid.areas.sum() == pytest.approx(1, abs=0.03)
    # Integral of x² on the unit square, despite 4:1 sampling density.
    assert grid.areas @ nodes[:, 0] ** 2 / grid.areas.sum() == pytest.approx(
        1 / 3, abs=0.015
    )


def test_scattered_precision_on_disconnected_nodes_under_dilation():
    from scipy.integrate import quad

    nodes = np.array([[0, 0], [0, 0], [0.1, 0.3], [1, 0], [5, 1], [5, 2.0]])
    values = np.array([2.0, -3, 1, 4, 0, 5])
    # Independent radial integration and exhaustive counts, including self.
    h = 1.5 * np.sqrt(np.var(nodes, axis=0).sum() / len(nodes))

    def phi(r):
        return max(1 - r / h, 0) ** 4 * (1 + 4 * r / h)

    mass = quad(lambda r: 2 * np.pi * r * phi(r), 0, h)[0]
    expected = np.array(
        [mass / sum(phi(np.linalg.norm(x - y)) for y in nodes) for x in nodes]
    )
    reference = np.diag(2.5 * expected / expected.sum())
    with jax.experimental.enable_x64():
        for k in (1.0, 0.003, 71.0):
            config = UnstructuredConfig(reg_bandwidth_scale=1.5, chunk_size=4)
            grid = UnstructuredGrid(jnp.asarray(k * nodes)).with_areas(config)
            np.testing.assert_allclose(grid.areas, k**2 * expected, rtol=1e-10)
            diagonal = 2.5 * area_precision_diagonal(grid.areas)
            assert np.all(diagonal > 0)
            np.testing.assert_allclose(diagonal, reference.diagonal(), rtol=1e-9)
            np.testing.assert_allclose(
                diagonal * values, reference @ values, rtol=1e-9, atol=1e-9
            )
            assert 9 * diagonal.sum() == pytest.approx(22.5, rel=1e-8)
            assert values @ (diagonal * values) == pytest.approx(
                values @ reference @ values, rel=1e-8
            )
            assert jnp.log(diagonal).sum() == pytest.approx(
                np.linalg.slogdet(reference)[1], abs=1e-9
            )


def test_sis_mass_derivatives_of_energy_and_logdet_at_coincidence():
    # At Einstein radius 0.5 two distinct images land on (0.25, 0).
    anchors = np.array([[0.75, 0], [-0.25, 0], [-0.8, -0.6], [0, 1.1], [0.4, -0.9]])
    directions = anchors / np.linalg.norm(anchors, axis=1, keepdims=True)
    values = np.arange(1, 6, dtype=float)

    def exhaustive(b):
        points = anchors - b * directions
        h = 8 * np.linalg.norm(points - points.mean(axis=0)) / len(points)
        r = np.linalg.norm(points[:, None] - points, axis=-1) / h
        counts = (np.maximum(1 - r, 0) ** 4 * (4 * r + 1)).sum(axis=1)
        # The common radial integral cancels in the normalized precision.
        prior = np.diag(2.5 / counts / np.sum(1 / counts))
        return np.array([values @ prior @ values, np.linalg.slogdet(prior)[1]])

    def terms(b):
        grid = UnstructuredGrid(anchors - b * directions).with_areas(
            UnstructuredConfig(max_neighbors=1, chunk_size=3)
        )
        diagonal = 2.5 * area_precision_diagonal(grid.areas)
        return jnp.stack([values @ (diagonal * values), jnp.log(diagonal).sum()])

    with jax.experimental.enable_x64():
        derivative = jax.jit(jax.jacrev(terms))(0.5)
        for step in (1e-5, 5e-6):
            fd = (exhaustive(0.5 + step) - exhaustive(0.5 - step)) / (2 * step)
            np.testing.assert_allclose(derivative, fd, rtol=1e-5, atol=1e-8)
