"""Analytic uniform source-plane energies before global strength."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.inversion import UniformMetricRegularization

BOX = (-2.0, 2.0, 0.0, 2.0)


def test_brightness_uses_normalized_control_areas():
    prior = UniformMetricRegularization(3, "zero-order", BOX)
    # The corner, edge and center cover 1, 2 and 4 sixteenths of the box.
    s = jnp.array([[2.0, 3.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    interior, boundary = prior.energy_terms(s)
    np.testing.assert_allclose(interior, (4 + 18 + 64) / 16)
    assert boundary == 0


def test_linear_field_integrates_gradient_and_counts_corners_twice():
    x, y = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(0, 2, 5))
    s = 2 * x - 3 * y
    prior = UniformMetricRegularization(5, "first-order", BOX)
    interior, boundary = prior.energy_terms(s)
    np.testing.assert_allclose(interior, 8 * (4 + 9), rtol=1e-6)
    np.testing.assert_allclose(boundary, endpoint_energy(s))


def endpoint_energy(s):
    return sum(np.sum(a[[0, -1]] ** 2) for a in (s, s.T))


@pytest.mark.parametrize("n", [2, 5, 9, 17])
def test_pure_curvature_refines_toward_continuum_integral(n):
    x, y = np.meshgrid(np.linspace(-2, 2, n), np.linspace(0, 2, n))
    s = x**2 + 7 * x * y - 2 * y**2
    prior = UniformMetricRegularization(n, "second-order", BOX)
    interior, boundary = prior.energy_terms(s)
    # Each pure curvature misses two half cells along its own axis.
    continuum = 8 * 8 * (2**2 + 4**2)
    np.testing.assert_allclose(interior, continuum * (n - 2) / (n - 1), rtol=1e-6)
    slopes = sum(np.sum(np.diff(a, axis=0)[[0, -1]] ** 2) for a in (s, s.T))
    np.testing.assert_allclose(boundary, endpoint_energy(s) + slopes, rtol=1e-6)


ORDERS = ["zero-order", "first-order", "second-order"]


@pytest.mark.parametrize("order", ORDERS)
def test_dense_and_matrix_free_energy_at_corresponding_nodes(order):
    s = jnp.asarray(np.random.default_rng(11).normal(size=25))
    prior = UniformMetricRegularization(5, order, BOX)
    matrix = prior.matrix(dtype=s.dtype)
    action = jax.jit(prior.matvec_free)(s)
    with jax.default_matmul_precision("float32"):
        np.testing.assert_allclose(matrix @ s, action, atol=2e-5, rtol=3e-6)
    np.testing.assert_allclose(s @ action, sum(prior.energy_terms(s)), rtol=2e-6)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-6)
    assert np.linalg.eigvalsh(matrix).min() > 0

    def rescaled(scale):
        return UniformMetricRegularization(
            5, order, scale * jnp.array(BOX)
        ).energy_terms(s)

    observed = jax.jit(jax.vmap(rescaled))(jnp.array([0.125, 7.5]))
    for values, expected in zip(observed, prior.energy_terms(s)):
        np.testing.assert_allclose(values, expected, rtol=2e-6)


@pytest.mark.parametrize(
    "bbox", [None, (0, 1), (0, 0, 1, 2), (0, 1, 2, 1), (0, np.inf, 0, 1)]
)
def test_invalid_physical_extent_is_rejected(bbox):
    with pytest.raises(ValueError, match="source_bbox"):
        UniformMetricRegularization(3, "zero-order", bbox)


@pytest.mark.parametrize(
    "order, integrated, anchored",
    [("first-order", 1.25, 2.0), ("second-order", 8.5, 4.0)],
)
def test_unit_corner_has_half_transverse_width_but_full_anchors(
    order, integrated, anchored
):
    # hx=2, hy=1. The incident edges contribute 1/4 + 1.
    # Pure curvatures of 1/4 and 1 cover one unit of area each, scaled by 8.
    prior = UniformMetricRegularization(3, order, BOX)
    s = jnp.zeros((3, 3)).at[0, 0].set(1.0)
    np.testing.assert_allclose(prior.energy_terms(s), (integrated, anchored), rtol=1e-6)
