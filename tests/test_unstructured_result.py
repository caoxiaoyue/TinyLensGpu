"""Native scattered coordinates on the shared inversion result."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import InversionResult
from TinyLensGpu.utils.lensing import UnstructuredGrid


def scattered_result(nodes, areas, pixels):
    return InversionResult.from_unstructured(
        log_evidence=-2.0,
        model_image=jnp.ones((2, 2)),
        source_pixels=pixels,
        lens_amplitudes=None,
        source_grid=UnstructuredGrid(nodes=nodes, areas=areas),
        solver_info=None,
    )


def test_scattered_result_preserves_native_order_and_extent():
    nodes = jnp.array([[2.0, -3.0], [-1.0, 4.0], [2.0, -3.0]])
    areas = jnp.array([0.5, 1.0, 0.25])
    pixels = jnp.array([5.0, 0.0, -1.0])
    result = jax.jit(scattered_result)(nodes, areas, pixels)

    evidence, image, source, lens, bounds, info = result
    np.testing.assert_array_equal(result.source_grid.coordinates, nodes)
    np.testing.assert_array_equal(result.source_grid.areas, areas)
    np.testing.assert_array_equal(source, pixels)
    np.testing.assert_array_equal(bounds, [-1.0, 2.0, -3.0, 4.0])
    np.testing.assert_array_equal(image, np.ones((2, 2)))
    assert evidence == -2.0 and lens is None and info is None


@pytest.mark.parametrize(
    "nodes, areas, pixels, error",
    [
        ((3, 3), (3,), (3,), "nodes"),
        ((0, 2), (0,), (0,), "nodes"),
        ((3, 2), (2,), (3,), "areas"),
        ((3, 2), None, (3,), "areas"),
        ((3, 2), (3,), (4,), "source_pixels"),
        ((3, 2), (3,), (3, 1), "source_pixels"),
    ],
)
def test_scattered_result_requires_one_area_and_coefficient_per_pair(
    nodes, areas, pixels, error
):
    with pytest.raises(ValueError, match=error):
        scattered_result(
            jnp.ones(nodes), None if areas is None else jnp.ones(areas), jnp.ones(pixels)
        )


def test_non_square_source_cannot_infer_coordinates_from_extent_alone():
    result = InversionResult(None, jnp.ones((2, 2)), jnp.ones(3), None, (0, 1, 0, 1), None)
    with pytest.raises(ValueError, match="non-square"):
        _ = result.source_grid


def test_reusing_scattered_bounds_rejects_a_different_coefficient_count():
    original = scattered_result(jnp.ones((3, 2)), jnp.ones(3), jnp.ones(3))
    changed = original._replace(source_pixels=jnp.ones(4))
    with pytest.raises(ValueError, match="source_pixels"):
        _ = changed.source_grid
