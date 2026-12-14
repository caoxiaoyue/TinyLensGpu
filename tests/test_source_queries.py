"""Source-plane queries through public inversion results."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import InversionResult


def test_uniform_queries_broadcast_physical_xy_and_separate_dark_from_missing():
    result = InversionResult(
        None,
        jnp.ones((2, 2)),
        jnp.array([0.0, 2.0, 10.0, 12.0]),
        None,
        (-1, 1, 2, 3),
        None,
    )
    values, valid = jax.jit(result.evaluate_source)(
        jnp.array([-1.0, 0.5, 2.0]), jnp.array([[2.0], [2.5]])
    )
    np.testing.assert_array_equal(valid, [[True, True, False]] * 2)
    np.testing.assert_allclose(values, [[0, 1.5, np.nan], [5, 6.5, np.nan]])


@pytest.mark.parametrize("order", [0, 1])
def test_scattered_queries_match_detector_including_points_outside_node_extent(order):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
    from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid

    with jax.experimental.enable_x64():
        source = PixelizedSourceModel(
            source_grid_type="unstructured",
            n_nodes=3,
            unstructured_config=UnstructuredConfig(
                mls_order=order, bandwidth_scale=2.5, chunk_size=4
            ),
            regularization_type="zero-order",
            log_lambda_reg=0.0,
        )
        grid = UnstructuredGrid(
            np.array([[-0.3, -0.2], [0.35, -0.35], [0.2, 0.3]]), np.full(3, 0.36)
        )
        model = PixelizedImageProbModel(
            np.arange(9.0).reshape(3, 3),
            np.ones((3, 3)),
            np.ones((1, 1)),
            0.4,
            PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source]),
            nsub=1,
            fixed_source_grid=grid,
        )
        result = jax.jit(model.evaluate)()
        x, y = np.meshgrid([-0.4, 0.0, 0.4], [-0.4, 0.0, 0.4])
        values, valid = result.evaluate_source(x, y)
        assert valid.all()
        np.testing.assert_allclose(values, result.model_image, atol=1e-10, rtol=0)
        dark = result._replace(source_pixels=jnp.zeros(3))
        values, valid = dark.evaluate_source([0.0, 1.95, 2.25], 0.0)
        np.testing.assert_array_equal(valid, [True, True, False])
        np.testing.assert_array_equal(values, [0.0, 0.0, np.nan])


@pytest.mark.parametrize("family", ["uniform", "mixture_cdf"])
@pytest.mark.parametrize("backend", ["dense", "operator"])
def test_square_results_keep_native_hermite_at_off_grid_points(family, backend):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    with jax.experimental.enable_x64():
        source = PixelizedSourceModel(
            n=4,
            source_grid_type=family,
            interpolation="cubic_hermite",
            log_lambda_reg=0.0,
        )
        data = np.arange(25.0).reshape(5, 5)
        cls = (
            PixelizedImageProbModel
            if backend == "dense"
            else PixelizedImageProbModelOperator
        )
        model = cls(
            data,
            np.ones_like(data),
            np.ones((1, 1)),
            0.4,
            PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source]),
            nsub=1,
            adapt_image=data,
        )
        result = jax.jit(model.evaluate)()
        x, y = jnp.array([-0.33, 0.73]), jnp.array([0.31, -0.15])
        expected = source.light(x, y, result.source_pixels, result.source_bbox)
        values, valid = result.evaluate_source(x, y)
        assert valid.all()
        np.testing.assert_allclose(values, expected, atol=1e-10, rtol=0)


def test_raster_samples_pixel_centers_with_rows_increasing_in_y():
    result = InversionResult(
        None,
        jnp.ones((2, 2)),
        jnp.array([0.0, 2.0, 10.0, 12.0]),
        None,
        (-1, 1, 2, 3),
        None,
    )
    image, valid = result.rasterize_source((2, 4), extent=(-2, 2, 2, 3))
    np.testing.assert_array_equal(valid, [[False, True, True, False]] * 2)
    np.testing.assert_allclose(image, [[np.nan, 3, 4, np.nan], [np.nan, 8, 9, np.nan]])
