"""Native source products, independent of a detector or lens replay."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from TinyLensGpu.ObservationModel import InversionResult
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def reconstruction(order):
    return InversionResult.from_unstructured(
        -2.5,
        jnp.ones((2, 2)),
        jnp.array([0.0, -2.0, 3.0]),
        None,
        UnstructuredGrid(
            jnp.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.8]]),
            jnp.array([0.2, 0.4, 0.15]),
        ),
        None,
        config=UnstructuredConfig(
            mls_order=order, bandwidth_scale=2.25, max_neighbors=3, chunk_size=2
        ),
    )


@pytest.mark.parametrize("order", [0, 1])
def test_native_fits_replays_off_node_queries_without_raster(tmp_path, order):
    from TinyLensGpu.ObservationModel import read_source_fits, write_source_fits

    with jax.experimental.enable_x64():
        result = reconstruction(order)
        path = tmp_path / "native.fits"
        write_source_fits(path, result, intensity_unit="Jy/arcsec2")
        with fits.open(path) as hdus:
            assert [h.name for h in hdus] == ["PRIMARY", "SOURCE_NODES"]
            table = hdus["SOURCE_NODES"]
            assert table.columns.names == ["X", "Y", "INTENSITY", "AREA"]
            assert table.columns.units == ["arcsec", "arcsec", "Jy/arcsec2", "arcsec2"]
            assert table.header["MLSORDER"] == order
            assert table.header["KERNEL"] == "WENDLAND_C2"
        restored = read_source_fits(path)
        np.testing.assert_array_equal(
            restored.source_grid.nodes, result.source_grid.nodes
        )
        np.testing.assert_array_equal(
            restored.source_grid.areas, result.source_grid.areas
        )
        np.testing.assert_array_equal(restored.source_pixels, result.source_pixels)
        assert restored.source_bbox.config == result.source_bbox.config
        x = [0.35, 0.55, 2.2, 5.0]
        expected, valid = result.evaluate_source(x, 0.1)
        np.testing.assert_array_equal(valid, [True, True, True, False])
        values, mask = restored.evaluate_source(x, 0.1)
        np.testing.assert_array_equal(mask, valid)
        np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0)


def test_optional_extensions_preserve_xy_centers_and_dark_vs_missing(tmp_path):
    from TinyLensGpu.ObservationModel import write_source_fits

    result = reconstruction(0)._replace(source_pixels=jnp.zeros(3))
    anchors = np.array([[1.0, -1.0], [1.2, 2.1], [-0.1, 0.7]])
    path = tmp_path / "raster.fits"
    write_source_fits(
        path,
        result,
        intensity_unit="adu",
        image_plane_anchors=anchors,
        raster_shape=(2, 4),
        extent=(-0.5, 3.5, -0.1, 0.3),
    )
    with fits.open(path) as hdus:
        hdus.verify("exception")
        table = hdus["IMAGE_ANCHORS"]
        assert table.columns.units == ["arcsec", "arcsec"]
        np.testing.assert_array_equal(table.data["X"], anchors[:, 0])
        np.testing.assert_array_equal(table.data["Y"], anchors[:, 1])
        image, mask = hdus["SOURCE_IMAGE"], hdus["SOURCE_VALID"]
        assert image.header["BUNIT"] == "adu"
        for hdu in (image, mask):
            for axis, center, step in [(1, 0.0, 1.0), (2, 0.0, 0.2)]:
                assert hdu.header[f"CUNIT{axis}"] == "arcsec"
                assert hdu.header[f"CRPIX{axis}"] == 1
                assert hdu.header[f"CRVAL{axis}"] == pytest.approx(center)
                assert hdu.header[f"CDELT{axis}"] == pytest.approx(step)
        np.testing.assert_array_equal(mask.data, [[1, 1, 1, 0]] * 2)
        np.testing.assert_array_equal(image.data, [[0, 0, 0, np.nan]] * 2)


def test_replay_requires_capacity_metadata_to_reproduce_invalid_queries(tmp_path):
    from TinyLensGpu.ObservationModel import read_source_fits, write_source_fits

    original = reconstruction(0)
    narrow = InversionResult.from_unstructured(
        None,
        original.model_image,
        original.source_pixels,
        None,
        original.source_grid,
        None,
        config=UnstructuredConfig(max_neighbors=1),
    )
    path = tmp_path / "capacity.fits"
    write_source_fits(path, narrow, intensity_unit="adu")
    restored = read_source_fits(path)
    assert not restored.evaluate_source(0.2, 0.1)[1]
    assert restored.grid_diagnostic_maps(0.2, 0.1)["active_overflow"]
    with fits.open(path, mode="update") as hdus:
        del hdus["SOURCE_NODES"].header["CONFIG MAX_NEIGHBORS"]
    with pytest.raises(ValueError, match="MAX_NEIGHBORS"):
        read_source_fits(path)
