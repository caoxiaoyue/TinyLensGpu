"""Host-side native scattered source products."""

from dataclasses import asdict

import numpy as np
from astropy.io import fits

from TinyLensGpu.utils.lensing.unstructured import UnstructuredConfig, UnstructuredGrid

from .inversion_result import InvalidReconstructionError, InversionResult


def _column(name, values, unit):
    values = np.asarray(values)
    return fits.Column(
        name=name,
        array=values,
        unit=unit,
        format="E" if values.dtype == np.float32 else "D",
    )


def write_source_fits(
    path,
    result,
    *,
    intensity_unit,
    image_plane_anchors=None,
    raster_shape=None,
    extent=None,
    overwrite=False,
):
    """Save one unstructured reconstruction with physical offsets in arcsec.

    Supply the surface brightness unit of the input data. The native table
    preserves coefficient order, including coincident nodes. Optional anchors
    follow the same order. Supply raster_shape=(rows, columns) to include
    brightness and validity, with outer pixel edges as in rasterize_source.
    """
    grid = result.source_grid
    if not isinstance(grid, UnstructuredGrid) or grid.nodes.ndim != 2:
        raise ValueError("Expected one unstructured source reconstruction")
    if not result.reconstruction_valid:
        raise InvalidReconstructionError("Cannot export a failed source reconstruction")
    if not intensity_unit.strip():
        raise ValueError("Specify an intensity unit")
    x, y = np.asarray(grid.nodes).T
    table = fits.BinTableHDU.from_columns(
        [
            _column("X", x, "arcsec"),
            _column("Y", y, "arcsec"),
            _column("INTENSITY", result.source_pixels, intensity_unit),
            _column("AREA", grid.areas, "arcsec2"),
        ],
        name="SOURCE_NODES",
    )
    config = result.source_bbox.config
    header = table.header
    header["SRCVER"] = (1, "TinyLensGpu adaptive MLS convention")
    header["COORDSYS"] = "SOURCE XY OFFSETS"
    header["KERNEL"] = "WENDLAND_C2"
    header["MLSORDER"] = config.mls_order
    header["BWSCALE"] = (config.bandwidth_scale, "Base radius / sqrt(mean AREA)")
    header["COMMENT"] = "Density D = sum of kernels within 1.2 base radii."
    header["COMMENT"] = "Radius multiplier = 1 + 0.18 max(1 - 4D, 0)^3."
    header["COMMENT"] = "Require kernel sum > 1e-7. Normalized slope ridge = 1e-7."
    for key, value in asdict(config).items():
        if key not in ("mls_order", "bandwidth_scale"):
            # SRCVER 1 uses PLACEMENT on disk, independently of the Python API.
            field = "PLACEMENT" if key == "weighting" else key.upper()
            header[f"HIERARCH CONFIG {field}"] = value
    hdus = fits.HDUList([fits.PrimaryHDU(), table])
    if image_plane_anchors is not None:
        anchors = np.asarray(image_plane_anchors)
        if anchors.shape != grid.nodes.shape or not np.isfinite(anchors).all():
            raise ValueError("Expected one finite image-plane anchor per node")
        hdus.append(
            fits.BinTableHDU.from_columns(
                [
                    _column("X", anchors[:, 0], "arcsec"),
                    _column("Y", anchors[:, 1], "arcsec"),
                ],
                name="IMAGE_ANCHORS",
            )
        )
    if raster_shape is not None:
        bounds = tuple(map(float, result.source_bbox if extent is None else extent))
        xmin, xmax, ymin, ymax = bounds
        if not np.isfinite(bounds).all() or xmin >= xmax or ymin >= ymax:
            raise ValueError("Specify a finite nonempty raster extent")
        values, valid = result.rasterize_source(raster_shape, extent=bounds)
        image = fits.ImageHDU(np.asarray(values), name="SOURCE_IMAGE")
        mask = fits.ImageHDU(np.asarray(valid, dtype=np.uint8), name="SOURCE_VALID")
        image.header["BUNIT"] = intensity_unit
        for hdu in (image, mask):
            for axis, start, stop, size in (
                (1, xmin, xmax, raster_shape[1]),
                (2, ymin, ymax, raster_shape[0]),
            ):
                step = (stop - start) / size
                hdu.header[f"CTYPE{axis}"] = "LINEAR"
                hdu.header[f"CNAME{axis}"] = "Source X" if axis == 1 else "Source Y"
                hdu.header[f"CUNIT{axis}"] = "arcsec"
                hdu.header[f"CRPIX{axis}"] = 1
                hdu.header[f"CRVAL{axis}"] = start + step / 2
                hdu.header[f"CDELT{axis}"] = step
            hdus.append(hdu)
    hdus.writeto(path, overwrite=overwrite)


def read_source_fits(path):
    """Load the native source for evaluate_source and rasterize_source.

    Detector, lens, solver and evidence fields are unavailable (None).
    Enable JAX x64 when querying double precision products. Optional images
    and anchors are independent FITS extensions accessible with astropy.
    """
    with fits.open(path) as hdus:
        table = hdus["SOURCE_NODES"]
        header = table.header
        for key in ("SRCVER", "KERNEL", "MLSORDER", "BWSCALE", "CONFIG MAX_NEIGHBORS"):
            if key not in header:
                raise ValueError(f"Missing source interpolation metadata: {key}")
        if header["SRCVER"] != 1 or header["KERNEL"] != "WENDLAND_C2":
            raise ValueError("Unsupported source interpolation convention")
        settings = {
            key.removeprefix("CONFIG ").lower(): header[key]
            for key in header
            if key.startswith("CONFIG ")
        }
        if "placement" in settings:
            settings["weighting"] = settings.pop("placement")
        config = UnstructuredConfig(
            mls_order=header["MLSORDER"], bandwidth_scale=header["BWSCALE"], **settings
        )

        def native(key):
            column = table.data[key]
            return column.astype(column.dtype.newbyteorder("="))

        grid = UnstructuredGrid(
            np.column_stack((native("X"), native("Y"))), native("AREA")
        )
        return InversionResult.from_unstructured(
            None, None, native("INTENSITY"), None, grid, None, config=config
        )
