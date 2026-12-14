"""FP64 quadrature on [0,1]² and noiseless dense fits on its centered copy."""

import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.inversion.metric_energy import area_precision_diagonal
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def samples(n, refinement):
    def half(side, offset):
        cells = np.indices((side // 2, side)).reshape(2, -1).T
        return (cells + 0.5) / side + [offset, 0]

    left = half(n, 0)
    right = half(n * max(1, refinement), 0.5)
    if refinement == 0:
        right = np.repeat(right, 2, axis=0)
    return np.vstack((left, right))


def brightness(x, y):
    return 0.4 + x + 0.3 * np.cos(2 * np.pi * y)


def recovery(grid, config, edge, order="zero-order"):
    # No deflection, delta PSF, one ray per pixel. Measure the fitted
    # coefficients against the continuous field sampled at the native nodes.
    y, x = (np.indices((24, 24)) + 0.5) / 24
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(grid.nodes),
        unstructured_config=config,
        regularization_type=order,
        log_lambda_reg=np.log(100.0),
    )
    model = PixelizedImageProbModel(
        brightness(x, y),
        np.full_like(x, 0.05),
        np.ones((1, 1)),
        1 / 24,
        PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source]),
        fixed_source_grid=grid,
        nsub=1,
    )
    result = model.evaluate()
    assert np.isfinite(result.log_evidence) and result.log_evidence > -1e10
    error = np.asarray(result.source_pixels) - brightness(*(grid.nodes.T + 0.5))
    return np.sqrt(np.mean(error**2)), np.sqrt(np.mean(error[edge] ** 2))


def run():
    print(
        "side layout scale area edge_ratio integral_x2 energy_x2 equal_x2 rms edge_rms"
    )
    for n in (8, 16, 32):
        for refinement, layout in enumerate(("duplicate", "uniform", "4:1", "9:1")):
            points = samples(n, refinement)
            edge = np.max(abs(points - 0.5), axis=1) > 0.5 - 1 / n
            edge_area = 1 - (1 - 2 / n) ** 2
            field = points[:, 0] ** 2
            for scale in (3, 6, 8, 10):
                config = UnstructuredConfig(
                    reg_bandwidth_scale=scale, max_reg_neighbors=128, max_neighbors=256
                )
                grid = UnstructuredGrid(jnp.asarray(points - 0.5)).with_areas(config)
                assert grid.valid
                a = grid.areas
                row = [
                    a.sum(),
                    a[edge].sum() / edge_area,
                    a @ field,
                    area_precision_diagonal(a) @ field,
                    field.mean(),
                ]
                if scale == 8 and n <= 16:
                    row.extend(recovery(grid, config, edge))
                print(n, layout, scale, *(f"{v:.6f}" for v in row), flush=True)
            jax.clear_caches()


if __name__ == "__main__":
    with jax.experimental.enable_x64():
        run()
