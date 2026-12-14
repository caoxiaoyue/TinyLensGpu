"""Graph energy on the ticket 09 samples, with KDE and known cell areas."""

import jax
import jax.numpy as jnp
import numpy as np

from calibrate_areas import brightness, recovery, samples
from TinyLensGpu.utils.inversion.graph_energy import graph_precision
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def run():
    config = UnstructuredConfig(
        first_order_method="graph", max_reg_neighbors=128, max_neighbors=256
    )
    print(
        "side layout area linear field linear_exact_area field_exact_area rms edge_rms"
    )
    for n in (8, 16, 32, 64):
        for refinement, layout in enumerate(("duplicate", "uniform", "4:1", "9:1")):
            points = samples(n, refinement)
            x, y = points.T
            field = brightness(x, y)
            edge = np.max(abs(points - 0.5), axis=1) > 0.5 - 1 / n
            ratio = refinement**2 if refinement else 2
            exact = 1 / (n**2 * np.where(x < 0.5, 1, ratio))
            grid = UnstructuredGrid(jnp.asarray(points - 0.5)).with_areas(config)
            assert grid.valid
            row = [grid.areas.sum()]
            for areas in (grid.areas, jnp.asarray(exact)):
                graph = graph_precision(grid._replace(areas=areas), config)
                for values in (x, field):
                    energy = values @ graph.differences(values)
                    assert np.isfinite(energy)
                    row.append(energy)
            if n <= 16:
                row.extend(recovery(grid, config, edge, "first-order"))
            print(n, layout, *(f"{v:.7f}" for v in row), flush=True)
            jax.clear_caches()

    print("pair_gap energy min_eigenvalue logdet")
    values = jnp.array([1.0, -1.0, 0.0, 0.0, 0.0])
    for gap in (0.1, 0.01, 1e-4, 1e-8, 0.0):
        nodes = jnp.array([[0.0, 0.0], [gap, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        graph = graph_precision(UnstructuredGrid(nodes).with_areas(config), config)
        eig = np.linalg.eigvalsh(graph.matrix())
        row = [values @ graph.apply(values), eig.min(), np.log(eig).sum()]
        print(gap, *(f"{v:.9f}" for v in row))


if __name__ == "__main__":
    with jax.experimental.enable_x64():
        run()
