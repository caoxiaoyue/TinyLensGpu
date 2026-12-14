"""Unit-square quadrature controls and low modes of disconnected MLS fits."""

import jax
import jax.numpy as jnp
import numpy as np

from calibrate_areas import samples
from TinyLensGpu.utils.inversion.mls_energy import mls_precision
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def convergence():
    print("side layout measure area x_energy x2_energy checker_energy")
    for side in (8, 16, 32):
        for refinement, layout in enumerate(("duplicate", "uniform", "4:1", "9:1")):
            points = samples(side, refinement)
            x, y = points.T
            # Split a repeated cell equally between its coincident copies.
            ratio = refinement**2 if refinement else 2
            exact = np.where(x < 0.5, 1.0, 1.0 / ratio) / side**2
            config = UnstructuredConfig(first_order_method="mls", max_reg_neighbors=128)
            grid = UnstructuredGrid(jnp.asarray(points)).with_areas(config)
            assert grid.valid
            prior = mls_precision(grid, config)
            # Remove quadrature to integrate the same slopes with known cells.
            rows = (
                np.asarray(prior.rows) / np.sqrt(np.asarray(grid.areas))[:, None, None]
            )
            checker = (-1.0) ** (np.floor(x * side) + np.floor(y * side))
            fields = np.stack([x, x**2, checker], axis=1)
            slopes = np.einsum("nki,nkf->nif", rows, fields[np.asarray(prior.indices)])
            for name, areas in (("KDE", np.asarray(grid.areas)), ("cell", exact)):
                energies = areas @ (slopes**2).sum(axis=1)
                print(
                    side, layout, name, *(f"{v:.8g}" for v in (areas.sum(), *energies))
                )
            jax.clear_caches()


def modes():
    print("layout damping nulls low first_positive min_damped condition logdet")
    patch = samples(6, 1)
    for layout, offset in (("distinct", None), ("near", 1e-6), ("coincident", 0)):
        nodes = np.vstack((patch, patch + [3, 0]))
        if offset is not None:
            nodes = np.vstack((nodes, patch[0] + [offset, 0]))
        for damping in (1e-5, 1e-3, 1e-1):
            config = UnstructuredConfig(
                first_order_method="mls",
                first_order_damping=damping,
                reg_bandwidth_scale=3,
            )
            grid = UnstructuredGrid(jnp.asarray(nodes)).with_areas(config)
            assert grid.valid
            prior = mls_precision(grid, config)
            matrix = np.asarray(prior.matrix())
            raw = np.linalg.eigvalsh(matrix - np.diag(prior.damping))
            spectrum = np.linalg.eigvalsh(matrix)
            assert spectrum[0] > 0
            nulls = (raw < 1e-12 * raw[-1]).sum()
            low = (raw < 1e-4 * raw[-1]).sum()
            values = (
                raw[nulls],
                spectrum[0],
                spectrum[-1] / spectrum[0],
                np.log(spectrum).sum(),
            )
            print(layout, damping, nulls, low, *(f"{v:.8g}" for v in values))


if __name__ == "__main__":
    with jax.experimental.enable_x64():
        convergence()
        modes()
