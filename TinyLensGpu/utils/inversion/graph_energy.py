"""Area-integrated graph differences on scattered physical nodes."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from TinyLensGpu.utils.lensing.unstructured import _local_queries

from .metric_energy import area_precision_diagonal


class GraphPrecision(NamedTuple):
    """Directed edge contributions to a symmetric unit-strength precision."""

    indices: jax.Array
    weights: jax.Array
    anchor: jax.Array

    def differences(self, values):
        """Apply the undamped Laplacian, accumulating both edge endpoints."""
        flux = self.weights * (values[:, None] - values[self.indices])
        return flux.sum(axis=1).at[self.indices].add(-flux)

    def apply(self, values):
        return self.differences(values) + self.anchor * values

    matvec = apply

    @property
    def diagonal(self):
        # Self edges already have zero weight. Count both endpoints.
        return (self.anchor + self.weights.sum(axis=1)).at[self.indices].add(self.weights)

    def matrix(self):
        """Assemble only for dense inversion."""
        rows = jnp.arange(len(self.anchor))[:, None]
        adjacency = (
            jnp.zeros((len(self.anchor), len(self.anchor)), dtype=self.weights.dtype)
            .at[rows, self.indices]
            .add(self.weights)
        )
        adjacency = adjacency + adjacency.T
        return jnp.diag(adjacency.sum(axis=1) + self.anchor) - adjacency


def graph_precision(grid, config, *, scale=None):
    """Integrate squared directional differences over a Wendland disk.

    Each row averages with neighbor area times kernel weight. Dividing
    by the local second radial moment and multiplying by two recovers
    |grad s|² for linear fields with isotropic directions in 2D. Smoothly
    floor the moment at 0.001 radius² to bound isolated close pairs.
    """
    nodes, areas = grid
    radius = grid.regularization_radius(config)

    def edges(delta, kernel, indices):
        measure = kernel * areas[indices]
        moment = (measure * jnp.sum((delta / radius) ** 2, axis=-1)).sum(axis=1)
        # Real rows include their own node. Zero-padded queries can be
        # outside every kernel, where even a discarded 0/0 poisons the VJP.
        mass = measure.sum(axis=1)
        denominator = jnp.hypot(moment, 1e-3 * jnp.where(mass == 0, 1, mass))
        return indices, measure / denominator[:, None]

    (indices, factors), overflow = _local_queries(
        nodes, nodes, radius, config.max_reg_neighbors, config.chunk_size, edges
    )
    weights = 2 * (areas / radius**2)[:, None] * factors
    # Remove self edges before dense assembly. Subtracting a large self
    # weight from the degree can erase weak anchors in single precision.
    weights = jnp.where(indices == jnp.arange(len(nodes))[:, None], 0, weights)
    anchor = config.first_order_damping * area_precision_diagonal(areas)
    if scale is not None:
        # The node strengths are scale², so their geometric mean is d_i d_j.
        weights *= scale[:, None] * scale[indices]
        anchor *= scale**2
    return GraphPrecision(
        indices, jnp.where(overflow[:, None], jnp.nan, weights), anchor
    )
