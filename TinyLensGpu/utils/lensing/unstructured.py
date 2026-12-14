"""Scattered source-plane geometry."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class UnstructuredGrid(NamedTuple):
    """Ordered (x, y) nodes with physical areas on reconstructed grids."""

    nodes: jax.Array
    areas: jax.Array | None = None

    @property
    def coordinates(self) -> jax.Array:
        """Physical coordinate pairs in source coefficient order."""
        return self.nodes


@jax.tree_util.register_pytree_node_class
class UnstructuredBounds(tuple):
    """Carry native geometry through the four-bound result interface."""

    def __new__(cls, extent, grid):
        bounds = super().__new__(cls, extent)
        bounds.grid = grid
        return bounds

    @classmethod
    def from_grid(cls, grid: UnstructuredGrid):
        x, y = grid.nodes[:, 0], grid.nodes[:, 1]
        return cls((jnp.min(x), jnp.max(x), jnp.min(y), jnp.max(y)), grid)

    def tree_flatten(self):
        return (tuple(self), self.grid), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    def __getnewargs__(self):
        return (tuple(self), self.grid)
