"""Scattered source-plane geometry."""

import math
from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class UnstructuredConfig:
    """Scattered grid settings for dynamic and fixed dense fits.

    The full-node reference uses bandwidth_scale times sqrt(mean area)
    for interpolation. For nodes without areas, the KDE radius is
    reg_bandwidth_scale times centered RMS radius divided by sqrt(N).
    Placement and sparse storage parameters are reserved for later paths.
    """

    placement: str = "uniform"
    mixing_fraction: float = 0.8
    power: float = 2.0
    snr_threshold: float = 2.0
    seed: int = 0
    mls_order: int = 1
    bandwidth_scale: float = 3.0
    reg_bandwidth_scale: float = 3.0
    max_neighbors: int = 64
    max_reg_neighbors: int = 64
    chunk_size: int = 1024

    def __post_init__(self):
        if self.placement not in ("uniform", "brightness", "snr", "custom"):
            raise ValueError("Unknown unstructured placement")
        if not 0 <= self.mixing_fraction <= 1 or not math.isfinite(self.snr_threshold):
            raise ValueError("Invalid mixing_fraction or snr_threshold")
        for name in ("power", "bandwidth_scale", "reg_bandwidth_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "mls_order",
            "seed",
            "max_neighbors",
            "max_reg_neighbors",
            "chunk_size",
        ):
            value = getattr(self, name)
            minimum = 0 if name in ("mls_order", "seed") else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.mls_order > 1:
            raise ValueError("mls_order must be 0 or 1")


class UnstructuredGrid(NamedTuple):
    """Ordered (x, y) nodes with physical areas on reconstructed grids."""

    nodes: jax.Array
    areas: jax.Array | None = None

    def with_areas(self, config: UnstructuredConfig):
        """Use supplied areas or a provisional full-node inverse KDE for small fits."""
        if self.areas is not None:
            return self
        centered = self.nodes - self.nodes.mean(axis=0)
        spacing = jnp.sqrt(jnp.sum(centered**2)) / self.nodes.shape[0]
        radius = config.reg_bandwidth_scale * spacing
        delta = self.nodes[:, None, :] - self.nodes
        density = _wendland(jnp.sum(delta**2, axis=-1), radius).sum(axis=1)
        return self._replace(areas=jnp.pi * radius**2 / (7 * density))

    @property
    def valid(self):
        return jnp.all(jnp.isfinite(self.nodes)) & jnp.all(
            jnp.isfinite(self.areas) & (self.areas > 0)
        )

    @property
    def coordinates(self) -> jax.Array:
        """Physical coordinate pairs in source coefficient order."""
        return self.nodes


@jax.tree_util.register_pytree_node_class
class UnstructuredBounds(tuple):
    """Carry native geometry through the four-bound result interface."""

    def __new__(cls, extent, grid, config=UnstructuredConfig()):
        bounds = super().__new__(cls, extent)
        bounds.grid = grid
        bounds.config = config
        return bounds

    @classmethod
    def from_grid(cls, grid: UnstructuredGrid, config=UnstructuredConfig()):
        x, y = grid.nodes[:, 0], grid.nodes[:, 1]
        return cls((jnp.min(x), jnp.max(x), jnp.min(y), jnp.max(y)), grid, config)

    def tree_flatten(self):
        return (tuple(self), self.grid), self.config

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, config=aux)

    def __getnewargs__(self):
        return (tuple(self), self.grid, self.config)


def _wendland(distance_squared, radius):
    # Avoid the singular derivative of sqrt at a coincident ray and node.
    q2 = distance_squared / radius**2
    q = jnp.sqrt(jnp.where(q2 == 0, 1, q2))
    return jnp.where(q2 == 0, 1, jnp.maximum(1 - q, 0) ** 4 * (4 * q + 1))


@dataclass(frozen=True)
class FixedWendlandMapping:
    """Small dense reference with support in units of mean node spacing."""

    grid: UnstructuredGrid
    config: UnstructuredConfig

    @jax.default_matmul_precision("highest")
    def stencil(self, x, y, *, interpolation):
        rays = jnp.stack((x, y), axis=-1)
        delta = rays[:, None, :] - self.grid.nodes
        radius = self.config.bandwidth_scale * jnp.sqrt(jnp.mean(self.grid.areas))
        kernel = _wendland(jnp.sum(delta**2, axis=-1), radius)
        total = kernel.sum(axis=1, keepdims=True)
        valid = total > jnp.finfo(kernel.dtype).eps
        weights = kernel / jnp.where(valid, total, 1)
        if self.config.mls_order == 1:
            # Centering eliminates the free intercept from the normal equations.
            offsets = delta / radius
            mean = jnp.sum(weights[..., None] * offsets, axis=1, keepdims=True)
            centered = offsets - mean
            weighted = weights[..., None] * centered
            covariance = jnp.swapaxes(centered, 1, 2) @ weighted
            # Penalize only dimensionless slopes, including for rank-one clouds.
            ridge = 1e-7 * jnp.eye(2, dtype=weights.dtype)
            correction = jnp.linalg.solve(covariance + ridge, jnp.swapaxes(mean, 1, 2))
            adjustment = (weighted @ correction)[..., 0]
            # Remove roundoff in the zero-sum correction near collinearity.
            weights = weights * (1 + adjustment.sum(axis=1, keepdims=True)) - adjustment
        weights = jnp.where(valid, weights, jnp.nan)
        indices = jnp.broadcast_to(jnp.arange(kernel.shape[1]), kernel.shape)
        return weights, indices, valid[:, 0]
