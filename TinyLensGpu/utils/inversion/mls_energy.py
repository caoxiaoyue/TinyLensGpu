"""Area-integrated physical slopes of local Wendland plane fits."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from TinyLensGpu.utils.lensing.unstructured import _local_queries
from .metric_energy import area_precision_diagonal


class MLSPrecision(NamedTuple):
    """Two gradient rows per node, already weighted by sqrt(area)."""

    indices: jax.Array
    rows: jax.Array
    damping: jax.Array

    def apply(self, values):
        """Apply the unit-strength precision with local gather and scatter."""
        values = jnp.asarray(values)
        slopes = jnp.sum(self.rows * values[self.indices, None], axis=1)
        contributions = jnp.sum(self.rows * slopes[:, None, :], axis=2)
        return (self.damping * values).at[self.indices].add(contributions)

    matvec = apply

    @property
    def diagonal(self):
        # Each active node occurs once per fit. Padding has zero slope.
        squared = jnp.sum(self.rows**2, axis=2)
        return self.damping.at[self.indices].add(squared)

    @jax.default_matmul_precision("highest")
    def matrix(self):
        """Assemble the dense reference for Cholesky inversion."""
        n = len(self.indices)
        gradients = jnp.zeros((n, n, 2), dtype=self.rows.dtype)
        gradients = gradients.at[jnp.arange(n)[:, None], self.indices].add(self.rows)
        design = gradients.transpose(0, 2, 1).reshape(2 * n, n)
        return design.T @ design + jnp.diag(self.damping)


@jax.default_matmul_precision("highest")
def mls_precision(grid, config, *, scale=None):
    """Fit dimensionless slopes and convert to physical derivatives."""
    radius = grid.regularization_radius(config)

    def fit(delta, kernel, indices):
        total = kernel.sum(axis=1, keepdims=True)
        weights = kernel / jnp.where(total > 0, total, 1)
        # Search offsets point from each neighbor to the evaluation point.
        offsets = -delta / radius
        centered = offsets - (weights[..., None] * offsets).sum(axis=1, keepdims=True)
        rhs = (weights[..., None] * centered).swapaxes(1, 2)
        covariance = rhs @ centered
        ridge = 1e-7 * jnp.eye(2, dtype=kernel.dtype)
        slopes = jnp.linalg.solve(covariance + ridge, rhs).swapaxes(1, 2)
        # Remove constant leakage amplified by the ridge solve near collinearity.
        slopes -= weights[..., None] * slopes.sum(axis=1, keepdims=True)
        if scale is not None:
            # Both components share one rotation-invariant geometric mean.
            # Squared column norms let departing nodes lose influence smoothly.
            influence = jnp.sum(slopes**2, axis=-1)
            norm = influence.sum(axis=1)
            log_scale = (influence * jnp.log(scale[indices])).sum(axis=1)
            slopes *= jnp.exp(log_scale / jnp.where(norm > 0, norm, 1))[:, None, None]
        return indices, slopes / radius

    (indices, gradients), overflow = _local_queries(
        grid.nodes, grid.nodes, radius, config.max_reg_neighbors, config.chunk_size, fit
    )
    measure = jnp.where(overflow, jnp.nan, jnp.sqrt(grid.areas))
    damping = config.first_order_damping * area_precision_diagonal(grid.areas)
    if scale is not None:
        damping *= scale**2
    return MLSPrecision(indices, gradients * measure[:, None, None], damping)
