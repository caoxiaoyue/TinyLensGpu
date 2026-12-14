"""Spatial principal blocks of scattered source curvature for PCG."""

import jax
import jax.numpy as jnp

from .graph_energy import GraphPrecision
from .mls_energy import MLSPrecision


def spatial_blocks(nodes, size):
    """Group nearby nodes in Morton order, padding the last block with sentinels."""
    # Use a common scale for both axes to retain the physical aspect ratio.
    xy = nodes - nodes.min(axis=0)
    span = xy.max()
    bits = (xy / jnp.where(span > 0, span, 1) * 32767).astype(jnp.int32)
    # Spread 15 bits into even positions before interleaving x and y.
    for shift, mask in (
        (8, 0x00FF00FF),
        (4, 0x0F0F0F0F),
        (2, 0x33333333),
        (1, 0x55555555),
    ):
        bits = (bits | (bits << shift)) & mask
    order = jnp.argsort(bits[:, 0] | (bits[:, 1] << 1))
    n = len(nodes)
    # Keep even the dropped scatter destinations unique for the fast solve.
    padding = jnp.arange(n, n + (-n % size), dtype=order.dtype)
    return jnp.concatenate((order, padding)).reshape(-1, size)


def grouped_gram(weights, indices, precision, rank, size):
    """Principal Gram blocks of sparse rows including repeated column indices.

    Compact each row into runs by spatial block. Each original entry contributes
    its weight times the summed row in its own block, keeping scratch linear
    in stencil width times block size even for overlapping PSF taps.
    """
    n = rank.size
    position = rank.at[indices].get(mode="fill", fill_value=n)
    position, weights = jax.lax.sort_key_val(position, weights, dimension=1)
    weights = jnp.where(position < n, weights, 0)
    group, offset = jnp.divmod(position, size)
    runs = jnp.cumsum(group[:, 1:] != group[:, :-1], axis=1)
    runs = jnp.pad(runs, ((0, 0), (1, 0)))
    rows = jnp.arange(len(weights))[:, None]
    local = jnp.zeros((*weights.shape, size), weights.dtype)
    local = local.at[rows, runs, offset].add(weights)
    products = (weights * precision[:, None])[..., None] * local[rows, runs]
    result = jnp.zeros((n + (-n % size), size), products.dtype)
    return result.at[position].add(products).reshape(-1, size, size)


def prior_blocks(prior, rank, size):
    """Within-block prior couplings. The full diagonal is supplied separately."""
    n = rank.size
    if isinstance(prior, GraphPrecision):
        left = rank[:, None]
        right = rank[prior.indices]
        weights = jnp.where(left // size == right // size, -prior.weights, 0)
        entries = jnp.zeros((n + (-n % size), size), weights.dtype)
        blocks = entries.at[left, right % size].add(weights).reshape(-1, size, size)
        return blocks + blocks.swapaxes(1, 2)
    if isinstance(prior, MLSPrecision):
        return sum(
            grouped_gram(row, prior.indices, jnp.ones(n, row.dtype), rank, size)
            for row in jnp.moveaxis(prior.rows, -1, 0)
        )
    return jnp.zeros(((n + size - 1) // size, size, size), prior.diagonal.dtype)
