"""Luminosity strengths in the row order of difference_rows_2d."""

import jax.numpy as jnp


def _axis_strengths(d, order):
    """Geometric means of squared amplitude factors along the leading axis."""
    values = d[:1] ** 2, d[-1:] ** 2
    edges = d[:-1] * d[1:]
    if order == "first-order":
        return values[0], edges, values[1]
    if order == "second-order":
        # Work in logs to avoid forming the product of three large strengths.
        log_d = jnp.log(d)
        curvature = jnp.exp((2 / 3) * (log_d[:-2] + log_d[1:-1] + log_d[2:]))
        return values[0], edges[:1], curvature, edges[-1:], values[1]
    raise ValueError(f"Unsupported difference order: {order!r}")


def derivative_strengths(d, order):
    """Return one strength per horizontal and vertical difference or anchor."""
    return tuple(w.T for w in _axis_strengths(d.T, order)) + _axis_strengths(d, order)
