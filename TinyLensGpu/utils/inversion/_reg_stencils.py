"""Shared pure-JAX finite-difference regularization stencils and edge weights.

Single source of truth for overflow-safe log-space geometric means, adaptive
edge-weight precomputation, matrix-free 1st/2nd-order regularization matvecs,
and exact stencil diagonals shared across ``regularization.py``,
``pixelized_operator.py``, and ``gmg_preconditioner.py``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class AdaptiveEdgeWeights(NamedTuple):
    """Precomputed adaptive edge weights for finite-difference regularization.

    Fields unused by a given regularization order (or by uniform
    ``scale_2d is None`` priors) remain ``None`` so JAX PyTrees carry no
    redundant arrays.
    """

    w_x: Array | None = None    # zero-order: (n, n) scale_2d; first-order: (n, n - 1)
    w_y: Array | None = None    # first-order: (n - 1, n)
    w_x2: Array | None = None   # second-order full curvature: (n, n - 2)
    w_y2: Array | None = None   # second-order full curvature: (n - 2, n)
    w_x2n: Array | None = None  # second-order near-boundary: (n,)
    w_y2n: Array | None = None  # second-order near-boundary: (n,)


_UNIFORM_EDGE_WEIGHTS = AdaptiveEdgeWeights()


def geom_mean2(a: Array, b: Array) -> Array:
    """Overflow-safe geometric mean of two arrays computed in log-space.

    Computing ``sqrt(a * b)`` overflows float32 whenever ``a * b > 3.4e38``
    (e.g. ``scale > 1e19``) even though both inputs and the geometric mean are
    finite. Log-space ``exp(0.5 * (log(a) + log(b)))`` avoids intermediate
    overflow in both primal evaluation and reverse-mode differentiation.
    """
    return jnp.exp(
        0.5 * (jnp.log(jnp.maximum(a, 1e-30)) + jnp.log(jnp.maximum(b, 1e-30)))
    )


def geom_mean3(a: Array, b: Array, c: Array) -> Array:
    """Overflow-safe geometric mean of three arrays computed in log-space."""
    return jnp.exp(
        (
            jnp.log(jnp.maximum(a, 1e-30))
            + jnp.log(jnp.maximum(b, 1e-30))
            + jnp.log(jnp.maximum(c, 1e-30))
        )
        / 3.0
    )


def compute_adaptive_edge_weights(
    scale_2d: Array | None,
    reg_type: str,
) -> AdaptiveEdgeWeights:
    """Precompute adaptive edge weights for a 2D ``(n, n)`` scale map."""
    if reg_type not in ("zero-order", "first-order", "second-order"):
        raise ValueError(f"Unsupported regularization type: {reg_type!r}")
    if scale_2d is None:
        return _UNIFORM_EDGE_WEIGHTS
    n = scale_2d.shape[0]
    if reg_type == "zero-order":
        return AdaptiveEdgeWeights(w_x=scale_2d)
    if reg_type == "first-order":
        if n <= 1:
            return _UNIFORM_EDGE_WEIGHTS
        return AdaptiveEdgeWeights(
            w_x=geom_mean2(scale_2d[:, :-1], scale_2d[:, 1:]),
            w_y=geom_mean2(scale_2d[:-1, :], scale_2d[1:, :]),
        )
    # second-order
    if n <= 1:
        return _UNIFORM_EDGE_WEIGHTS
    w_x2 = (
        geom_mean3(scale_2d[:, :-2], scale_2d[:, 1:-1], scale_2d[:, 2:])
        if n > 2
        else None
    )
    w_y2 = (
        geom_mean3(scale_2d[:-2, :], scale_2d[1:-1, :], scale_2d[2:, :])
        if n > 2
        else None
    )
    w_x2n = geom_mean2(scale_2d[:, -2], scale_2d[:, -1])
    w_y2n = geom_mean2(scale_2d[-2, :], scale_2d[-1, :])
    return AdaptiveEdgeWeights(w_x2=w_x2, w_y2=w_y2, w_x2n=w_x2n, w_y2n=w_y2n)


def first_order_matvec(
    s_2d: Array,
    scale_factor: Array,
    w_x: Array | None = None,
    w_y: Array | None = None,
) -> Array:
    """Apply ``scale_factor * R_1st`` to a 2D ``(n, n)`` source array."""
    n = s_2d.shape[0]
    if n <= 1:
        return jnp.zeros_like(s_2d) * scale_factor
    weight_arrays = [w for w in (w_x, w_y) if w is not None]
    out_dtype = jnp.result_type(s_2d, *weight_arrays) if weight_arrays else s_2d.dtype

    dx = s_2d[:, 1:] - s_2d[:, :-1]
    if w_x is not None:
        dx = w_x * dx
    out_x = jnp.zeros(s_2d.shape, dtype=out_dtype)
    out_x = out_x.at[:, :-1].add(-dx).at[:, 1:].add(dx)
    out_x = out_x.at[:, -1].add(s_2d[:, -1])

    dy = s_2d[1:, :] - s_2d[:-1, :]
    if w_y is not None:
        dy = w_y * dy
    out_y = jnp.zeros(s_2d.shape, dtype=out_dtype)
    out_y = out_y.at[:-1, :].add(-dy).at[1:, :].add(dy)
    out_y = out_y.at[-1, :].add(s_2d[-1, :])
    return scale_factor * (out_x + out_y)


def second_order_matvec(
    s_2d: Array,
    scale_factor: Array,
    w_x2: Array | None = None,
    w_y2: Array | None = None,
    w_x2n: Array | None = None,
    w_y2n: Array | None = None,
) -> Array:
    """Apply ``scale_factor * R_2nd`` to a 2D ``(n, n)`` source array."""
    n = s_2d.shape[0]
    if n <= 1:
        return jnp.zeros_like(s_2d) * scale_factor
    weight_arrays = [w for w in (w_x2, w_y2, w_x2n, w_y2n) if w is not None]
    out_dtype = jnp.result_type(s_2d, *weight_arrays) if weight_arrays else s_2d.dtype

    out_x = jnp.zeros(s_2d.shape, dtype=out_dtype)
    out_y = jnp.zeros(s_2d.shape, dtype=out_dtype)

    dnx = s_2d[:, -1] - s_2d[:, -2]
    if w_x2n is not None:
        dnx = w_x2n * dnx
    out_x = out_x.at[:, -2].add(-dnx).at[:, -1].add(dnx + s_2d[:, -1])

    dny = s_2d[-1, :] - s_2d[-2, :]
    if w_y2n is not None:
        dny = w_y2n * dny
    out_y = out_y.at[-2, :].add(-dny).at[-1, :].add(dny + s_2d[-1, :])

    if n > 2:
        cx = s_2d[:, :-2] - 2.0 * s_2d[:, 1:-1] + s_2d[:, 2:]
        if w_x2 is not None:
            cx = w_x2 * cx
        out_x = (
            out_x.at[:, :-2].add(cx)
            .at[:, 1:-1].add(-2.0 * cx)
            .at[:, 2:].add(cx)
        )
        cy = s_2d[:-2, :] - 2.0 * s_2d[1:-1, :] + s_2d[2:, :]
        if w_y2 is not None:
            cy = w_y2 * cy
        out_y = (
            out_y.at[:-2, :].add(cy)
            .at[1:-1, :].add(-2.0 * cy)
            .at[2:, :].add(cy)
        )
    return scale_factor * (out_x + out_y)


def first_order_diag(
    n: int,
    scale_factor: Array,
    w_x: Array | None = None,
    w_y: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the 2D ``(n, n)`` diagonal of ``scale_factor * R_1st``."""
    weight_arrays = [w for w in (w_x, w_y) if w is not None]
    if dtype is None:
        work_dtype = (
            jnp.result_type(*weight_arrays)
            if weight_arrays
            else jnp.asarray(scale_factor).dtype
        )
    else:
        work_dtype = jnp.result_type(dtype, *weight_arrays) if weight_arrays else dtype
    if n <= 1:
        return jnp.zeros((n, n), dtype=work_dtype) * scale_factor

    wx = jnp.ones((n, n - 1), dtype=work_dtype) if w_x is None else w_x
    wy = jnp.ones((n - 1, n), dtype=work_dtype) if w_y is None else w_y
    dx = jnp.zeros((n, n), dtype=work_dtype).at[:, :-1].add(wx).at[:, 1:].add(wx)
    dx = dx.at[:, -1].add(1.0)
    dy = jnp.zeros((n, n), dtype=work_dtype).at[:-1, :].add(wy).at[1:, :].add(wy)
    dy = dy.at[-1, :].add(1.0)
    return scale_factor * (dx + dy)


def second_order_diag(
    n: int,
    scale_factor: Array,
    w_x2: Array | None = None,
    w_y2: Array | None = None,
    w_x2n: Array | None = None,
    w_y2n: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the 2D ``(n, n)`` diagonal of ``scale_factor * R_2nd``."""
    weight_arrays = [w for w in (w_x2, w_y2, w_x2n, w_y2n) if w is not None]
    if dtype is None:
        work_dtype = (
            jnp.result_type(*weight_arrays)
            if weight_arrays
            else jnp.asarray(scale_factor).dtype
        )
    else:
        work_dtype = jnp.result_type(dtype, *weight_arrays) if weight_arrays else dtype
    if n <= 1:
        return jnp.zeros((n, n), dtype=work_dtype) * scale_factor

    wxn = jnp.ones((n,), dtype=work_dtype) if w_x2n is None else w_x2n
    wyn = jnp.ones((n,), dtype=work_dtype) if w_y2n is None else w_y2n
    dx = jnp.zeros((n, n), dtype=work_dtype)
    dy = jnp.zeros((n, n), dtype=work_dtype)
    dx = dx.at[:, -2].add(wxn).at[:, -1].add(wxn + 1.0)
    dy = dy.at[-2, :].add(wyn).at[-1, :].add(wyn + 1.0)
    if n > 2:
        wx2 = jnp.ones((n, n - 2), dtype=work_dtype) if w_x2 is None else w_x2
        wy2 = jnp.ones((n - 2, n), dtype=work_dtype) if w_y2 is None else w_y2
        dx = (
            dx.at[:, :-2].add(wx2)
            .at[:, 1:-1].add(4.0 * wx2)
            .at[:, 2:].add(wx2)
        )
        dy = (
            dy.at[:-2, :].add(wy2)
            .at[1:-1, :].add(4.0 * wy2)
            .at[2:, :].add(wy2)
        )
    return scale_factor * (dx + dy)


def reg_matvec_2d(
    s_2d: Array,
    reg_type: str,
    weights: AdaptiveEdgeWeights | None,
    scale_factor: Array,
) -> Array:
    """Apply ``scale_factor * R`` to a 2D ``(n, n)`` array for any FD order."""
    ew = _UNIFORM_EDGE_WEIGHTS if weights is None else weights
    if reg_type == "zero-order":
        return scale_factor * (ew.w_x * s_2d if ew.w_x is not None else s_2d)
    if reg_type == "first-order":
        return first_order_matvec(s_2d, scale_factor, ew.w_x, ew.w_y)
    if reg_type == "second-order":
        return second_order_matvec(
            s_2d, scale_factor, ew.w_x2, ew.w_y2, ew.w_x2n, ew.w_y2n,
        )
    raise ValueError(f"Unsupported regularization type: {reg_type!r}")


def reg_diag_2d(
    n: int,
    reg_type: str,
    weights: AdaptiveEdgeWeights | None,
    scale_factor: Array,
    *,
    dtype=None,
) -> Array:
    """Return the exact 2D ``(n, n)`` diagonal of ``scale_factor * R``."""
    ew = _UNIFORM_EDGE_WEIGHTS if weights is None else weights
    if reg_type == "zero-order":
        work_dtype = (
            jnp.asarray(scale_factor).dtype if dtype is None else dtype
        )
        return scale_factor * (
            ew.w_x if ew.w_x is not None else jnp.ones((n, n), dtype=work_dtype)
        )
    if reg_type == "first-order":
        return first_order_diag(n, scale_factor, ew.w_x, ew.w_y, dtype=dtype)
    if reg_type == "second-order":
        return second_order_diag(
            n, scale_factor, ew.w_x2, ew.w_y2, ew.w_x2n, ew.w_y2n, dtype=dtype,
        )
    raise ValueError(f"Unsupported regularization type: {reg_type!r}")


__all__ = [
    "AdaptiveEdgeWeights",
    "geom_mean2",
    "geom_mean3",
    "compute_adaptive_edge_weights",
    "first_order_matvec",
    "second_order_matvec",
    "first_order_diag",
    "second_order_diag",
    "reg_matvec_2d",
    "reg_diag_2d",
]
