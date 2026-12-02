"""Shared finite-difference regularization stencils, factors, and edge weights.

Single source of truth for overflow-safe log-space geometric means, adaptive
edge-weight precomputation, 1D float64 square-root factors, 2D dense stencil
assembly, matrix-free 1st/2nd-order regularization matvecs, and exact stencil
diagonals shared across ``regularization.py``, ``pixelized_operator.py``,
``gmg_preconditioner.py``, and Probing-SLQ block factorizations.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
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
    scale_2d: Array | None = None,
) -> Array:
    """Apply ``scale_factor * D * Q0_1st_sym * D`` to a 2D ``(n, n)`` source array."""
    n = s_2d.shape[0]
    out_dtype = jnp.result_type(s_2d, scale_2d) if scale_2d is not None else s_2d.dtype
    if n <= 1:
        return jnp.zeros(s_2d.shape, dtype=out_dtype) * scale_factor

    d = None if scale_2d is None else scale_2d.astype(out_dtype)
    u = s_2d.astype(out_dtype) if d is None else d * s_2d.astype(out_dtype)

    dx = u[:, 1:] - u[:, :-1]
    out_x = jnp.zeros(s_2d.shape, dtype=out_dtype)
    out_x = (
        out_x.at[:, :-1].add(-dx)
        .at[:, 1:].add(dx)
        .at[:, 0].add(u[:, 0])
        .at[:, -1].add(u[:, -1])
    )

    dy = u[1:, :] - u[:-1, :]
    out_y = jnp.zeros(s_2d.shape, dtype=out_dtype)
    out_y = (
        out_y.at[:-1, :].add(-dy)
        .at[1:, :].add(dy)
        .at[0, :].add(u[0, :])
        .at[-1, :].add(u[-1, :])
    )

    out = out_x + out_y
    if d is not None:
        out = d * out
    return scale_factor * out


def second_order_matvec(
    s_2d: Array,
    scale_factor: Array,
    scale_2d: Array | None = None,
) -> Array:
    """Apply ``scale_factor * D * Q0_2nd_sym * D`` to a 2D ``(n, n)`` source array."""
    n = s_2d.shape[0]
    out_dtype = jnp.result_type(s_2d, scale_2d) if scale_2d is not None else s_2d.dtype
    if n <= 1:
        return jnp.zeros(s_2d.shape, dtype=out_dtype) * scale_factor

    d = None if scale_2d is None else scale_2d.astype(out_dtype)
    u = s_2d.astype(out_dtype) if d is None else d * s_2d.astype(out_dtype)

    out_x = jnp.zeros(s_2d.shape, dtype=out_dtype)
    dpx = u[:, 1] - u[:, 0]
    dnx = u[:, -1] - u[:, -2]
    out_x = (
        out_x.at[:, 0].add(u[:, 0] - dpx)
        .at[:, 1].add(dpx)
        .at[:, -2].add(-dnx)
        .at[:, -1].add(dnx + u[:, -1])
    )

    out_y = jnp.zeros(s_2d.shape, dtype=out_dtype)
    dpy = u[1, :] - u[0, :]
    dny = u[-1, :] - u[-2, :]
    out_y = (
        out_y.at[0, :].add(u[0, :] - dpy)
        .at[1, :].add(dpy)
        .at[-2, :].add(-dny)
        .at[-1, :].add(dny + u[-1, :])
    )

    if n > 2:
        cx = u[:, :-2] - 2.0 * u[:, 1:-1] + u[:, 2:]
        out_x = (
            out_x.at[:, :-2].add(cx)
            .at[:, 1:-1].add(-2.0 * cx)
            .at[:, 2:].add(cx)
        )
        cy = u[:-2, :] - 2.0 * u[1:-1, :] + u[2:, :]
        out_y = (
            out_y.at[:-2, :].add(cy)
            .at[1:-1, :].add(-2.0 * cy)
            .at[2:, :].add(cy)
        )

    out = out_x + out_y
    if d is not None:
        out = d * out
    return scale_factor * out


def first_order_diag(
    n: int,
    scale_factor: Array,
    scale_2d: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the 2D ``(n, n)`` diagonal of ``scale_factor * D * Q0_1st_sym * D``."""
    if dtype is None:
        work_dtype = scale_2d.dtype if scale_2d is not None else jnp.asarray(scale_factor).dtype
    else:
        work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else dtype
    if n <= 1:
        return jnp.zeros((n, n), dtype=work_dtype) * scale_factor

    diag_0 = jnp.full((n, n), 4.0, dtype=work_dtype)
    if scale_2d is not None:
        d = scale_2d.astype(work_dtype)
        diag_0 = d * (diag_0 * d)
    return scale_factor * diag_0


def second_order_diag(
    n: int,
    scale_factor: Array,
    scale_2d: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the 2D ``(n, n)`` diagonal of ``scale_factor * D * Q0_2nd_sym * D``."""
    if dtype is None:
        work_dtype = scale_2d.dtype if scale_2d is not None else jnp.asarray(scale_factor).dtype
    else:
        work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else dtype
    if n <= 1:
        return jnp.zeros((n, n), dtype=work_dtype) * scale_factor

    diag_1d = jnp.full((n,), 6.0, dtype=work_dtype).at[0].set(3.0).at[-1].set(3.0)
    diag_0 = diag_1d[None, :] + diag_1d[:, None]
    if scale_2d is not None:
        d = scale_2d.astype(work_dtype)
        diag_0 = d * (diag_0 * d)
    return scale_factor * diag_0


def reg_matvec_2d(
    s_2d: Array,
    reg_type: str,
    scale_2d: Array | None,
    scale_factor: Array,
) -> Array:
    """Apply ``scale_factor * R`` to a 2D ``(n, n)`` array for any FD order."""
    if reg_type == "zero-order":
        if scale_2d is None:
            return scale_factor * s_2d
        d = scale_2d.astype(jnp.result_type(s_2d, scale_2d))
        return scale_factor * (d * (d * s_2d.astype(d.dtype)))
    if reg_type == "first-order":
        return first_order_matvec(s_2d, scale_factor, scale_2d)
    if reg_type == "second-order":
        return second_order_matvec(s_2d, scale_factor, scale_2d)
    raise ValueError(f"Unsupported regularization type: {reg_type!r}")


def reg_diag_2d(
    n: int,
    reg_type: str,
    scale_2d: Array | None,
    scale_factor: Array,
    *,
    dtype=None,
) -> Array:
    """Return the exact 2D ``(n, n)`` diagonal of ``scale_factor * R``."""
    if reg_type == "zero-order":
        if dtype is None:
            work_dtype = (
                scale_2d.dtype if scale_2d is not None else jnp.asarray(scale_factor).dtype
            )
        else:
            work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else dtype
        if scale_2d is None:
            return scale_factor * jnp.ones((n, n), dtype=work_dtype)
        d = scale_2d.astype(work_dtype)
        return scale_factor * (d * d)
    if reg_type == "first-order":
        return first_order_diag(n, scale_factor, scale_2d, dtype=dtype)
    if reg_type == "second-order":
        return second_order_diag(n, scale_factor, scale_2d, dtype=dtype)
    raise ValueError(f"Unsupported regularization type: {reg_type!r}")


def make_1d_reg_factor_f64(n: int, reg_type: str) -> np.ndarray:
    """Exact symmetric 1D finite-difference square-root factor ``L`` in float64.

    Row dimensions satisfy ``n`` (zero-order), ``n + 1`` (first-order,
    ``n >= 2``), and ``n + 2`` (second-order, ``n >= 2``) so that
    ``T = L^T @ L`` has symmetric boundary anchoring and satisfies
    ``kron(I, L^T @ L) + kron(L^T @ L, I) == Q0_sym``. For ``n <= 1``,
    ``first-order`` and ``second-order`` return zero-valued ``(n, n)`` arrays.
    """
    n = int(n)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if reg_type not in ("zero-order", "first-order", "second-order"):
        raise ValueError(f"Unsupported regularization type: {reg_type!r}")
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if reg_type == "zero-order":
        return np.eye(n, dtype=np.float64) * np.sqrt(0.5)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)
    if reg_type == "first-order":
        L = np.zeros((n + 1, n), dtype=np.float64)
        L[0, 0] = 1.0
        idx = np.arange(n - 1)
        L[idx + 1, idx] = -1.0
        L[idx + 1, idx + 1] = 1.0
        L[n, n - 1] = 1.0
        return L
    # second-order
    L = np.zeros((n + 2, n), dtype=np.float64)
    L[0, 0] = 1.0
    L[1, 0] = -1.0
    L[1, 1] = 1.0
    if n > 2:
        idx = np.arange(n - 2)
        L[idx + 2, idx] = 1.0
        L[idx + 2, idx + 1] = -2.0
        L[idx + 2, idx + 2] = 1.0
    L[n, n - 2] = -1.0
    L[n, n - 1] = 1.0
    L[n + 1, n - 1] = 1.0
    return L


def build_dense_reg_2d(
    n: int,
    reg_type: str,
    scale_2d: Array | None,
    scale_factor: Array,
    *,
    dtype=None,
) -> Array:
    """Directly assemble symmetric PSD ``scale_factor * R`` of shape ``(n^2, n^2)``."""
    if reg_type not in ("zero-order", "first-order", "second-order"):
        raise ValueError(f"Unsupported regularization type: {reg_type!r}")
    if dtype is None:
        work_dtype = (
            scale_2d.dtype if scale_2d is not None else jnp.asarray(scale_factor).dtype
        )
    else:
        work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else dtype

    n2 = n * n
    if n == 0:
        return jnp.zeros((0, 0), dtype=work_dtype) * scale_factor
    if reg_type == "zero-order":
        if scale_2d is None:
            return scale_factor * jnp.eye(n2, dtype=work_dtype)
        d = scale_2d.reshape(n2).astype(work_dtype)
        return scale_factor * jnp.diag(d * d)
    if n <= 1:
        return jnp.zeros((n2, n2), dtype=work_dtype) * scale_factor

    L = make_1d_reg_factor_f64(n, reg_type)
    T = L.T @ L
    eye = np.eye(n, dtype=np.float64)
    Q0_np = np.kron(eye, T) + np.kron(T, eye)
    Q0 = jnp.asarray(Q0_np, dtype=work_dtype)
    if scale_2d is not None:
        d = scale_2d.reshape(n2).astype(work_dtype)
        Q0 = d[:, None] * Q0 * d[None, :]
    R = scale_factor * Q0
    return 0.5 * (R + R.T)


__all__ = [
    "AdaptiveEdgeWeights",
    "geom_mean2",
    "geom_mean3",
    "compute_adaptive_edge_weights",
    "make_1d_reg_factor_f64",
    "build_dense_reg_2d",
    "first_order_matvec",
    "second_order_matvec",
    "first_order_diag",
    "second_order_diag",
    "reg_matvec_2d",
    "reg_diag_2d",
]
