"""Shared symmetric-boundary finite-difference congruence stencils and factors.

Single source of truth for 1D float64 square-root factors, 2D dense stencil
assembly, matrix-free 1st/2nd-order congruence matvecs (``D Q0_sym D``), and
exact stencil diagonals shared across ``regularization.py``,
``pixelized_operator.py``, ``gmg_preconditioner.py``, and Probing-SLQ block
factorizations. All stencils use unit pixel spacing on the ``(n, n)`` grid.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


def _axis_rows(u, reg_type):
    """Factor rows along axis zero, for both NumPy basis and JAX source arrays."""
    if reg_type == "first-order":
        return u[:1], u[1:] - u[:-1], u[-1:]
    if reg_type == "second-order":
        # At n=2 the same slope is anchored independently at each end.
        return (
            u[:1],
            u[1:2] - u[:1],
            u[:-2] - 2 * u[1:-1] + u[2:],
            u[-1:] - u[-2:-1],
            u[-1:],
        )
    raise ValueError(f"Unsupported difference order: {reg_type!r}")


def difference_rows_2d(u: Array, reg_type: str) -> tuple[Array, ...]:
    """Horizontal then vertical factor rows, preserving optional trailing columns."""
    horizontal = _axis_rows(u.swapaxes(0, 1), reg_type)
    return tuple(row.swapaxes(0, 1) for row in horizontal) + _axis_rows(u, reg_type)


def _difference_matvec(s, reg_type, scale):
    """Apply the factor and its adjoint without assembling either matrix."""
    u = s if scale is None else scale * s
    if u.shape[0] <= 1:
        return jnp.zeros_like(u)

    def factor(values):
        return difference_rows_2d(values, reg_type)

    (out,) = jax.linear_transpose(factor, u)(factor(u))
    return out if scale is None else scale * out


def first_order_matvec(s_2d: Array, scale_2d: Array | None = None) -> Array:
    """Apply the node-weighted first-order precision."""
    return _difference_matvec(s_2d, "first-order", scale_2d)


def second_order_matvec(s_2d: Array, scale_2d: Array | None = None) -> Array:
    """Apply the node-weighted second-order precision."""
    return _difference_matvec(s_2d, "second-order", scale_2d)


def first_order_diag(
    n: int,
    scale_2d: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the 2D ``(n, n)`` diagonal of ``D * Q0_1st_sym * D``."""
    if dtype is None:
        work_dtype = scale_2d.dtype if scale_2d is not None else jnp.float32
    else:
        work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else jnp.dtype(dtype)
    if n <= 1:
        return jnp.zeros((n, n), dtype=work_dtype)

    diag_0 = jnp.full((n, n), 4.0, dtype=work_dtype)
    if scale_2d is not None:
        d = scale_2d.astype(work_dtype)
        diag_0 = d * (diag_0 * d)
    return diag_0


def second_order_diag(
    n: int,
    scale_2d: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the 2D ``(n, n)`` diagonal of ``D * Q0_2nd_sym * D``."""
    if dtype is None:
        work_dtype = scale_2d.dtype if scale_2d is not None else jnp.float32
    else:
        work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else jnp.dtype(dtype)
    if n <= 1:
        return jnp.zeros((n, n), dtype=work_dtype)

    diag_1d = jnp.full((n,), 6.0, dtype=work_dtype).at[0].set(3.0).at[-1].set(3.0)
    diag_0 = diag_1d[None, :] + diag_1d[:, None]
    if scale_2d is not None:
        d = scale_2d.astype(work_dtype)
        diag_0 = d * (diag_0 * d)
    return diag_0


def reg_matvec_2d(
    s_2d: Array,
    reg_type: str,
    scale_2d: Array | None = None,
) -> Array:
    """Apply ``R = D * Q0_sym * D`` to a 2D ``(n, n)`` array for any FD order."""
    if reg_type == "zero-order":
        if scale_2d is None:
            return s_2d
        d = scale_2d.astype(jnp.result_type(s_2d, scale_2d))
        return d * (d * s_2d.astype(d.dtype))
    if reg_type == "first-order":
        return first_order_matvec(s_2d, scale_2d)
    if reg_type == "second-order":
        return second_order_matvec(s_2d, scale_2d)
    raise ValueError(f"Unsupported regularization type: {reg_type!r}")


def reg_diag_2d(
    n: int,
    reg_type: str,
    scale_2d: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Return the exact 2D ``(n, n)`` diagonal of ``R = D * Q0_sym * D``."""
    if reg_type == "zero-order":
        if dtype is None:
            work_dtype = scale_2d.dtype if scale_2d is not None else jnp.float32
        else:
            work_dtype = (
                jnp.result_type(dtype, scale_2d) if scale_2d is not None else jnp.dtype(dtype)
            )
        if scale_2d is None:
            return jnp.ones((n, n), dtype=work_dtype)
        d = scale_2d.astype(work_dtype)
        return d * d
    if reg_type == "first-order":
        return first_order_diag(n, scale_2d, dtype=dtype)
    if reg_type == "second-order":
        return second_order_diag(n, scale_2d, dtype=dtype)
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
    return np.concatenate(_axis_rows(np.eye(n, dtype=np.float64), reg_type))


def build_dense_reg_2d(
    n: int,
    reg_type: str,
    scale_2d: Array | None = None,
    *,
    dtype=None,
) -> Array:
    """Directly assemble symmetric PSD ``R = D * Q0_sym * D`` of shape ``(n^2, n^2)``."""
    if reg_type not in ("zero-order", "first-order", "second-order"):
        raise ValueError(f"Unsupported regularization type: {reg_type!r}")
    if dtype is None:
        work_dtype = scale_2d.dtype if scale_2d is not None else jnp.float32
    else:
        work_dtype = jnp.result_type(dtype, scale_2d) if scale_2d is not None else jnp.dtype(dtype)

    n2 = n * n
    if n == 0:
        return jnp.zeros((0, 0), dtype=work_dtype)
    if reg_type == "zero-order":
        if scale_2d is None:
            return jnp.eye(n2, dtype=work_dtype)
        d = scale_2d.reshape(n2).astype(work_dtype)
        return jnp.diag(d * d)
    if n <= 1:
        return jnp.zeros((n2, n2), dtype=work_dtype)

    L = make_1d_reg_factor_f64(n, reg_type)
    T = L.T @ L
    eye = np.eye(n, dtype=np.float64)
    Q0_np = np.kron(eye, T) + np.kron(T, eye)
    Q0 = jnp.asarray(Q0_np, dtype=work_dtype)
    if scale_2d is not None:
        d = scale_2d.reshape(n2).astype(work_dtype)
        Q0 = d[:, None] * Q0 * d[None, :]
    return 0.5 * (Q0 + Q0.T)


__all__ = [
    "make_1d_reg_factor_f64",
    "build_dense_reg_2d",
    "first_order_matvec",
    "second_order_matvec",
    "first_order_diag",
    "second_order_diag",
    "reg_matvec_2d",
    "reg_diag_2d",
]


def weighted_precision_bands(factor, weights):
    """Accumulate diagonal and upper bands of L.T W L for both axes.

    Only the nonzero row products of the static 1D factor are gathered.
    The dynamic row weights and resulting bands require linear storage.
    """
    n = factor.shape[1]
    half = len(weights) // 2
    horizontal = jnp.concatenate(weights[:half], axis=1).T
    vertical = jnp.concatenate(weights[half:], axis=0)
    bands = []
    for step in range(factor.shape[0] - n + 1):
        products = factor[:, :n - step] * factor[:, step:]
        rows, nodes = np.nonzero(products)
        coefficients = jnp.asarray(products[rows, nodes], dtype=horizontal.dtype)

        def accumulate(w):
            result = jnp.zeros((n, n), dtype=w.dtype)
            return result.at[nodes].add(coefficients[:, None] * w[rows])

        x, y = accumulate(horizontal).T, accumulate(vertical)
        if step == 0:
            diagonal = (x + y).ravel()
        else:
            bands.extend(((step, x.ravel()), (step * n, y.ravel())))
    return diagonal, tuple(bands)


def precision_block(diagonal, bands, pixels):
    """Select a principal submatrix, retaining rows crossing block boundaries."""
    distance = pixels[None, :] - pixels[:, None]
    block = jnp.diag(diagonal[pixels])
    for offset, band in bands:
        upper = jnp.where(distance == offset, band[pixels, None], 0)
        block = block + (upper + upper.T)
    return block
