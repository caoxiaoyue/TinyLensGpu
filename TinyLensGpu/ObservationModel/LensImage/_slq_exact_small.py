"""Exact determinant-lemma evaluation for tiny source grids and small supports."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax

EXACT_SMALL_GRID_MAX_N = 6
EXACT_ZERO_ORDER_MAX_DIM = EXACT_SMALL_GRID_MAX_N**2


def _product_and_roundoff(a: Array, b: Array) -> tuple[Array, Array]:
    # Split the significands so the two large products can cancel without
    # losing the difference between their discarded low bits.
    if a.dtype == jnp.float64:
        word, mask = jnp.uint64, jnp.uint64(0xffff_ffff_f800_0000)
    else:
        word, mask = jnp.uint32, jnp.uint32(0xffff_f000)
    a_high = lax.bitcast_convert_type(lax.bitcast_convert_type(a, word) & mask, a.dtype)
    b_high = lax.bitcast_convert_type(lax.bitcast_convert_type(b, word) & mask, b.dtype)
    a_low, b_low = a - a_high, b - b_high
    product = lax.optimization_barrier(a * b)
    roundoff = ((a_high * b_high - product) + a_high * b_low) + a_low * b_high
    return product, roundoff + a_low * b_low


def compress_ill_conditioned_design(design: Array) -> tuple[Array, Array, Array]:
    """Extract a thin design factor with compensated, complete-pivoting elimination."""
    matrix = lax.stop_gradient(design)
    n_rows, n_columns = matrix.shape
    width = min(n_rows, n_columns)
    rows, columns = jnp.arange(n_rows), jnp.arange(n_columns)
    lower = jnp.zeros((n_rows, width), dtype=matrix.dtype)
    eps = jnp.asarray(jnp.finfo(matrix.dtype).eps, dtype=matrix.dtype)

    def eliminate(i, state):
        matrix, error, lower, row_order, column_order = state
        trailing = (rows[:, None] >= i) & (columns[None, :] >= i)
        magnitude = jnp.abs(matrix)
        resolved = trailing & (magnitude > error)
        pivot_index = jnp.argmax(jnp.where(resolved, magnitude, jnp.where(trailing, -1.0, -2.0)))
        pivot_row, pivot_column = pivot_index // n_columns, pivot_index % n_columns
        has_pivot = resolved[pivot_row, pivot_column]
        row_swap = jnp.where(rows == i, pivot_row, jnp.where(rows == pivot_row, i, rows))
        col_swap = jnp.where(columns == i, pivot_column, jnp.where(columns == pivot_column, i, columns))
        matrix = matrix[row_swap][:, col_swap]
        error = error[row_swap][:, col_swap]
        lower = lower[row_swap]

        # End the factorization when every trailing entry can be explained
        # by accumulated roundoff. This folds dependent rows into L's weights.
        matrix = jnp.where(trailing & ~has_pivot, 0.0, matrix)
        error = jnp.where(trailing & ~has_pivot, 0.0, error)
        pivot_row_values = matrix[i]
        pivot_value = pivot_row_values[i]
        # Extract a common power of two before forming the products. The
        # subtraction uses the scaled pivot column, before dividing by the pivot.
        pivot, exponent = jnp.frexp(jnp.where(pivot_value != 0, pivot_value, 1.0))
        below = jnp.ldexp(jnp.where(rows > i, matrix[:, i], 0.0), -exponent)
        positive, positive_error = _product_and_roundoff(pivot, matrix)
        cross, cross_error = _product_and_roundoff(below[:, None], pivot_row_values[None, :])
        updated = ((positive - cross) + (positive_error - cross_error)) / pivot
        multiplier = below / pivot
        abs_multiplier = jnp.abs(multiplier)

        # Bound the perturbation of a - b*c/p using the previous local
        # errors in a, b, c and p. Compensation makes new product error
        # second order in eps, even when the updated entry nearly cancels.
        pivot_error = jnp.ldexp(error[i, i], -exponent)
        below_error = jnp.ldexp(jnp.where(rows > i, error[:, i], 0.0), -exponent)
        multiplier_error = (below_error + abs_multiplier * pivot_error) / (jnp.abs(pivot) - pivot_error)
        pivot_row_error = error[i]
        cross_size = abs_multiplier[:, None] * jnp.abs(pivot_row_values)
        update_error = (
            error + abs_multiplier[:, None] * pivot_row_error
            + multiplier_error[:, None] * (jnp.abs(pivot_row_values) + pivot_row_error)
            + 4.0 * eps * (jnp.abs(updated) + eps * (jnp.abs(matrix) + cross_size))
        )
        eliminate_row = (rows[:, None] > i) & (columns[None, :] >= i)
        clear_column = columns[None, :] == i
        matrix = jnp.where(eliminate_row, jnp.where(clear_column, 0.0, updated), matrix)
        error = jnp.where(eliminate_row, jnp.where(clear_column, 0.0, update_error), error)
        lower = lower.at[:, i].set(jnp.where(rows == i, 1.0, multiplier))
        return matrix, error, lower, row_order[row_swap], column_order[col_swap]

    upper, _, lower, row_order, column_order = lax.fori_loop(
        0, width, eliminate, (matrix, jnp.zeros_like(matrix), lower, rows, columns),
    )
    upper = upper[:width]
    rank = jnp.count_nonzero(jnp.diag(upper[:, :width]))
    q, triangular = jnp.linalg.qr(lower, mode="reduced")
    stable = jnp.matmul(triangular, upper[:, jnp.argsort(column_order)], precision="highest")
    return stable, rank, q[jnp.argsort(row_order)]


def with_projection_gradient(factor: Array, basis: Array, design: Array) -> Array:
    """Attach the projected design tangent to a factor without differentiating pivots."""
    # At the expansion point the columns lie in Q's span. Projecting
    # tangents into that span gives the logdet derivative without
    # differentiating the permutations or the roundoff compensation.
    projection = jnp.matmul(basis.T, design, precision="highest")
    return factor + (projection - lax.stop_gradient(projection))


def _small_design_singular_values(design: Array, whiten) -> Array:
    singular = jnp.linalg.svd(whiten(design), compute_uv=False)
    if singular.size < 2:
        return singular

    def compressed(_):
        factor, rank, basis = compress_ill_conditioned_design(design)
        factor = with_projection_gradient(factor, basis, design)
        values = jnp.linalg.svd(whiten(factor), compute_uv=False)
        return jnp.where(jnp.arange(singular.size) < rank, values, 0.0)

    # Select the stable factorization using the condition estimate. Its
    # pivots distinguish resolved directions from roundoff in prior steps.
    ambiguous = singular[-1] <= jnp.sqrt(jnp.finfo(singular.dtype).eps) * singular[0]
    return lax.cond(ambiguous, compressed, lambda _: singular, operand=None)


def exact_design_logdet(design: Array, whiten, log_lambda: Array) -> Array:
    """Evaluate exact ``log|I + (design @ prior^{-1} @ design^T) / lambda|``."""
    singular = _small_design_singular_values(design, whiten)
    zero = singular == 0
    safe = jnp.where(zero, 1.0, singular)
    # Evaluate log1p(s^2 / lambda) without forming the potentially overflowing
    # squared ratio. Zero modes contribute exactly zero and have finite AD.
    terms = jax.nn.softplus(2.0 * jnp.log(safe) - log_lambda)
    return jnp.sum(jnp.where(zero, 0.0, terms))


__all__ = [
    "EXACT_SMALL_GRID_MAX_N",
    "EXACT_ZERO_ORDER_MAX_DIM",
    "compress_ill_conditioned_design",
    "exact_design_logdet",
    "with_projection_gradient",
]
