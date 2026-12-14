"""Prior-whitened and paired SLQ for proposal-dependent source priors."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._slq_block_factors import (
    apply_cr_linv,
    apply_cr_linvT,
    cr_permutation,
    factor_cr,
    pair_second_order_rows,
)
from ._slq_exact_small import EXACT_SMALL_GRID_MAX_N
from ._slq_krylov import make_2d_probing_vectors, probing_slq_trace_log


class SourceLogdets(NamedTuple):
    prior: Array
    curvature: Array
    ratio: Array


def _prior_factor(bands, n):
    """Factor the current unit-strength precision without numerical damping."""
    rows = jax.vmap(jnp.diag)(bands.diagonal.reshape(n, n))
    for offset, band in enumerate(bands.horizontal, 1):
        i = jnp.arange(n - offset)
        rows = rows.at[:, i, i + offset].set(band)
        rows = rows.at[:, i + offset, i].set(band)
    if len(bands.vertical) == 1:
        lower = jax.vmap(jnp.diag)(bands.vertical[0])
    else:
        rows, lower, _ = pair_second_order_rows(rows, *bands.vertical)
    return factor_cr(rows, lower, allow_jitter=False)


def second_order_slq_method(dtype):
    """Single precision probes both operators without factoring the prior."""
    return "paired_slq" if dtype == jnp.float32 else "cyclic_reduction"


def source_slq(operator, diagonal, simulator, *, stride, steps, seed):
    """Compute scaled log determinants using the proposal's precision bands.

    Whiten the data by the prior and probe log(I + K) directly. This keeps
    weak data contributions even when adding them to the prior rounds away.
    Second-order float32 avoids unguarded factorization of a poorly conditioned
    prior by probing both diagonally equilibrated operators instead.
    """
    data = operator.data
    bands = data.regularization.scaled_bands
    n = operator.spec.grid_size
    if n <= EXACT_SMALL_GRID_MAX_N:
        # Preserve the tiny-grid exact limit without assembling the design.
        stride, steps = n, n * n
    probes = make_2d_probing_vectors(n, min(stride, n), seed=seed)
    dtype = bands.diagonal.dtype
    steps = min(steps, n * n)

    if len(bands.horizontal) == 2 and second_order_slq_method(dtype) == "paired_slq":
        return _paired_slq(operator, diagonal, jnp.asarray(probes, dtype=dtype), steps)

    if bands.horizontal:
        levels, last, pivots = _prior_factor(bands, n)
        prior = 2 * jnp.sum(jnp.log(pivots))
        # Preserve the physical sublattice colors through the CR permutation.
        pad = pivots.size - n * n
        perm = cr_permutation(pivots.size // last.shape[0], last.shape[0])
        # Keep the static gather out of XLA constant folding. On CUDA with
        # JAX 0.7.1 it can interleave distinct probes under jit(vmap).
        probes = np.ascontiguousarray(np.pad(probes, ((0, 0), (0, pad)))[:, perm])

        def to_source(v):
            return apply_cr_linvT(levels, last, v)[: n * n]

        def to_probe(v):
            return apply_cr_linv(levels, last, jnp.pad(v, (0, pad)))

    else:
        prior = jnp.sum(jnp.log(bands.diagonal))
        scale = jax.lax.rsqrt(bands.diagonal)

        def to_source(v):
            return scale * v

        to_probe = to_source

    prior += n * n * jnp.log(data.lambda_reg)
    inv_scale = data.regularization.inv_scale
    weight = jax.lax.rsqrt(data.lambda_reg)
    if inv_scale is not None:
        weight = weight * inv_scale

    def negative_data(v):
        image = simulator.apply_source_data_forward(weight * to_source(v), data)
        adjoint = simulator.apply_source_data_adjoint(image / data.noise_variance, data)
        return -to_probe(weight * adjoint)

    probes = jnp.asarray(probes, dtype=dtype)
    ratio = probing_slq_trace_log(negative_data, probes, steps, log_complement=True)
    return SourceLogdets(prior, prior + ratio, ratio)


def _paired_slq(operator, diagonal, probes, steps):
    data = operator.data
    bands = data.regularization.scaled_bands

    def correction(action, diag):
        scale = 1 / jnp.sqrt(diag)
        return probing_slq_trace_log(lambda x: scale * action(scale * x), probes, steps)

    prior_diagonal = data.lambda_reg * bands.diagonal
    # Global strength cancels within the normalized prior.
    prior_correction = correction(bands.matvec, bands.diagonal)
    posterior_correction = correction(operator.matvec, diagonal)
    prior = jnp.sum(jnp.log(prior_diagonal)) + prior_correction
    posterior = jnp.sum(jnp.log(diagonal)) + posterior_correction
    ratio = jnp.sum(jnp.log(diagonal / prior_diagonal)) + (
        posterior_correction - prior_correction
    )
    return SourceLogdets(prior, posterior, ratio)


def scattered_probes(n, count, seed):
    """Sample signed Walsh rows without forming the full Hadamard matrix.

    Each randomized block has identity empirical covariance when complete,
    even after dropping padding columns. Smaller budgets use nested prefixes.
    """
    rng = np.random.default_rng(seed)
    size = 1 << (int(n) - 1).bit_length()
    columns = np.arange(n, dtype=np.uint64)
    probes = np.empty((count, n), dtype=np.int8)
    for start in range(0, count, size):
        block = probes[start:start + size]
        signs = rng.choice([-1, 1], n)
        rows = rng.permutation(size)[:len(block)].astype(np.uint64)
        bits = rows[:, None] & columns
        parity = np.zeros_like(block)
        for _ in range(size.bit_length() - 1):
            parity ^= (bits & 1).astype(np.int8)
            bits >>= 1
        block[:] = signs * (1 - 2 * parity)
    return probes


def scattered_slq(operator, diagonal, probes, steps):
    """Probe both equilibrated precisions with the same fixed signs."""
    reg = operator.data.regularization
    probes = jnp.asarray(probes, dtype=diagonal.dtype)

    def logdet(action, diag):
        scale = jax.lax.rsqrt(diag)
        # log(I - residual) rejects nonpositive Ritz values instead of
        # flooring them. The diagonal contribution is exact.
        def residual(x):
            return x - scale * action(scale * x)

        return jnp.sum(jnp.log(diag)) + probing_slq_trace_log(
            residual, probes, min(steps, diagonal.size),
            sum_mode=False, log_complement=True,
        )

    prior = logdet(reg.prior_matvec, reg.prior_diagonal())
    prior += diagonal.size * jnp.log(operator.data.lambda_reg)
    # Avoid retaining a rendered stencil for each Lanczos step in the VJP.
    # For small problems keep the faster store-and-reuse path.
    action = operator.matvec
    if operator.data.weights.nbytes * steps > 1024**3:
        action = jax.checkpoint(action)
    curvature = logdet(action, diagonal)
    ratio = curvature - prior
    if reg.scale is not None:
        # Diagnostics follow dense amplitude coordinates z = D s.
        shift = 2 * jnp.log(reg.scale).sum()
        prior, curvature = prior - shift, curvature - shift
    return SourceLogdets(prior, curvature, ratio)
