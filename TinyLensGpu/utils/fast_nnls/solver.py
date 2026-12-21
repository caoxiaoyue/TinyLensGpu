"""Solver for dense SPD NNLS, in original solve coordinates.

No input-dependent state across proposals. The CUDA and plain JAX paths use
the same diagonally scaled Douglas--Rachford iteration. The custom first
derivatives in derivatives.py are independent of the number of iterations.
"""

from typing import NamedTuple
import math
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib import import_module

import jax
from jax import lax
import jax.numpy as jnp
import jax.scipy.linalg as jsl


def _local(name):
    return import_module("." + name, __package__)


@dataclass(frozen=True)
class Options:
    """Static controls. Pass via a closure or static_argnames in jax.jit.

    paired uses two simultaneous CUDA factorizations. grouped batches four
    panels using FP32 throughout. blocked uses mixed-precision iteration
    updates with the same grouping. cuda retains JAX
    Cholesky for the evidence term. jax uses no custom calls. Tolerance
    bounds the scaled KKT residual, max_gap the estimated MAP loss in nats.
    The initial iteration budget is epochs * epoch, plus up to extra epochs.
    """

    backend: str = "paired"  # paired, grouped, blocked, cuda (library logdet), or jax
    warm: int = 24
    epoch: int = 24
    epochs: int = 3
    extra: int = 80
    relax: float = 1.8
    penalty: float = 0.20
    floor: float = 0.00035
    metric_power: float = 0.5
    tolerance: float = 2.0e-6
    max_gap: float | None = 2.0e-4
    precise: bool | str = True  # True: local FP64, "compensated": only FP32
    store_tri_inverse: bool = True
    logdet_pivot_max: float | None = None
    accelerate: str = "restart"
    fused: bool = True
    inner_chunk: int | None = 2
    unroll: int = 8
    polish: int = 3

    def __post_init__(self):
        if type(self.precise) is not bool and self.precise != "compensated":
            raise ValueError("precise must be bool or 'compensated'")
        if self.backend == "jax" and self.precise == "compensated":
            raise ValueError("compensated FP32 residuals require CUDA")
        if self.logdet_pivot_max is not None and not (
            math.isfinite(self.logdet_pivot_max) and self.logdet_pivot_max >= 1.0
        ):
            raise ValueError("logdet_pivot_max must be >= 1 or None")
        if self.backend not in ("paired", "grouped", "blocked", "cuda", "jax"):
            raise ValueError("backend must be paired, grouped, blocked, cuda or jax")
        if self.accelerate not in ("none", "damped", "secant", "nesterov", "restart"):
            raise ValueError("unknown acceleration mode")
        for name in (
            "warm",
            "epoch",
            "epochs",
            "extra",
            "polish",
            "unroll",
            "inner_chunk",
        ):
            value = getattr(self, name)
            if name == "inner_chunk" and value is None:
                continue
            low = 1 if name in ("epoch", "unroll", "inner_chunk") else 0
            if type(value) is not int or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")
        if self.fused and self.backend != "jax" and max(self.epoch, self.warm) > 512:
            raise ValueError("fused epochs and predictors support at most 512 steps")
        if not 0.0 < self.relax < 2.0:
            raise ValueError("DR relaxation must lie strictly between 0 and 2")
        for name in ("penalty", "floor", "tolerance", "max_gap"):
            value = getattr(self, name)
            if name == "max_gap" and value is None:
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.metric_power <= 1.0:
            raise ValueError("metric_power must be in [0,1]")


# Shorter epochs allow an earlier certificate on ordinary posterior samples.
# Preserve the tolerances and at least the original 1,992-step tail budget.
FP32 = Options(backend="grouped", warm=20, epoch=20, extra=97, precise="compensated")


class Info(NamedTuple):
    """Per-system diagnostics. gap_bound is +inf when disabled.

    The duality expression is an upper bound in exact arithmetic, a numerical
    estimate in floating point. iterations excludes the predictor and polish.
    """

    iterations: jax.Array
    kkt: jax.Array
    projected_norm: jax.Array
    gap_bound: jax.Array
    converged: jax.Array
    refactored: jax.Array


def _metric(h, b, opts):
    """A short scaled FISTA pass estimates local primal and dual margins."""
    d = lax.rsqrt(jnp.diag(h))
    w = d / (jnp.abs(h) @ d)

    def step(i, state):
        x, y = state
        z = jnp.maximum(y + (1.2 * w) * (b - h @ y), 0.0)
        return z, z + (i / (i + 3.0)) * (z - x)

    z = jnp.zeros_like(b)
    if opts.fused and opts.backend != "jax" and opts.warm >= 2:
        evolve = _local("gpu").evolve

        est = evolve(h, b, w * 1.2, opts.warm, predictor=True)
    else:
        est, _ = lax.fori_loop(0, opts.warm, step, (z, z), unroll=opts.unroll)
    x = est / d
    g = jnp.maximum((h @ est - b) * d, 0.0)
    scale = jnp.maximum(jnp.max(jnp.abs(b * d)), jnp.finfo(b.dtype).tiny ** 0.5)
    floor = scale * opts.floor
    ratio = ((g + floor) / (x + floor)) ** opts.metric_power
    rho = opts.penalty * jnp.clip(ratio, 0.05, 10.0)
    return d, lax.rsqrt(rho) * d, est, w, scale


def _factors(h, inv_d, opts):
    backend = opts.backend
    # The shift only defines the iteration matrix, never the objective or score.
    a = (h * inv_d[:, None]) * inv_d
    a = (a + a.T) * 0.5 + jnp.eye(h.shape[0], dtype=h.dtype)
    if backend in ("paired", "grouped", "blocked", "cuda"):
        sweep = _local("gpu").sweep

        if backend in ("blocked", "grouped"):
            m, chol, tri = sweep(
                a, h, tri_inv=True, blocked=True, fp32_panels=backend == "grouped"
            )
            return (
                m,
                chol,
                tri if opts.store_tri_inverse and opts.max_gap is not None else None,
            )
        if backend == "paired":
            if opts.store_tri_inverse and opts.max_gap is not None:
                return sweep(a, h, tri_inv=True)
            return *sweep(a, h), None
        return sweep(a)[0], jnp.linalg.cholesky(h), None
    if backend != "jax":
        raise ValueError(backend)
    y = jsl.solve_triangular(
        jnp.linalg.cholesky(a), jnp.eye(len(inv_d), dtype=h.dtype), lower=True
    )
    return y.T @ y, jnp.linalg.cholesky(h), None


def _residual(h, x, b, opts):
    if not opts.precise or h.dtype == jnp.float64:
        return b - h @ x
    if opts.backend == "jax":
        residual64 = _local("precision").residual64

        return residual64(h, x, b)
    residual = _local("gpu").residual

    return residual(h, x, b, compensated=opts.precise == "compensated")


def _epoch(h, b, m, d, u, opts, *, refine=False):
    """Change origin at each epoch to limit error from a stored inverse.

    In scaled coordinates let K=inv(I+D^-1 H D^-1), c=D^-1 b, and
    R(u)=K(c+abs(u))-relu(u). Use delta relative to a fixed u rather
    than repeatedly forming the large, cancellation-prone K c term.
    """
    positive = jnp.maximum(u, 0.0)
    negative = jnp.minimum(u, 0.0)
    r = _residual(h, d * positive, b, opts) if refine else b - h @ (d * positive)
    drive = m @ (d * r - negative)
    if opts.fused and opts.backend != "jax" and opts.epoch >= 2:
        gpu = _local("gpu")
        evolve = gpu.evolve_half if opts.backend == "blocked" else gpu.evolve

        return u + evolve(m, drive, u, opts.epoch, alpha=opts.relax)

    def step(_, delta):
        dp = jnp.maximum(delta + negative, -positive)
        return delta + opts.relax * (drive + m @ (2 * dp - delta) - dp)

    # First update is known because delta=0.
    delta = lax.fori_loop(1, opts.epoch, step, opts.relax * drive, unroll=opts.unroll)
    return u + delta


def _diagnostics(h, b, x, d, scale, chol, tri, opts):
    g = -_residual(h, x, b, opts)
    p = x / d
    r = jnp.minimum(p, g * d)
    norm = jnp.maximum(jnp.max(jnp.abs(p)), scale)
    kkt = jnp.max(jnp.abs(r)) / norm
    gap = jnp.asarray(jnp.inf, dtype=h.dtype)
    if opts.max_gap is not None:
        # For any feasible dual u, the primal minus dual objective is
        # x.u + 0.5 ||L^-1(g-u)||^2. A numerical estimate in floating point.
        dual = jnp.where(g * d > p, g, 0.0)
        if tri is not None:
            v = tri.T @ (g - dual)
        elif opts.backend == "jax":
            v = jsl.solve_triangular(chol, g - dual, lower=True)
        else:
            forward = _local("gpu").forward

            v = forward(chol, g - dual)
        gap = x @ dual + 0.5 * (v @ v)
    return kkt, jnp.linalg.norm(r), gap


@jax.default_matmul_precision("highest")
def _solve(h, b, opts, *, save_inverse=False):
    """Minimize 0.5 x.T H x - b.T x for x>=0. vmap this over proposals.

    Returns x, the *full, unshifted* Cholesky factor and solver diagnostics.
    """
    original = h
    h = (h + h.T) * 0.5
    diag_inv, d, est, w, scale = _metric(h, b, opts)
    m, chol, tri = _factors(h, d, opts)

    def advance(_, u):
        return _epoch(h, b, m, d, u, opts)

    u = lax.fori_loop(0, opts.epochs, advance, est / d)

    def check(u):
        x = jnp.maximum(u, 0.0) * d
        x = lax.fori_loop(
            0,
            opts.polish,
            lambda i, v: jnp.maximum(v + w * (b - h @ v), 0.0),
            x,
            unroll=True,
        )
        return x, *_diagnostics(h, b, x, diag_inv, scale, chol, tri, opts)

    def body(state):
        i, u, previous, history, *_ = state
        step = _epoch(h, b, m, d, u, opts, refine=True)
        diff = step - u
        next_history = diff
        if opts.accelerate == "restart":
            # A sign reversal between map displacement and iterate motion
            # suggests overshoot. Forget the momentum and start a new run.
            reverse = (diff @ (step - previous)) < 0.0
            age = jnp.where(reverse | (i == 0), jnp.int32(0), history + 1)
            momentum = age / (age + 2.0)
            next_history = age
        elif opts.accelerate == "secant":
            delta = history - diff
            denom = delta @ delta
            q = jnp.clip(
                (delta @ diff) / jnp.maximum(denom, jnp.finfo(b.dtype).tiny), -0.5, 2.0
            )
            momentum = jnp.where(i > 0, q, 0.0)
        elif opts.accelerate == "nesterov":
            momentum = i / (i + 3.0)
        elif opts.accelerate == "damped":
            momentum = jnp.minimum(i / (i + 2.0), 0.65)
        elif opts.accelerate == "none":
            momentum = 0.0
        else:
            raise ValueError(opts.accelerate)
        # Use extrapolation only as a starting point. Test the unextrapolated
        # step and revert to plain splitting on very long tails.
        limit = 60 if opts.accelerate == "restart" else 20
        momentum = jnp.where(i < limit, momentum, 0.0)
        start = step + momentum * (step - previous)
        return i + 1, start, step, next_history, *check(step)

    def cond(state):
        i, _, _, _, _, kkt, _, gap = state
        return (i < opts.extra) & ((kkt > opts.tolerance) | (gap > gap_limit))

    gap_limit = jnp.inf if opts.max_gap is None else opts.max_gap
    history = jnp.int32(0) if opts.accelerate == "restart" else jnp.zeros_like(u)
    state = (jnp.int32(0), u, u, history, *check(u))
    if opts.extra:
        state = lax.while_loop(cond, body, state)
    i, _, _, _, x, kkt, projected_norm, gap = state
    diag = jnp.diag(chol)
    good = (
        (gap <= gap_limit)
        & (kkt <= opts.tolerance)
        & jnp.isfinite(projected_norm)
        & jnp.all(jnp.isfinite(x))
        & jnp.all(jnp.isfinite(diag) & (diag > 0))
    )
    redo = jnp.asarray(False)
    if opts.logdet_pivot_max is not None and h.dtype == jnp.float32:
        # Optional precision upgrade for weak regularization. The dual test
        # has already used the original factor, so this cannot rescue an
        # invalid solve or change x. It only changes the returned factor.
        maybe_redo = _local("precision").maybe_redo

        redo = jnp.any(jnp.diag(h) > opts.logdet_pivot_max * jnp.square(diag))
        chol = maybe_redo(original, chol, redo)
        good = good & jnp.all(jnp.isfinite(jnp.diag(chol)) & (jnp.diag(chol) > 0))
    result = (
        x,
        chol,
        Info((opts.epochs + i) * opts.epoch, kkt, projected_norm, gap, good, redo),
    )
    # The CUDA sweep already produced L^-T for the gap certificate. Keep it
    # across the inner vmap only when differentiating the scalar logdet.
    return (*result, tri if save_inverse else None)


@lru_cache(maxsize=32)
def _subbatch_solver(opts, save_inverse):
    """Split vmap *inside* the solve, leaving proposal assembly unchanged."""

    one = partial(_solve, opts=opts, save_inverse=save_inverse)

    @jax.custom_batching.custom_vmap
    def inner(h, b):
        return one(h, b)

    @inner.def_vmap
    def rule(size, flags, h, b):
        if not flags[0]:
            h = jnp.broadcast_to(h, (size,) + h.shape)
        if not flags[1]:
            b = jnp.broadcast_to(b, (size,) + b.shape)
        if size <= opts.inner_chunk:
            result = jax.vmap(one)(h, b)
        else:
            result = lax.map(lambda hb: one(*hb), (h, b), batch_size=opts.inner_chunk)
        return result, jax.tree.map(lambda _: True, result)

    return inner


def _inputs(h, b, opts):
    if h.ndim != 2 or b.ndim != 1 or h.shape != (b.size, b.size) or b.size == 0:
        raise ValueError("Expected H of shape (n,n) and b of shape (n,) with n>0")
    if h.dtype != b.dtype or h.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("H and b must use the same floating type (float32 or float64)")
    if h.dtype == jnp.float64 and (opts.backend != "jax" or not jax.config.x64_enabled):
        raise TypeError("float64 requires backend='jax' and JAX_ENABLE_X64=1")
    if opts.backend != "jax" and b.size > 8192:
        raise ValueError("CUDA solver supports at most 8192 unknowns")
    return jnp.asarray(h), jnp.asarray(b)


def _raw_solve(h, b, opts, *, save_inverse=False):
    if opts.inner_chunk and h.shape[0] >= 1800:
        return _subbatch_solver(opts, save_inverse)(h, b)
    return _solve(h, b, opts, save_inverse=save_inverse)


def _second_output(h, b, x, factor, opts, output):
    if output == "dual":
        g = -_residual((h + h.T) * 0.5, x, b, opts)
        return jnp.where(x == 0, jnp.maximum(g, 0.0), 0.0)
    if output == "logdet":
        return jnp.sum(jnp.log(jnp.diag(factor)))
    return factor


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _differentiable(h, b, opts, output):
    x, factor, info, _ = _raw_solve(h, b, opts)
    return x, _second_output(h, b, x, factor, opts, output), info


@_differentiable.defjvp
@jax.default_matmul_precision("highest")
def _solve_jvp(opts, output, primals, tangents):
    return _local("derivatives").solve_jvp(opts, output, primals, tangents)


def solve(h, b, opts=FP32):
    """Return x, full Cholesky L and info for min 0.5*x.T@H@x - b.T@x, x>=0.

    The symmetric part of H defines the SPD quadratic. Check info.converged
    even for a finite iterate. Use jax.vmap for batches. First derivatives
    use the free principal system for x, with a one-sided choice at ties.
    """
    return _differentiable(*_inputs(h, b, opts), opts, "factor")


def solve_logdet(h, b, opts=FP32):
    """Return x, 0.5*logdet(H) and info, reusing the CUDA sweep for AD.

    The derivative of the determinant always uses the entire SPD matrix,
    including rows where the constrained solution is zero. For a minimized
    energy, apply stop_gradient only to x inside that energy.
    """
    return _differentiable(*_inputs(h, b, opts), opts, "logdet")
