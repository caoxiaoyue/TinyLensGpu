"""GPU source sweep with original-coordinate lens-light passive-set pivots."""

from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax import lax
from .. import gpu
from . import bridge

f32 = jnp.float32


def sym(a):
    return (a + a.T) * 0.5


class System(NamedTuple):
    """Source Gram A, cross term B with the whitened light basis, packed
    light triangular factor/inverse R, and two data projections f and g.
    R stores [R_high, R_low, inverse_high, inverse_low] in four FP32 planes.
    """

    A: jax.Array
    B: jax.Array
    R: jax.Array
    f: jax.Array
    g: jax.Array


class Inversion(NamedTuple):
    """x contains source pixels followed by the original MGE amplitudes.
    halfdet is 0.5*logdet(H_full). nbound is the peak trial set size.
    steps includes the signed predictor rounds on the anchor path.
    retry records 0 direct, 3 face correction, 2 free solve, or 1 wide solve.
    Never use x or halfdet for inference unless success is true.
    """

    x: jax.Array
    halfdet: jax.Array
    steps: jax.Array
    pivots: jax.Array
    kkt: jax.Array
    gap: jax.Array
    nbound: jax.Array
    success: jax.Array
    retry: jax.Array


@jax.default_matmul_precision("highest")
def assemble(design, reg, lam, data, noise, eps=1.0e-6, *, low=None):
    n = reg.shape[0]
    if (
        design.ndim != 2
        or reg.shape != (n, n)
        or not 0 < n <= 8192
        or data.shape != (design.shape[0],)
        or noise.shape != data.shape
    ):
        raise ValueError(
            "Expected [pixels, n + m], a square source prior and one image and noise vector"
        )
    if any(t.dtype != f32 for t in (design, reg, data, noise)):
        raise ValueError("The source kernel takes FP32 arrays.")
    F = design[:, :n] / noise[:, None]
    Q, R = bridge.basis(design[:, n:], noise, eps, low)
    y = data / noise
    A = F.T @ F + reg * lam
    f = F.T @ y
    B = F.T @ Q
    g = Q.T @ y
    return System(sym(A), B, R, f, g)


tiny = bridge.tiny


@jax.default_matmul_precision("highest")
def reduced(sys, refine=0):
    A, B, R, f, g = sys
    G, diag = bridge.inverse(A, 2)
    G = sym(G)
    V = G @ B
    p = G @ f
    for _ in range(refine):
        p = p + G @ gpu.residual(A, p, f, compensated=True)
        V = V + G @ (B - A @ V)
    S = jnp.eye(len(g), dtype=f32) - sym(B.T @ V)
    r = g - B.T @ p
    return G, V, p, S, r, diag


class State(NamedTuple):
    i: jax.Array
    mask: jax.Array
    s: jax.Array
    a: jax.Array
    t: jax.Array
    eta: jax.Array
    lam: jax.Array
    pivots: jax.Array
    peak: jax.Array
    ok: jax.Array
    changed: jax.Array


def update(k, I, s, a, t, eta, l, pivots, it, peak, ok, G, cap):
    d = lax.rsqrt(jnp.diag(G))
    add = s * d < -1.0e-5
    drop = l / d < -1.0e-5
    new = jnp.where(I, ~drop, add)
    nz = new.sum(dtype=jnp.int32)
    ok = ok & (it >= 0) & (nz <= cap)
    return State(
        k,
        new,
        jnp.where(I, 0.0, s),
        a,
        t,
        eta,
        l,
        pivots + it,
        jnp.maximum(nz, peak),
        ok,
        jnp.any(new != I),
    )


def step(state, sys, red, cap):
    G, V, p, S, r, _ = red
    mat, z, ids = bridge.pack(G, state.mask, V, p, cap)
    inv, _ = bridge.inverse(mat, 2)
    u = sym(inv) @ z
    w = z.T @ u
    m = len(r)
    a, t, eta, it = tiny(sys.R, sym(S + w[:m, :m]), r + w[:m, m], state.a)
    rhs = jnp.pad(t, (0, z.shape[1] - m)).at[m].set(-1.0)
    l = jnp.zeros_like(p).at[ids].set(u @ rhs, mode="drop", indices_are_sorted=True)
    s = p - V @ t + G @ l
    return update(
        state.i + 1,
        state.mask,
        s,
        a,
        t,
        eta,
        l,
        state.pivots,
        it,
        state.peak,
        state.ok,
        G,
        len(p),
    )


def pdas(sys, red, cap, max_steps):
    G, V, p, S, r, diag = red
    a, t, eta, it = tiny(sys.R, S, r)
    s = p - V @ t
    init = update(
        jnp.int32(0),
        jnp.zeros_like(s, dtype=bool),
        s,
        a,
        t,
        eta,
        jnp.zeros_like(p),
        jnp.int32(0),
        it,
        jnp.int32(0),
        jnp.bool_(True),
        G,
        len(p),
    )
    return lax.while_loop(
        lambda z: (z.i < max_steps) & z.ok & z.changed,
        lambda z: step(z, sys, red, cap), init,
    )


@jax.default_matmul_precision('highest')
def solve(sys):
    red = reduced(sys, refine=1)
    return audit(sys, red, pdas(sys, red, len(sys.f), 20))


def audit(sys, red, state, retry=0):
    A, B, R, f, g = sys
    G, V, p, S, r, diag = red
    s = jnp.maximum(state.s, 0.0)
    a, t, eta = state.a, state.t, state.eta
    gs = B @ t - gpu.residual(A, s, f, compensated=True)
    gz = t + (B.T @ s - g)
    d = lax.rsqrt(A.diagonal())
    U = R[0] * lax.rsqrt(jnp.sum(R[0] ** 2, axis=0))
    e = jnp.linalg.norm(R[0], axis=0)
    sres = jnp.minimum(s / d, gs * d)
    ares = jnp.minimum(a * e, U.T @ gz)
    scale = jnp.maximum(jnp.max(jnp.abs(f * d)), jnp.max(jnp.abs(U.T @ g)))
    kkt = jnp.maximum(jnp.max(abs(sres)), jnp.max(abs(ares))) / jnp.maximum(
        scale, 1.0e-20
    )
    # The tiny solve returns eta = R^-T * mu_l, with mu_l dual feasible
    # and a^T mu_l = 0. Full-space gap includes BOTH residual blocks.
    dual = jnp.where(s / d < gs * d, gs, 0.0)
    r0 = gs - dual
    err = gz - eta - V.T @ r0
    invS, diagS = gpu.sweep(S)
    gap = s @ dual + 0.5 * (r0 @ (G @ r0) + err @ (invS @ err))
    ld = jnp.log(diag).sum() + jnp.log(R[0].diagonal()).sum() + jnp.log(diagS).sum()
    y = jnp.concatenate([s, a])
    success = (
        state.ok
        & jnp.isfinite(ld)
        & jnp.all(jnp.isfinite(y))
        & jnp.all(a >= 0.0)
        & (kkt <= 2.0e-6)
        & (gap <= 2.0e-4)
        & (gap >= 0.0)
    )
    return Inversion(
        y, ld, state.i, state.pivots, kkt, gap, state.peak, success, jnp.int32(retry)
    )


