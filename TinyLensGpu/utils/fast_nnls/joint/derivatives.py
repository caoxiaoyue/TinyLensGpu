"""Branch-local KKT and full determinant derivatives for fixed data and noise."""
from typing import NamedTuple
from functools import partial
import jax
from jax import lax
import jax.numpy as jnp
from .. import gpu
from . import core as solve, bridge

class Inputs(NamedTuple):
    data_1d: jax.Array
    noise_1d: jax.Array
    eps_reg: float

def _base(m, design, reg, lam, low=None):
    """Expose Q, G and the light Schur complement to the analytic derivatives."""
    n = len(reg)
    noise = m.noise_1d
    F = design[:, :n] / noise[:, None]
    Q, R = bridge.basis(design[:, n:], noise, m.eps_reg, low)
    y = m.data_1d / noise
    A = solve.sym(F.T @ F + lam * reg)
    sys = solve.System(A, F.T @ Q, R, F.T @ y, Q.T @ y)
    red = solve.reduced(sys, 1)
    return sys, red, F, Q


def _full_gradient(sys, red, F, Q):
    # Full, unshifted log-determinant. In whitened coordinates C=I.
    G, V, _, S, _, _ = red
    J = solve.sym(gpu.sweep(S)[0])
    T = sys.R[2]
    U = (Q - F @ V) @ J
    WF = F @ G - U @ V.T
    WL = U @ T.T
    cov = solve.sym(G + (V @ J) @ V.T)
    return jnp.concatenate([WF, WL], axis=1), cov


def _tangent(m, sys, design, x, dM, dP, low=None):
    # Binding pixels are physically fixed at zero. Mask the corresponding
    # design columns before whitening, preserving the original positive cone.
    f = x > 0.0
    n = len(sys.f)
    fs, fl = f[:n], f[n:]
    M = design / m.noise_1d[:, None]
    F = M[:, :n] * fs
    Q, R = bridge.basis(
        design[:, n:] * fl, m.noise_1d, m.eps_reg, None if low is None else low * fl
    )
    T = R[2]
    A = jnp.where(fs[:, None] & fs[None, :], sys.A, jnp.eye(n, dtype=x.dtype))
    G = solve.sym(bridge.inverse(A, 2)[0])
    B = F.T @ Q
    V = G @ B
    V += G @ (B - A @ V)
    S = jnp.eye(len(fl), dtype=x.dtype) - solve.sym(B.T @ V)
    J = solve.sym(gpu.sweep(S)[0])
    residual = (m.data_1d - design @ x) / m.noise_1d
    dx_model = dM @ x
    rhs = dM.T @ residual
    rs = (rhs[:n] - F.T @ dx_model - dP @ x[:n]) * fs
    rl = T.T @ (rhs[n:] * fl) - Q.T @ dx_model
    raw = G @ rs
    raw += G @ (rs - A @ raw)
    dt = J @ (rl - B.T @ raw)
    ds = raw - V @ dt
    dl = T @ dt
    return jnp.where(f, jnp.concatenate([ds, dl]), 0.0)


def _equal_halves(a, low, n):
    """Exact duplicate columns paired one-to-one. No near-equality tolerance."""
    m = a.shape[1] - n
    if not m or m % 2:
        return jnp.bool_(False)
    k = n + m // 2
    equal = jnp.all(a[:, n:k] == a[:, k:])
    if low is not None:
        left, right = jnp.split(low, 2, axis=1)
        equal &= jnp.all(left == right)
    return equal


def _balance(x, n, equal):
    """Strict convexity and exchange symmetry force equal fluxes at equality."""
    if not (len(x) - n) or (len(x) - n) % 2:
        return x
    a, b = jnp.split(x[n:], 2)
    w = (a + b) * 0.5
    return jnp.concatenate([x[:n], jnp.where(equal, jnp.tile(w, 2), x[n:])])


def _even_design(dM, n, equal):
    """The odd perturbation has zero trace against the full determinant gradient."""
    if not (dM.shape[1] - n) or (dM.shape[1] - n) % 2:
        return dM
    a, b = jnp.split(dM[:, n:], 2, axis=1)
    even = jnp.tile(0.5 * (a + b), (1, 2))
    return jnp.concatenate([dM[:, :n], jnp.where(equal, even, dM[:, n:])], axis=1)


def _odd_response(m, a, low, x, dx, dM, n, equal):
    """Restore the odd part of the fixed-face differential for identical pairs.

    The odd eigenvalue is exactly eps. Its image and source response vanish,
    even when the separate flux derivatives are large.
    """
    if not (len(x) - n) or (len(x) - n) % 2:
        return dx
    l, r = jnp.split(dM[:, n:], 2, axis=1)
    pred = m.data_1d - a @ x
    if low is not None:
        pred = pred - low @ x[n:]
    delta = (r - l).T @ (pred / m.noise_1d)
    delta = jnp.where(x[n : n + len(delta)] > 0, delta * (0.5 / m.eps_reg), 0.0)
    even = _balance(dx, n, equal)
    combined = even[n:] + jnp.concatenate([-delta, delta])
    return jnp.concatenate([dx[:n], jnp.where(equal, combined, dx[n:])])


def _split_on_near_pairs(m, a, low, x):
    """Polish the envelope coefficients in the weak pair-difference directions.

    Holding both the source and pair sums fixed, solve
       .5 ||r0 - D h||^2 + eps ||h||^2,  -w <= h <= w,
    D=L2-L1, w=(a1+a2)/2, h=(a2-a1)/2. The step uses an upper spectral
    bound. With trace(D.T D) <= 2*eps the contraction factor is at most
    1/2. No regularization or image columns are changed.
    """
    if low is None or low.shape[1] % 2:
        return x
    m2 = low.shape[1] // 2
    n = len(x) - 2 * m2

    def adjust(values):
        a, low, x = values
        left, right = x[n : n + m2], x[n + m2 :]
        w = 0.5 * (right + left)
        h = 0.5 * (right - left)
        high = a[:, n:]
        lo1, lo2 = jnp.split(low, 2, axis=1)
        diff = (high[:, m2:] - high[:, :m2]) + (lo2 - lo1)
        D = diff / m.noise_1d[:, None]
        k = D.T @ D
        radius = jnp.trace(k)
        mu = 2.0 * m.eps_reg
        # The source image is common to both members of a pair.
        rx = (m.data_1d - a @ x - low @ x[n:]) / m.noise_1d + D @ h
        b = D.T @ rx
        step = 1.0 / (mu + radius)

        def improve(_, z):
            return jnp.clip(z + step * ((b - mu * z) - k @ z), -w, w)

        z = lax.fori_loop(0, 24, improve, h)
        polished = jnp.concatenate((x[:n], w - z, w + z))
        return jnp.where(radius <= mu, polished, x)

    return adjust((a, low, x))


def _envelope_residual(m, a, low, x, n):
    """Sum even/odd contributions before reduction to avoid a spurious
    derivative from separately accumulating a pair of exactly opposite rays."""
    if low is None or low.shape[1] % 2:
        return (m.data_1d - a @ x) / m.noise_1d
    l, r = jnp.split(a[:, n:], 2, axis=1)
    dl, dr = jnp.split(lax.stop_gradient(low), 2, axis=1)
    u, v = jnp.split(x[n:], 2)
    w, h = 0.5 * (u + v), 0.5 * (v - u)
    residual = m.data_1d - a[:, :n] @ x[:n]
    residual -= (l + r) @ w + (dl + dr) @ w
    residual -= ((r - l) + (dr - dl)) @ h
    return residual / m.noise_1d


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def attach(eps, paired, source_only, data, noise, a, reg, lam, log_lam, prior, low, valid, values):
    """Attach the analytic tangent to the audited CUDA values, not the iteration."""
    return values


@attach.defjvp
@jax.default_matmul_precision('highest')
def _jvp(eps, paired, source_only, primals, tangents):
    data, noise, a, reg, lam, _, _, low, valid, values = primals
    _, _, da, dr, dlam, dlog, dprior, *_ = tangents
    x = values[0]
    n = len(reg)
    m = Inputs(data, noise, eps)
    system, red, F, Q = _base(m, a, reg, lam, low)
    dM = da / noise[:, None]
    dP = lam * dr + dlam * reg
    equal = _equal_halves(a, low, n) if paired else False
    even = _even_design(dM, n, equal) if paired else dM
    if source_only:
        cov = red[0]  # inverse of source principal block
        dld = (even[:, :n] * (F @ cov)).sum() + .5 * (dP * cov).sum()
    else:
        W, cov = _full_gradient(system, red, F, Q)
        dld = (even * W).sum() + .5 * (dP * cov).sum()
    dx = _tangent(m, system, a, x, even, dP, low)
    if paired:
        dx = _odd_response(m, a, low, x, dx, dM, n, equal)
        envelope = _split_on_near_pairs(m, a, low, x)
        residual = _envelope_residual(m, a, low, envelope, n)
    else:
        envelope = x
        residual = data - a @ x
        if low is not None:
            residual -= low @ x[n:]
        residual /= noise
    strength = x[:n] @ dP @ x[:n]
    dlight = eps * (dx[n:] @ x[n:])
    dpenalty = strength + 2*(lam * (dx[:n] @ reg @ x[:n]) + (0 if source_only else dlight))
    dlp = dprior + n*dlog
    dscore = residual @ (even @ envelope) - .5*strength + .5*dlp - dld
    if source_only:
        # The joint envelope includes -eps*||a||²/2; undo its derivative.
        dscore += dlight
    guard = jnp.where(valid, 1., jnp.nan)
    return values, tuple(v*guard for v in (dx, dscore, dpenalty, dlp, 2*dld))


