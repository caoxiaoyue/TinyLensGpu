"""Predict source bounds, then solve exact zero or free principal systems."""
from functools import lru_cache
from functools import partial
import jax
from jax import lax
import jax.numpy as jnp
from .. import gpu
from . import bridge
from .core import step, sym, tiny, update

_predict = partial(gpu.evolve, predictor=True)

def complementary(state, sys, red, cap):
    # If more than half the source binds, use the free columns of A.
    # Otherwise keep the dual G_II formulation. The two stationary points
    # agree in exact arithmetic. The final audit always uses the original A.
    A, B, R, f, g = sys
    G, V, p, S, r, _ = red
    m = len(r)
    primal = state.mask.sum() > len(f) // 2
    sign = jnp.where(primal, -1.0, 1.0)
    C = jnp.where(primal, A, G)
    D = jnp.where(primal, B, V)
    b = jnp.where(primal, f, p)
    mat, z, ids = bridge.pack(C, state.mask ^ primal, D, b, cap)
    inv, _ = bridge.inverse(mat, 2)
    u = sym(inv) @ z
    delta = z.T @ u
    K = jnp.where(primal, jnp.eye(m, dtype=p.dtype), S) + sign * delta[:m, :m]
    h = jnp.where(primal, g, r) + sign * delta[:m, m]
    a, t, eta, it = tiny(R, sym(K), h, state.a)
    rhs = jnp.pad(t, (0, z.shape[1] - m)).at[m].set(-1.0)
    q = jnp.zeros_like(p).at[ids].set(u @ rhs, mode="drop", indices_are_sorted=True)
    other = sign * (b - D @ t + C @ q)
    l = jnp.where(primal, jnp.where(state.mask, other, 0.0), q)
    s = jnp.where(primal, -q, other)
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


@lru_cache(None)
def adaptive_step(n, cap, start=False):
    middle = 32 * ((max(2 * cap, n // 3) + 31) // 32)
    half = 32 * ((n + 63) // 64)
    widths = [w for w in (cap, middle) if w < half] + [half]
    # Shrink subsequent sweeps when a warm start has removed many constraints.
    if not start and cap < half:
        widths = [w for w in (64, 96, 128) if w < cap] + widths
    if cap >= n:
        widths = [n]

    def dispatch(args, batch):
        st, sys, red = args
        size = jnp.max(st.mask.sum(axis=-1))
        choice = sum((size > w).astype(jnp.int32) for w in widths[:-1])
        allow_guess = start and 256 <= n <= 1024 and cap < half

        def branch(w):
            def fn(x, y, z):
                if w == 0:
                    return guess(x, y, z, initial=True)
                if start and 256 <= n <= 1024 and (w > cap or w == half) and cap < n:
                    seed = guess_dense(x, y, z)
                    if (batch and w < half) or not bridge.can_predict():
                        return seed
                    from .signed import anchored
                    return anchored(seed, y, z, half)
                if w == half and cap < n:
                    return complementary(x, y, z, w)
                q = step(x, y, z, w)
                return guess(q, y, z) if start and w == cap and n >= 256 else q

            mapped = jax.vmap(fn) if batch else fn
            return lambda t: mapped(*t)

        branches = tuple(branch(w) for w in widths)
        if allow_guess:
            # When the first bound set is small or few foreground components
            # are active, the initial foreground tangent is often sufficient.
            few = (size <= 64) | (jnp.max((st.a > 0).sum(axis=-1)) <= 6)
            choice = jnp.where((choice == 0) & few, len(widths), choice)
            branches = branches + (branch(0),)
        return lax.switch(choice, branches, args)

    @jax.custom_batching.custom_vmap
    def advance(st, sys, red):
        return dispatch((st, sys, red), False)

    @advance.def_vmap
    def rule(size, flags, st, sys, red):
        args = jax.tree.map(
            lambda x, f: x if f else jnp.broadcast_to(x, (size,) + x.shape),
            (st, sys, red),
            tuple(flags),
        )
        result = dispatch(args, True)
        return result, jax.tree.map(lambda _: True, result)

    return advance


def guess_dense(state, sys, red):
    """Projected dual warm start when many sources are expected to bind.

    Linearize the lens response on the unconstrained-source light support.
    Restrict nothing in the following exact principal solves. Row sums of
    the diagonally scaled local quadratic guide the initial step length.
    """
    G, V, p, S, r, _ = red
    R = sys.R[0]
    use = state.a > 0
    U = R * (use / jnp.linalg.norm(R, axis=0))
    K = sym(U.T @ (S @ U)) + jnp.diag((~use).astype(p.dtype))
    J, d = gpu.sweep(K)[:2]
    Y = V @ U
    H = sym(G + (Y @ J) @ Y.T)
    u = lax.rsqrt(H.diagonal())
    y = _predict(H, -state.s, 1.58 * u / (abs(H) @ u), 64)
    valid = (
        state.changed
        & jnp.all(d > 0)
        & jnp.all(jnp.isfinite(y))
        & jnp.all(jnp.isfinite(H))
    )
    mask = jnp.where(valid, y > 0, state.mask)
    return state._replace(
        mask=mask, peak=jnp.maximum(state.peak, mask.sum(dtype=jnp.int32))
    )


def guess(state, sys, red, initial=False):
    """Predict binding indices from a local restricted foreground tangent.

    The predicted multipliers never enter the objective, certificate or answer.
    Subsequent steps solve the original system with all amplitudes.
    """
    G, V, p, S, r, _ = red
    R = sys.R[0]
    use = state.a > 0
    U = R * (use / jnp.linalg.norm(R, axis=0))
    K = sym(U.T @ (S @ U)) + jnp.diag((~use).astype(p.dtype))
    J, d = gpu.sweep(K)[:2]
    choices = (state.lam != 0) | (state.s < 0.55 * jnp.sqrt(jnp.diag(G)))
    size = min(len(p), 256)
    mat, z, ids = bridge.pack(G, choices, V, p, size)
    Y = z[:, : len(r)] @ U
    h = sym(mat + (Y @ J) @ Y.T)
    lam = jnp.take(state.lam, ids, mode="fill", fill_value=0.0)
    ss = jnp.take(state.s, ids, mode="fill", fill_value=0.0)
    if initial:
        d0 = lax.rsqrt(h.diagonal())
        y = _predict(h, -ss, 1.30 * d0 / (abs(h) @ d0), 24)
    else:
        b = h @ lam - ss
        y = _predict(h, b, 0.35 / h.diagonal(), 24)
    mask = (
        jnp.zeros_like(state.mask)
        .at[ids]
        .set(y > 0, mode="drop", indices_are_sorted=True)
    )
    valid = (
        (choices.sum() <= size)
        & state.changed
        & (state.i == (0 if initial else 1))
        & jnp.all(d > 0)
        & jnp.all(jnp.isfinite(y))
    )
    mask = jnp.where(valid, mask, state.mask)
    return state._replace(
        mask=mask, peak=jnp.maximum(state.peak, mask.sum(dtype=jnp.int32))
    )


