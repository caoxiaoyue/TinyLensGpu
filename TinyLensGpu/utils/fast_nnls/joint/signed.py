"""Signed incremental correction for large binding sets."""
import jax
import jax.numpy as jnp
from jax import lax
from .. import gpu
from . import bridge
from .core import f32, sym, tiny, update

def anchored(state, sys, red, cap, k=128):
    """Sweep a large source set once, pivot the differences thereafter.

    On rows in the anchor the dependent variable y is the multiplier and
    the independent u is -source. Other rows have y=source and u=multiplier.
    Thus y=p0-V0@t+K@u, with a symmetric quasi-definite K. A new trial
    binding set only inverts K on its symmetric difference with the anchor.
    """
    A, B, R, f, g = sys
    G, V, p, S, r, _ = red
    n, m = len(f), len(g)
    implied = implied_free(sys)
    anchor = state.mask & ~implied
    primal = anchor.sum() > n // 2
    selected = anchor ^ primal
    sign = jnp.where(primal, -1.0, 1.0)
    C = jnp.where(primal, A, G)
    W = jnp.where(primal, B, V)
    b = jnp.where(primal, f, p)
    mat, z, ids = bridge.pack(C, selected, W, b, cap)
    inv, roots = bridge.inverse(mat, 2)
    inv = sym(inv)
    q = inv @ z
    delta = z.T @ q
    S0 = sym(jnp.where(primal, jnp.eye(m, dtype=f32), S) + sign * delta[:m, :m])
    r0 = jnp.where(primal, g, r) + sign * delta[:m, m]
    a, t, eta, it = tiny(R, S0, r0, state.a)
    # E has the identity on the eliminated indices, the cross block elsewhere.
    J = jnp.arange(n)
    E = jnp.where(
        selected[None, :],
        (ids[:, None] == J).astype(f32),
        jnp.where((ids < n)[:, None], C[ids, :], 0.0),
    )
    Y = E.T @ q
    V0 = sign * (jnp.where(selected[:, None], 0.0, W) - Y[:, :m])
    p0 = sign * (jnp.where(selected, 0.0, b) - Y[:, m])
    K = sign * sym(
        jnp.where(selected[:, None] | selected[None, :], 0.0, C) - E.T @ (inv @ E)
    )

    # Predict the source pivots on a local foreground tangent, then use the
    # FULL light cone in the coupled residual solve. The tangent is dispensable.
    use = a > 0
    U = R[0] * (use / jnp.linalg.norm(R[0], axis=0))
    Jr, dr = gpu.sweep(sym(U.T @ (S0 @ U)) + jnp.diag((~use).astype(f32)))[:2]
    Y = V0 @ U
    Z = jnp.where(jnp.all(dr > 0) & jnp.all(jnp.isfinite(Jr)), U @ Jr, 0.0)
    H = sym(K + (V0 @ Z) @ Y.T)
    y0 = p0 - V0 @ t

    scale = jnp.where(
        implied, 0.0, jnp.where(anchor, -1.0, 1.0) * jnp.sqrt(G.diagonal())
    )
    flip, meta, y, u = bridge.predict(H, y0, scale, 12)
    steps = meta[1]
    # Truncating the proposal inside the GPU predictor can leave a nonzero
    # violation. A changed set wider than k bypasses this route entirely.
    I = (flip ^ anchor) & ~implied
    # An initial local tangent is only a predictor. Correct on the original
    # coupled system using the signed principal block throughout.
    estimate = jnp.where(I, 0.0, jnp.where(anchor, -u, y))
    tau = t - Z @ (Y.T @ u)

    def correct(st):
        # For the true residual on the proposed face, transform the source
        # rows at the fixed anchor, then sweep only the changed columns.
        # With t denoting the rotated light, D=inv(K[change,change]),
        #    du = D @ (V0[change] @ (t1-t) - dp0[change]).
        # The Schur RHS below solves for t1, with the full original cone.
        I = st.mask
        s = jnp.where(I, 0.0, st.s)
        tau = st.t
        rho = jnp.where(I, 0.0, gpu.residual(A, s, f, compensated=True) - B @ tau)
        fg = g - B.T @ s - tau
        dp0 = K @ jnp.where(anchor, 0.0, rho) - jnp.where(anchor, rho, 0.0)
        dr0 = fg - V0.T @ jnp.where(anchor, 0.0, rho)
        change = I ^ anchor
        sub, h, idx = bridge.pack(K, change, V0, dp0, k)
        D, ds = bridge.inverse(sub, 2, 3)
        Q = sym(D) @ h
        T = h.T @ Q
        SK = sym(S0 + T[:m, :m])
        rnew = dr0 + T[:m, m] + SK @ tau
        a1, t1, eta1, it1 = tiny(R, SK, rnew, st.a)
        rhs = jnp.pad(t1 - tau, (0, h.shape[1] - m)).at[m].set(-1.0)
        du = (
            jnp.zeros_like(p).at[idx].set(Q @ rhs, mode="drop", indices_are_sorted=True)
        )
        dy = dp0 - V0 @ (t1 - tau) + K @ du
        improved = jnp.where(I, 0.0, s + jnp.where(anchor, -du, dy))
        final_l = B @ t1 - gpu.residual(A, improved, f, compensated=True)
        signs = jnp.where((idx < n) & anchor[idx], -1.0, 1.0)
        valid = (
            (change.sum() <= k)
            & jnp.all(ds * signs > 0.0)
            & jnp.all(jnp.isfinite(improved))
            & jnp.all(jnp.isfinite(a1))
        )
        nxt = update(
            st.i + 1,
            I,
            improved,
            a1,
            t1,
            eta1,
            final_l,
            st.pivots,
            it1,
            st.peak,
            st.ok & valid,
            G,
            n,
        )
        mask = nxt.mask & ~implied
        return nxt._replace(mask=mask, changed=jnp.any(mask != I))

    z = state._replace(
        i=state.i + steps,
        mask=I,
        s=estimate,
        t=tau,
        a=a,
        changed=jnp.bool_(True),
        ok=state.ok
        & (it >= 0)
        & jnp.all(roots > 0)
        & (selected.sum() <= cap)
        & jnp.all(jnp.isfinite(estimate))
        & jnp.all(jnp.isfinite(tau)),
        pivots=state.pivots + it,
    )

    def extra(st):
        return st.ok & st.changed & (st.i < z.i + 5) & ((st.mask ^ anchor).sum() <= k)

    out = lax.while_loop(extra, correct, z)
    valid = out.ok & (out.i > z.i)
    return jax.tree.map(lambda x, y: jnp.where(valid, x, y), out, state)


def implied_free(sys):
    """Rows whose lower bound follows from the signs of the other equations.

    Each such row has zero cross block, nonpositive off-diagonal entries and
    nonnegative RHS. Holding the other, feasible coordinates fixed, its
    unconstrained scalar optimum is >=0. Joint elimination of all these
    rows is also safe: their principal matrix is an SPD M-matrix.
    No data/regularization row or determinant factor is discarded.
    """
    A, B, _, f, _ = sys
    i = jnp.arange(len(f))
    offpos = jnp.any((A > 0.0) & (i[:, None] != i[None, :]), axis=1)
    return (f >= 0.0) & ~offpos & jnp.all(B == 0.0, axis=1)


