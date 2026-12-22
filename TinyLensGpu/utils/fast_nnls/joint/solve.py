"""Coupled face refinement and safeguarded full-width recovery."""
import jax
from jax import lax
import jax.numpy as jnp
from .. import gpu
from . import bridge
from .core import (assemble as assemble, audit, f32, reduced, State, System, sym, tiny, initial_state)
from .adaptive import adaptive_step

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


def pdas(sys, red, cap, max_steps, safeguard=False):
    G, _, p, *_ = red
    init = initial_state(sys, red)
    implied = implied_free(sys)

    def respect(nxt, prev):
        mask = nxt.mask & ~implied
        return nxt._replace(
            mask=mask,
            peak=jnp.maximum(prev.peak, mask.sum(dtype=jnp.int32)),
            changed=jnp.any(mask != prev.mask),
        )

    mask = init.mask & ~implied
    init = init._replace(
        mask=mask, peak=mask.sum(dtype=jnp.int32), changed=jnp.any(mask)
    )

    def cond(state):
        return (state.i < max_steps) & state.ok & state.changed

    advance = adaptive_step(len(p), cap)
    if cap < len(p) and max_steps > 1:
        first = adaptive_step(len(p), cap, True)(init, sys, red)
        # A prediction cannot certify the new face, even if its mask repeats.
        init = respect(first, init)._replace(changed=first.changed)

    if safeguard:
        # Block pivoting can cycle, even in FP64. After the violation count
        # stalls, change only the worst standardized infeasible coordinate.
        def pivot(args):
            state, best, left = args
            nxt = respect(advance(state, sys, red), state)
            bad = state.mask != nxt.mask
            count = bad.sum(dtype=jnp.int32)
            improved = count < best
            d = lax.rsqrt(G.diagonal())
            margin = jnp.where(state.mask, nxt.lam / d, nxt.s * d)
            worst = jnp.argmin(jnp.where(bad, margin, jnp.inf))
            single = (jnp.arange(len(p)) == worst) & bad
            change = jnp.where(improved | (left > 0), bad, single)
            updated = state.mask ^ change
            nxt = nxt._replace(
                mask=updated, peak=jnp.maximum(nxt.peak, updated.sum(dtype=jnp.int32))
            )
            return nxt, jnp.minimum(best, count), jnp.where(improved, 3, left - 1)

        return lax.while_loop(
            lambda a: cond(a[0]), pivot, (init, jnp.int32(len(p) + 1), jnp.int32(3))
        )[0]
    return lax.while_loop(cond, lambda z: respect(advance(z, sys, red), z), init)


def correct_face(sys, red, out):
    """One coupled residual correction without refactoring all n sources.

    Use the free principal matrix if it is smaller; otherwise use G_II and
    recover the restricted inverse via a Schur downdate. Only the RHS is a
    residual. The foreground still has all of its original constraints.
    """
    A, B, R, f, g = sys
    G, V, p, S, r, _ = red
    n, m = len(f), len(g)
    s = out.x[:n]
    a = out.x[n:]
    t = R[0] @ a
    fixed = (s <= 0) & ~implied_free(sys)
    primal = fixed.sum() > n // 2
    use = fixed ^ primal
    rhs = jnp.where(fixed, 0.0, gpu.residual(A, s, f, compensated=True) - B @ t)
    v = G @ rhs
    h = t + (B.T @ s - g)
    sign = jnp.where(primal, -1.0, 1.0)
    C = jnp.where(primal, A, G)
    W = jnp.where(primal, B, V)
    b = jnp.where(primal, rhs, v)
    width = min(n, 32 * ((n + 63) // 64))
    mat, z, ids = bridge.pack(C, use, W, b, width)
    inv, _ = bridge.inverse(mat, 2)
    u = sym(inv) @ z
    H = z.T @ u
    K = sym(jnp.where(primal, jnp.eye(m, dtype=f32), S) + sign * H[:m, :m])
    target = K @ t - h + sign * H[:m, m] - jnp.where(primal, 0.0, B.T @ v)
    a1, t1, eta, it = tiny(R, K, target, a)
    dt = t1 - t
    mult = u @ jnp.pad(dt, (0, z.shape[1] - m)).at[m].set(-1.0)
    q = jnp.zeros_like(f).at[ids].set(mult, mode="drop", indices_are_sorted=True)
    s1 = jnp.where(fixed, 0.0, s + jnp.where(primal, -q, v - V @ dt + G @ q))
    state = State(
        out.steps + 1,
        fixed,
        s1,
        a1,
        t1,
        eta,
        q,
        out.pivots + it,
        out.nbound,
        it >= 0,
        jnp.bool_(False),
    )
    checks = audit(sys, red, state, 3)
    return jax.tree.map(lambda x, y: jnp.where(out.success, x, y), out, checks)


def polish(sys, red, base):
    """Re-solve the free source system. Re-evaluate all light constraints."""
    A, B, R, f, g = sys
    n = len(f)
    implied = implied_free(sys)

    def body(carry):
        it, free, out = carry
        Af = jnp.where(free[:, None] & free[None, :], A, jnp.eye(n, dtype=f32))
        Bf = jnp.where(free[:, None], B, 0.0)
        ff = jnp.where(free, f, 0.0)
        G, V, p, S, r, _ = reduced(System(Af, Bf, R, ff, g), 1)
        a, t, eta, c = tiny(R, S, r, out.x[n:])
        s = p - V @ t
        s += G @ (gpu.residual(Af, s, ff, compensated=True) - Bf @ t)
        # Refine both blocks together. The source-only correction above can
        # perturb B_f.T@s at large lambda. Eliminate the free source increment
        # from the residual equations and re-solve the original light cone.
        v = G @ (gpu.residual(Af, s, ff, compensated=True) - Bf @ t)
        gz = t + (Bf.T @ s - g)
        a, t1, eta, c1 = tiny(R, S, S @ t - gz - Bf.T @ v, a)
        s = s + v - V @ (t1 - t)
        t = t1
        dual = B @ t - gpu.residual(A, s, f, compensated=True)
        next_free = implied | jnp.where(free, s > 0.0, dual < 0.0)
        state = State(
            out.steps + 1,
            ~free,
            jnp.where(free, s, 0.0),
            a,
            t,
            eta,
            dual,
            out.pivots + c + c1,
            out.nbound,
            (c >= 0) & (c1 >= 0),
            jnp.any(next_free != free),
        )
        nxt = audit(sys, red, state, 2)
        return it + 1, next_free, nxt

    carry = (jnp.int32(0), implied | (base.x[:n] > 0), base)
    _, _, out = lax.while_loop(lambda v: (v[0] < 12) & ~v[-1].success, body, carry)
    return out


@jax.default_matmul_precision("highest")
def recover(sys, red, out):
    def large(_):
        wide = pdas(sys, red, len(sys.f), 96, safeguard=True)
        test = audit(sys, red, wide, 1)
        return test._replace(success=test.success & ~wide.changed)

    near = polish(sys, red, out)

    def fallback(_):
        wide = large(None)
        return lax.cond(
            wide.success, lambda _: wide, lambda _: polish(sys, red, wide), None
        )

    return lax.cond(near.success, lambda _: near, fallback, None)


def route_one(sys, red, out):
    return lax.cond(out.success, lambda _: out, lambda _: recover(sys, red, out), None)


@jax.custom_batching.custom_vmap
def route(sys, red, out):
    def slow(_):
        near = correct_face(sys, red, out)
        return route_one(sys, red, near)

    return lax.cond(out.success, lambda _: out, slow, None)


@route.def_vmap
def rule(size, flags, sys, red, out):
    args = jax.tree.map(
        lambda x, f: x if f else jnp.broadcast_to(x, (size,) + x.shape),
        (sys, red, out),
        tuple(flags),
    )

    def slow(values):
        x, y, z = values
        near = jax.vmap(correct_face)(x, y, z)

        def last(t):
            return lax.map(lambda u: route_one(*u), t)

        return lax.cond(jnp.all(near.success), lambda t: t[2], last, (x, y, near))

    final = lax.cond(jnp.all(args[2].success), lambda t: t[2], slow, args)
    return final, jax.tree.map(lambda _: True, final)


def solve_reduced(sys, red, cap, max_steps=20, retry=True):
    state = pdas(sys, red, cap, max_steps, safeguard=True)
    out = audit(sys, red, state)
    out = out._replace(success=out.success & ~state.changed)
    return route(sys, red, out) if retry else out


@jax.default_matmul_precision("highest")
def solve(sys, *, cap=None, max_steps=20, refine=1, retry=True):
    if cap is None:
        n = len(sys.f)
        cap = min(n, max(64, 32 * ((n + 191) // 192)))
    if not 1 <= cap <= 8192 or max_steps < 0 or refine < 0:
        raise ValueError("Invalid source work-space size or iteration count.")
    return solve_reduced(sys, reduced(sys, refine), cap, max_steps, retry)
