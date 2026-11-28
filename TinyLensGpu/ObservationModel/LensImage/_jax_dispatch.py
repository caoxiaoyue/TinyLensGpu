"""Shared JAX PyTree leaf-partitioning and per-proposal conditional dispatch.

Provides helper utilities shared across operator-based evidence models and
Probing-SLQ log-determinant evaluators:

- PyTree leaf classification and partitioning for ``jax.custom_vjp`` boundaries
  (:func:`is_inexact_leaf`, :func:`stop_gradient_inexact`,
  :func:`split_inexact_leaves`, :func:`merge_inexact_leaves`,
  :func:`partition_array_leaves`, :func:`unpartition_array_leaves`,
  :func:`split_proposal_leaves`, :func:`merge_proposal_leaves`).
- Per-proposal ``vmap``-aware conditional dispatch (:func:`batched_switch`,
  :func:`batched_cond`, :func:`proposal_switch`, :func:`proposal_cond`) that
  vectorizes homogeneous chunks of hot branches while running mixed or cold
  branches sequentially via ``lax.map`` without compiling redundant batched
  copies of cold branches.
"""

from __future__ import annotations

from collections.abc import Iterable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.custom_batching import custom_vmap


def is_inexact_leaf(x) -> bool:
    """Return True if *x* is a Python float/complex or has an inexact dtype."""
    if isinstance(x, (float, complex)):
        return True
    dtype = getattr(x, "dtype", None)
    return dtype is not None and jnp.issubdtype(dtype, jnp.inexact)


def stop_gradient_inexact(tree):
    """Detach differentiable JAX leaves without altering static/integer metadata."""
    return jax.tree.map(
        lambda x: (
            lax.stop_gradient(x)
            if isinstance(x, (Array, jax.core.Tracer)) and jnp.issubdtype(x.dtype, jnp.inexact)
            else x
        ),
        tree,
    )


def split_inexact_leaves(tree):
    """Split PyTree leaves into ``(inexact, non_inexact, is_inexact_flags, treedef)``."""
    leaves, treedef = jax.tree.flatten(tree)
    is_inexact = tuple(is_inexact_leaf(x) for x in leaves)
    diff = [x for x, flag in zip(leaves, is_inexact) if flag]
    nondiff = [x for x, flag in zip(leaves, is_inexact) if not flag]
    return diff, nondiff, is_inexact, treedef


def merge_inexact_leaves(diff, nondiff, is_inexact, treedef):
    """Rebuild a PyTree split by :func:`split_inexact_leaves`."""
    it_diff = iter(diff)
    it_nondiff = iter(nondiff)
    leaves = [next(it_diff) if flag else next(it_nondiff) for flag in is_inexact]
    return jax.tree.unflatten(treedef, leaves)


def partition_array_leaves(tree):
    """Split PyTree leaves into inexact arrays, non-inexact arrays, and static values."""
    leaves, treedef = jax.tree.flatten(tree)
    kinds = []
    diff = []
    nondiff = []
    static = []
    for x in leaves:
        if isinstance(x, (Array, jax.core.Tracer)):
            if jnp.issubdtype(x.dtype, jnp.inexact):
                kinds.append(0)
                diff.append(x)
            else:
                kinds.append(1)
                nondiff.append(x)
        elif isinstance(x, (np.ndarray, np.generic)):
            if jnp.issubdtype(x.dtype, jnp.inexact):
                kinds.append(0)
                diff.append(jnp.asarray(x))
            else:
                kinds.append(1)
                nondiff.append(jnp.asarray(x))
        elif isinstance(x, (float, complex)):
            kinds.append(0)
            diff.append(jnp.asarray(x))
        else:
            kinds.append(2)
            static.append(x)
    return diff, nondiff, static, tuple(kinds), treedef


def unpartition_array_leaves(diff, nondiff, static, kinds, treedef):
    """Rebuild a PyTree partitioned by :func:`partition_array_leaves`."""
    its = (iter(diff), iter(nondiff), iter(static))
    return jax.tree.unflatten(treedef, [next(its[k]) for k in kinds])


def split_proposal_leaves(tree):
    """Split PyTree leaves into traced inexact, traced non-inexact, and concrete constants."""
    leaves, treedef = jax.tree.flatten(tree)
    kinds = []
    diff = []
    nondiff = []
    const = []
    for x in leaves:
        if not isinstance(x, jax.core.Tracer):
            kinds.append(0)
            const.append(x)
        elif is_inexact_leaf(x):
            kinds.append(1)
            diff.append(x)
        else:
            kinds.append(2)
            nondiff.append(x)
    return diff, nondiff, const, tuple(kinds), treedef


def merge_proposal_leaves(diff, nondiff, const, kinds, treedef):
    """Rebuild a PyTree split by :func:`split_proposal_leaves`."""
    it_const = iter(const)
    it_diff = iter(diff)
    it_nondiff = iter(nondiff)
    leaves = [
        next(it_const) if k == 0 else (next(it_diff) if k == 1 else next(it_nondiff))
        for k in kinds
    ]
    return jax.tree.unflatten(treedef, leaves)


def _normalize_vectorized_branches(
    n_branches: int,
    vectorized_branches: Iterable[int] | None,
) -> tuple[int, ...]:
    if vectorized_branches is None:
        return tuple(range(n_branches))
    indices = tuple(sorted({int(i) for i in vectorized_branches}))
    for idx in indices:
        if idx < 0 or idx >= n_branches:
            raise ValueError(
                f"vectorized_branches index {idx} out of range for {n_branches} branches."
            )
    return indices


def batched_switch(
    index,
    branches,
    operand,
    *,
    vectorized_branches: Iterable[int] | None = None,
):
    """Vectorize homogeneous hot-branch chunks and map mixed/cold chunks separately.

    Parameters
    ----------
    index : Array
        Scalar integer branch selector.
    branches : sequence of callables
        Branch functions accepting *operand* and returning matching PyTrees.
    operand : PyTree
        Input operand passed to the selected branch.
    vectorized_branches : iterable of int, optional
        Branch indices eligible for a compiled ``jax.vmap`` fast path when the
        chunk is homogeneous. Defaults to all branches. Passing only hot branch
        indices avoids compiling redundant ``vmap`` copies of cold fallback
        branches while keeping full batch vectorization on the hot path.
    """
    branches = tuple(branches)
    n_branches = len(branches)
    hot_indices = _normalize_vectorized_branches(n_branches, vectorized_branches)

    @custom_vmap
    def select(idx, value):
        return lax.switch(idx, branches, value)

    @select.def_vmap
    def select_batch(size, in_batched, indices, values):
        idx_batched, values_batched = in_batched
        batched_flags, treedef = jax.tree.flatten(values_batched)
        batched_flags = tuple(bool(b) for b in batched_flags)

        def split_batched(chunk):
            leaves = jax.tree.leaves(chunk)
            batched_leaves = [x for x, b in zip(leaves, batched_flags) if b]
            unbatched_leaves = [x for x, b in zip(leaves, batched_flags) if not b]
            return batched_leaves, unbatched_leaves

        def rebuild(batched_i, unbatched_leaves):
            it_b = iter(batched_i)
            it_u = iter(unbatched_leaves)
            full_leaves = [next(it_b) if b else next(it_u) for b in batched_flags]
            return jax.tree.unflatten(treedef, full_leaves)

        if size == 0:
            axes = jax.tree.map(lambda batched: 0 if batched else None, values_batched)
            result = jax.vmap(branches[0], in_axes=(axes,), axis_size=0)(values)
            return result, jax.tree.map(lambda _: True, result)

        if size == 1:
            batched_leaves, unbatched_leaves = split_batched(values)
            single_idx = indices[0] if idx_batched else indices
            single_val = rebuild([x[0] for x in batched_leaves], unbatched_leaves)
            single_out = lax.switch(single_idx, branches, single_val)
            result = jax.tree.map(
                lambda x: jnp.expand_dims(jnp.asarray(x), axis=0), single_out,
            )
            return result, jax.tree.map(lambda _: True, result)

        axes = jax.tree.map(lambda batched: 0 if batched else None, values_batched)

        def mixed(chunk):
            batched_leaves, unbatched_leaves = split_batched(chunk)

            def body(pair):
                idx_i, batched_i = pair
                return lax.switch(idx_i, branches, rebuild(batched_i, unbatched_leaves))

            return lax.map(body, (indices, batched_leaves))

        def mixed_scalar_idx(chunk):
            batched_leaves, unbatched_leaves = split_batched(chunk)

            def body(batched_i):
                return lax.switch(indices, branches, rebuild(batched_i, unbatched_leaves))

            return lax.map(body, batched_leaves)

        if not idx_batched:
            if len(hot_indices) == 0:
                result = mixed_scalar_idx(values)
            elif len(hot_indices) == n_branches:
                vmapped = tuple(
                    jax.vmap(fn, in_axes=(axes,), axis_size=size) for fn in branches
                )
                result = lax.switch(indices, vmapped, values)
            elif len(hot_indices) == 1:
                hot_idx = hot_indices[0]
                vmapped_hot = jax.vmap(branches[hot_idx], in_axes=(axes,), axis_size=size)
                clamped = jnp.clip(indices, 0, n_branches - 1)
                result = lax.cond(
                    clamped == hot_idx,
                    vmapped_hot,
                    mixed_scalar_idx,
                    values,
                )
            else:
                vmapped_hot = tuple(
                    jax.vmap(branches[i], in_axes=(axes,), axis_size=size)
                    for i in hot_indices
                )
                lut = np.full((n_branches,), -1, dtype=np.int32)
                for pos, bi in enumerate(hot_indices):
                    lut[bi] = pos
                hot_pos = jnp.asarray(lut)[jnp.clip(indices, 0, n_branches - 1)]
                result = lax.cond(
                    hot_pos >= 0,
                    lambda chunk: lax.switch(jnp.maximum(hot_pos, 0), vmapped_hot, chunk),
                    mixed_scalar_idx,
                    values,
                )
        elif len(hot_indices) == 0:
            result = mixed(values)
        elif len(hot_indices) == n_branches:
            vmapped = tuple(
                jax.vmap(fn, in_axes=(axes,), axis_size=size) for fn in branches
            )
            all_same = jnp.all(indices == indices[0])
            result = lax.cond(
                all_same,
                lambda chunk: lax.switch(indices[0], vmapped, chunk),
                mixed,
                values,
            )
        elif len(hot_indices) == 1:
            hot_idx = hot_indices[0]
            vmapped_hot = jax.vmap(branches[hot_idx], in_axes=(axes,), axis_size=size)
            clamped0 = jnp.clip(indices[0], 0, n_branches - 1)
            all_hot = jnp.all(indices == indices[0]) & (clamped0 == hot_idx)
            result = lax.cond(all_hot, vmapped_hot, mixed, values)
        else:
            vmapped_hot = tuple(
                jax.vmap(branches[i], in_axes=(axes,), axis_size=size)
                for i in hot_indices
            )
            lut = np.full((n_branches,), -1, dtype=np.int32)
            for pos, bi in enumerate(hot_indices):
                lut[bi] = pos
            hot_pos = jnp.asarray(lut)[jnp.clip(indices[0], 0, n_branches - 1)]
            all_hot = jnp.all(indices == indices[0]) & (hot_pos >= 0)
            result = lax.cond(
                all_hot,
                lambda chunk: lax.switch(jnp.maximum(hot_pos, 0), vmapped_hot, chunk),
                mixed,
                values,
            )
        return result, jax.tree.map(lambda _: True, result)

    return select(index, operand)


def _cond_vectorized_branches(
    vectorized_true: bool,
    vectorized_false: bool,
) -> tuple[int, ...]:
    branches = []
    if vectorized_false:
        branches.append(0)
    if vectorized_true:
        branches.append(1)
    return tuple(branches)


def batched_cond(
    pred,
    on_true,
    on_false,
    operand,
    *,
    vectorized_true: bool = True,
    vectorized_false: bool = True,
):
    """Vectorize a homogeneous chunk and dispatch mixed proposals separately."""
    index = jnp.where(pred, jnp.int32(1), jnp.int32(0))
    return batched_switch(
        index,
        (on_false, on_true),
        operand,
        vectorized_branches=_cond_vectorized_branches(
            vectorized_true, vectorized_false,
        ),
    )


def proposal_switch(
    index,
    branches,
    operand,
    *,
    vectorized_branches: Iterable[int] | None = None,
):
    """Preserve per-proposal multi-way dispatch for scalar scores and their VJP.

    Evaluates ``(value, grad_operand)`` in a single pass inside ``forward`` so
    reverse-mode AD executes the active branch once (without forward
    rematerialization) and keeps ``vmap(grad)`` compilation flat. Concrete
    non-tracer leaves stay closed over so reverse-mode AD never differentiates
    static arrays such as PSF spectra or noise variances.
    """
    branches = tuple(branches)
    diff_init, nondiff_init, const_leaves, kinds, treedef = split_proposal_leaves(operand)
    nondiff_shapes = tuple(getattr(x, "shape", ()) for x in nondiff_init)

    def make_primal(branch):
        def wrapped(pair):
            diff_l, nondiff_l = pair
            return branch(
                merge_proposal_leaves(diff_l, nondiff_l, const_leaves, kinds, treedef)
            )

        return wrapped

    def make_val_and_grad(branch):
        def wrapped(pair):
            diff_l, nondiff_l = pair
            if not diff_l:
                val = branch(
                    merge_proposal_leaves(diff_l, nondiff_l, const_leaves, kinds, treedef)
                )
                return val, []

            def fn_diff(dl):
                return branch(
                    merge_proposal_leaves(dl, nondiff_l, const_leaves, kinds, treedef)
                )

            val, pullback = jax.vjp(fn_diff, diff_l)
            (grad_diff,) = pullback(jnp.ones_like(val))
            return val, grad_diff

        return wrapped

    primal_branches = tuple(make_primal(branch) for branch in branches)
    grad_branches = tuple(make_val_and_grad(branch) for branch in branches)

    @jax.custom_vjp
    def select(idx, diff_l, nondiff_l):
        return batched_switch(
            idx,
            primal_branches,
            (diff_l, nondiff_l),
            vectorized_branches=vectorized_branches,
        )

    def forward(idx, diff_l, nondiff_l):
        val, grad_diff = batched_switch(
            idx,
            grad_branches,
            (diff_l, nondiff_l),
            vectorized_branches=vectorized_branches,
        )
        return val, grad_diff

    def backward(saved, cotangent):
        grad_diff = saved
        scaled_diff = []
        for d in grad_diff:
            g = jnp.asarray(cotangent, dtype=d.dtype)
            scaled_diff.append(jnp.where(g == 0, jnp.zeros_like(d), g * d))
        nondiff_tangents = [
            np.zeros(shape, dtype=jax.dtypes.float0) for shape in nondiff_shapes
        ]
        return None, scaled_diff, nondiff_tangents

    select.defvjp(forward, backward)
    return select(index, diff_init, nondiff_init)


def proposal_cond(
    pred,
    on_true,
    on_false,
    operand,
    *,
    vectorized_true: bool = True,
    vectorized_false: bool = True,
):
    """Preserve per-proposal dispatch for scores and their reverse-mode derivatives."""
    out_aval = jax.eval_shape(on_true, operand)
    hot_branches = _cond_vectorized_branches(vectorized_true, vectorized_false)
    if (
        isinstance(out_aval, jax.ShapeDtypeStruct)
        and out_aval.shape == ()
        and jnp.issubdtype(out_aval.dtype, jnp.inexact)
    ):
        index = jnp.where(pred, jnp.int32(1), jnp.int32(0))
        return proposal_switch(
            index,
            (on_false, on_true),
            operand,
            vectorized_branches=hot_branches,
        )

    out_leaves = jax.tree.leaves(out_aval)
    has_inexact_out = any(
        isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.inexact)
        for leaf in out_leaves
    )
    if not has_inexact_out:
        diff_init, nondiff_init, is_inexact, treedef = split_inexact_leaves(operand)
        diff_specs = tuple(
            (getattr(x, "shape", ()), getattr(x, "dtype", jnp.result_type(x)))
            for x in diff_init
        )
        nondiff_shapes = tuple(getattr(x, "shape", ()) for x in nondiff_init)

        @jax.custom_vjp
        def select_nondiff(flag, value):
            return batched_cond(
                flag,
                on_true,
                on_false,
                value,
                vectorized_true=vectorized_true,
                vectorized_false=vectorized_false,
            )

        def forward_nondiff(flag, value):
            return (
                batched_cond(
                    flag,
                    on_true,
                    on_false,
                    value,
                    vectorized_true=vectorized_true,
                    vectorized_false=vectorized_false,
                ),
                (),
            )

        def backward_nondiff(saved, cotangent):
            del saved, cotangent
            diff_zeros = [jnp.zeros(shape, dtype=dt) for shape, dt in diff_specs]
            nondiff_zeros = [
                np.zeros(shape, dtype=jax.dtypes.float0) for shape in nondiff_shapes
            ]
            return None, merge_inexact_leaves(
                diff_zeros, nondiff_zeros, is_inexact, treedef,
            )

        select_nondiff.defvjp(forward_nondiff, backward_nondiff)
        return select_nondiff(pred, operand)

    @jax.custom_vjp
    def select(flag, value):
        return batched_cond(
            flag,
            on_true,
            on_false,
            value,
            vectorized_true=vectorized_true,
            vectorized_false=vectorized_false,
        )

    def forward(flag, value):
        return (
            batched_cond(
                flag,
                on_true,
                on_false,
                value,
                vectorized_true=vectorized_true,
                vectorized_false=vectorized_false,
            ),
            (flag, value),
        )

    def backward(saved, cotangent):
        flag, value = saved

        def transpose(fn):
            def apply(args):
                x, g = args
                return jax.vjp(fn, x)[1](g)[0]

            return apply

        return None, batched_cond(
            flag,
            transpose(on_true),
            transpose(on_false),
            (value, cotangent),
            vectorized_true=vectorized_true,
            vectorized_false=vectorized_false,
        )

    select.defvjp(forward, backward)
    return select(pred, operand)


__all__ = [
    "batched_cond",
    "batched_switch",
    "is_inexact_leaf",
    "merge_inexact_leaves",
    "merge_proposal_leaves",
    "partition_array_leaves",
    "proposal_cond",
    "proposal_switch",
    "split_inexact_leaves",
    "split_proposal_leaves",
    "stop_gradient_inexact",
    "unpartition_array_leaves",
]
