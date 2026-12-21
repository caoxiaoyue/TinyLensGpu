"""Optional local double-precision operations for an otherwise float32 model.

JAX 0.7.1 needs the x64 context at lowering time as well as at tracing time.
The operations below use JAX's normal Cholesky/GEMV lowering, keep the public
arrays float32, and do not change the surrounding model's dtype configuration.
These forward-only primitives are used behind explicit first derivatives.
"""

import jax
import jax.numpy as jnp
from jax.extend import core
from jax import experimental
from jax.interpreters import batching, mlir


# The context moved from jax.experimental to jax in newer JAX releases.
enable_x64 = getattr(jax, "enable_x64", None) or getattr(experimental, "enable_x64")


def _mixed(name, fn):
    # Support batched inputs by implementing each operation on the last axes.
    op = core.Primitive(name)
    op.def_abstract_eval(lambda *args: args[-1])

    def eager(*args):
        with enable_x64():
            return fn(*args)

    op.def_impl(eager)

    def lower(ctx, *args):
        with enable_x64():
            return mlir.lower_fun(fn, multiple_results=False)(ctx, *args)

    mlir.register_lowering(op, lower)

    def batch(args, dims):
        size = next(x.shape[axis] for x, axis in zip(args, dims) if axis is not None)
        moved = [
            (
                jnp.broadcast_to(x, (size,) + x.shape)
                if d is None
                else jnp.moveaxis(x, d, 0)
            )
            for x, d in zip(args, dims)
        ]
        return op.bind(*moved), 0

    batching.primitive_batchers[op] = batch
    return op.bind


def _cholesky(h):
    return jax.lax.linalg.cholesky(h.astype(jnp.float64), symmetrize_input=True).astype(
        h.dtype
    )


def _residual(h, x, b):
    y = jnp.matmul(h.astype(jnp.float64), x[..., None].astype(jnp.float64))
    return (b.astype(jnp.float64) - y[..., 0]).astype(b.dtype)


chol64 = _mixed("fast_nnls_local_cholesky64", _cholesky)
residual64 = _mixed("fast_nnls_local_residual64", _residual)


def _maybe_redo(h, chol, flag):
    return jax.lax.cond(flag, lambda _: chol64(h), lambda _: chol, None)


@jax.custom_batching.custom_vmap
def maybe_redo(h, chol, flag):
    """Repeat only a flagged system; vmap(cond) alone factors every row."""
    return _maybe_redo(h, chol, flag)


@maybe_redo.def_vmap
def _redo_batch(size, batched, h, chol, flag):
    arrays = tuple(
        x if is_batch else jnp.broadcast_to(x, (size,) + x.shape)
        for x, is_batch in zip((h, chol, flag), batched)
    )

    # First skip the entire microbatch, then branch per proposal if needed.
    def redo(inputs):
        return jax.lax.map(lambda row: _maybe_redo(*row), inputs)

    out = jax.lax.cond(jnp.any(arrays[-1]), redo, lambda inputs: inputs[1], arrays)
    return out, True
