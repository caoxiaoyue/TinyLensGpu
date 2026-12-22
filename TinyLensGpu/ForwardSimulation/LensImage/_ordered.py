"""Fixed-order bilinear binning and lossless sparse PSF projection."""
from functools import lru_cache
from subprocess import CalledProcessError
import jax
import jax.numpy as jnp
import numpy as np
from TinyLensGpu.utils.fast_nnls.joint.cuda_build import load, HERE
from ._gaussian_basis import with_tangent


@lru_cache(None)
def register():
    return load(HERE / "ordered.cc", (HERE / "ordered.cu").read_bytes(), ["Ordered"])


def prepare(sim, compact):
    if (sim.nsub != 4 or compact is None or not 0 < sim.n_source_pixels <= 8192
            or compact.matrix.dtype != jnp.float32 or jax.default_backend() != 'gpu'
            or getattr(sim.source_model, 'interpolation', 'bilinear') != 'bilinear'):
        return None
    try:
        projection = make_projection(compact.matrix, compact.parents, sim.n_source_pixels)
        register()
    except (ValueError, OSError, RuntimeError, AttributeError, CalledProcessError):
        return None
    return projection


def tiles(matrix):
    """Make a lookup of the nonempty 32-pixel tiles in each emitting column."""
    psf = np.asarray(matrix, dtype=np.float32)
    d, e = psf.shape
    if not 0 < e <= 4096 or not 0 < d <= 32768 or not np.isfinite(psf).all():
        raise ValueError("Expected a finite, compact PSF operator")
    shaped = np.pad(psf, ((0, (-d) % 32), (0, 0))).reshape(-1, 32, e).transpose(0, 2, 1)
    active = np.any(shaped != 0, axis=2)
    slots = np.full(active.shape, -1, np.int32)
    slots[active] = np.arange(int(active.sum()), dtype=np.int32)
    if not active.any():
        raise ValueError("Empty response")
    return jnp.asarray(slots), jnp.asarray(shaped[active])


def ordered_dense(weights, indices, groups, n_source):
    """Reference JAX tangent, including all four upper-edge corner entries."""
    e = len(groups)
    values = weights[groups].reshape(e, 64).T * (1.0 / 16.0)
    columns = indices[groups].reshape(e, 64).T

    def place(i, native):
        # This scatter has one term per emitting pixel. The row id is
        # unique even where several corners carry the same source index.
        return native.at[jnp.arange(e), columns[i]].add(
            values[i], unique_indices=True, mode="drop"
        )

    return jax.lax.fori_loop(0, 64, place, jnp.zeros((e, n_source), weights.dtype))


def make_projection(matrix, parents, n_source):
    d, e = matrix.shape
    parent = np.asarray(parents)
    if not np.array_equal(np.bincount(parent), np.full(e, 16)):
        raise ValueError("An emitting pixel must have exactly 16 rays")
    groups = np.argsort(parent, kind="stable").reshape(e, 16).astype("i")
    groups = jnp.asarray(groups)
    slots, coeff = tiles(matrix)
    sig = [
        jax.ShapeDtypeStruct((n_source, d), jnp.float32),
        jax.ShapeDtypeStruct((n_source, e), jnp.float32),
        jax.ShapeDtypeStruct((n_source, e + 1), jnp.int32),
    ]

    def raw(weights, indices):
        return jax.ffi.ffi_call('mj_Ordered', sig, vmap_method='expand_dims')(
            weights, indices, groups, slots, coeff)[0].T

    @jax.custom_batching.custom_vmap
    def fixed(weights, indices):
        return raw(weights, indices)

    @fixed.def_vmap
    def batch(size, flags, weights, indices):
        args = tuple(x if flag else jnp.broadcast_to(x, (size,)+x.shape)
                     for x, flag in zip((weights, indices), flags))
        if size*n_source > 65535 or size*n_source*d > 2147483647:
            return jax.lax.map(lambda pair: raw(*pair), args), True
        return jax.vmap(raw)(*args), True

    @jax.default_matmul_precision('highest')
    def project(weights, indices):
        if (
            weights.shape != (e * 16, 4)
            or indices.shape != weights.shape
            or weights.dtype != jnp.float32
            or indices.dtype != jnp.int32
        ):
            raise ValueError("Expected bilinear FP32 weights and int32 corners")
        register()
        image = jax.lax.platform_dependent(
            jax.lax.stop_gradient(weights), indices, cuda=fixed,
            default=lambda w, i: matrix @ ordered_dense(w, i, groups, n_source))
        # Keep all interpolation events in the differential. The compiler
        # drops this dense expression for ordinary forward evaluation.
        native = ordered_dense(weights, indices, groups, n_source)
        return with_tangent(image, matrix @ native)

    return project


