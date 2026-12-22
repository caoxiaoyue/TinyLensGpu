"""Typed JAX bindings for the joint solver and high-precision foreground."""

from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np
from TinyLensGpu.utils.fast_nnls import gpu
from .cuda_build import HERE, load


@lru_cache(None)
def register():
    src = b"\n".join(
        [
            (gpu.DIR / "gpu_kernels.cu").read_bytes(),
            (HERE / "single.cu").read_bytes(),
            (HERE / "joint.cu").read_bytes(),
            (HERE / "compact.cu").read_bytes(),

        ]
    )
    return load(
        HERE / "bridge.cc",
        src,
        ["Score", "Packed", "Single", "Rotated", "Basis", "PredictSet"],
    )


def can_predict():
    """A small signed sweep needs 64 KiB of opt-in shared memory per block."""
    return bool(register().can_predict())


def basis(l, noise, eps, low=None):
    register()
    p, k = l.shape
    if (
        not 0 < k <= 64
        or l.dtype != jnp.float32
        or noise.dtype != jnp.float32
        or noise.shape != (p,)
    ):
        raise ValueError(
            "basis requires [ndata,1..64] f32 + the matching f32 noise vector"
        )
    if low is not None and (low.shape != l.shape or low.dtype != l.dtype):
        raise ValueError("Expected the matching low word for every MGE entry.")
    shapes = [
        jax.ShapeDtypeStruct(s, jnp.float32)
        for s in [(k, p), (4, k, k), (2, k, p + 2 * k)]
    ]
    lo = jnp.zeros(1, jnp.float32) if low is None else low.T
    q, R, _ = jax.ffi.ffi_call("mj_Basis", shapes, vmap_method="broadcast_all")(
        l.T, noise, lo, eps=np.float32(eps)
    )
    return q.T, R


def tiny(R, H, b, warm=None):
    register()
    if warm is None:
        warm = jnp.zeros_like(b)
    n = b.size
    if (
        not 0 < n <= 64
        or R.shape != (4, n, n)
        or H.shape != (n, n)
        or warm.shape != b.shape
        or b.ndim != 1
    ):
        raise ValueError("expected split upper R and one small SPD system")
    out = jax.ShapeDtypeStruct(b.shape, jnp.float32)
    sig = (
        out,
        jax.ShapeDtypeStruct((2, n), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((2, n, 2 * n + 1), jnp.float32),
    )
    x, t, it, _ = jax.ffi.ffi_call("mj_Rotated", sig, vmap_method="broadcast_all")(
        R, H, b, warm
    )
    return x, t[0], t[1], it


def inverse(A, depth=3, method=5):
    """Sweep with paired panels (5), deferred roots (4), immediate (2) or signed (3).

    Method 5 fuses positive panels at depth two. Tails and other depths
    reuse the deferred-root kernel. Signed principal systems always use 3.
    """
    register()
    n = len(A)
    if not 1 <= depth <= 12 or method not in (0, 1, 2, 3, 4, 5):
        raise ValueError("Unknown sweep depth or panel algorithm")
    if A.shape != (n, n) or not 0 < n <= 8192 or A.dtype != jnp.float32:
        raise ValueError("expected a square single-precision matrix")
    m = (n + 31) // 32 * 32
    if n != m:
        A = jnp.pad(A, ((0, m - n), (0, m - n))) + jnp.diag(
            (jnp.arange(m) >= n).astype(A.dtype)
        )
    specs = [
        jax.ShapeDtypeStruct(s, A.dtype) for s in [(m, m), (m,), (depth, m + 32, 32)]
    ]
    inv, d, _ = jax.ffi.ffi_call("mj_Single", specs, vmap_method="broadcast_all")(
        A, depth=np.int32(depth + method * 64)
    )
    return inv[:n, :n], d[:n]


def pack(G, mask, V, p, size):
    """Return G[I,I] and [V[I],p[I]] padded with identity and zero rows."""
    register()
    n, m = V.shape
    if (
        G.shape != (n, n)
        or p.shape != (n,)
        or mask.shape != (n,)
        or not 0 < size <= 8192
    ):
        raise ValueError("inconsistent compact set")
    pitch = (m + 8) // 8 * 8
    sig = (
        jax.ShapeDtypeStruct((size, size), jnp.float32),
        jax.ShapeDtypeStruct((size, pitch), jnp.float32),
        jax.ShapeDtypeStruct((size,), jnp.int32),
    )
    return jax.ffi.ffi_call("mj_Packed", sig, vmap_method="broadcast_all")(
        G, mask.astype(jnp.int32), V, p, size=np.int32(size)
    )


def score(a, reg, data, noise, x, scalars, low=None):
    register()
    if (
        a.shape != (data.size, x.size)
        or data.ndim != 1
        or x.ndim != 1
        or noise.shape != data.shape
        or reg.shape != (len(reg), len(reg))
        or not 0 < x.size - len(reg) <= 64
        or scalars.shape != (7,)
    ):
        raise ValueError("Expected one valid regularized source plus light system")
    if low is not None and (
        low.shape != (len(a), x.size - len(reg)) or low.dtype != a.dtype
    ):
        raise ValueError("Mismatched low word in the data energy.")
    shapes = (
        jax.ShapeDtypeStruct((5,), jnp.float32),
        jax.ShapeDtypeStruct((2, data.size + x.size), jnp.float32),
    )
    lo = jnp.zeros(1, jnp.float32) if low is None else low
    return jax.ffi.ffi_call("mj_Score", shapes, vmap_method="broadcast_all")(
        a[:, :len(reg)], reg, data, noise, x, scalars, lo, a[:, len(reg):]
    )[0]


def predict(H, c, scale, rounds=8):
    """Hint only. Entries omitted because of capacity stay subject to the full KKT test."""
    if not can_predict():
        raise RuntimeError("Signed prediction needs 64 KiB of opt-in shared memory")
    n = len(c)
    if (
        H.shape != (n, n)
        or c.shape != (n,)
        or scale.shape != (n,)
        or not 1 <= n <= 8192
        or any(a.dtype != jnp.float32 for a in (H, c, scale))
        or not 1 <= rounds <= 32
    ):
        raise ValueError(
            "Expected an FP32 quasi-definite matrix, RHS and signed scales"
        )
    outputs = [
        jax.ShapeDtypeStruct((n,), jnp.int32),
        jax.ShapeDtypeStruct((130,), jnp.int32),
        jax.ShapeDtypeStruct((n,), jnp.float32),
        jax.ShapeDtypeStruct((n,), jnp.float32),
    ]
    jobs, meta, y, u = jax.ffi.ffi_call(
        "mj_PredictSet", outputs, vmap_method="broadcast_all"
    )(H, c, scale, rounds=np.int32(rounds))
    return (jobs & 1) != 0, meta, y, u
