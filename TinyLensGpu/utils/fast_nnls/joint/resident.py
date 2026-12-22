"""Optional cooperative CUDA kernel for the projected dual warm start.

Only the predicted support is used. All source and light constraints are
subsequently checked on the coupled problem. No state persists across calls.
"""

from functools import lru_cache
import ctypes as ct
import os
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from TinyLensGpu.utils.fast_nnls import gpu
from .cuda_build import HERE, load
from subprocess import CalledProcessError


def headers():
    """Find the optional CUDA C++ Core Libraries without touching the environment."""
    candidates = [
        gpu.NVIDIA / "cuda_cccl/include",
    ]
    if os.getenv("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]) / "include")
    candidates.append(Path("/usr/local/cuda/include"))
    return next((p for p in candidates if (p / "nv/target").is_file()), None)


@lru_cache(None)
def register():
    setting = os.getenv("JOINT_NNLS_COOPERATIVE", "auto")
    if setting not in ("auto", "on", "off"):
        raise ValueError("JOINT_NNLS_COOPERATIVE must be auto, on or off")
    if setting == "off":
        return None
    base = headers()
    if base is None:
        if setting == "on":
            raise RuntimeError(
                "Missing nv/target. Install nvidia-cuda-cccl-cu12 or set CUDA_HOME."
            )
        return None
    includes = [
        base,
        gpu.NVIDIA / "cuda_runtime/include",
        gpu.NVIDIA / "cuda_nvcc/include",
    ]
    try:
        lib = load(
            HERE / "resident.cc",
            (HERE / "resident.cu").read_bytes(),
            ["Resident"],
            includes,
        )
    except (RuntimeError, OSError, CalledProcessError) as exc:
        if setting == "on":
            raise
        warnings.warn(
            f"Cooperative prediction unavailable. Using separate kernels. {exc}",
            stacklevel=2,
        )
        return None
    lib.capacity.argtypes = [ct.c_int]
    lib.capacity.restype = ct.c_int
    return lib


def available(n):
    if not 0 < n <= 1024 or n % 4:
        return False
    lib = register()
    ok = lib is not None and lib.capacity(n) > 0
    if not ok and os.getenv("JOINT_NNLS_COOPERATIVE") == "on":
        raise RuntimeError(f"Cooperative launch not available for n={n}")
    return ok


def guess(H, b, d, steps):
    """Match the four accumulator streams of evolve32, including its first step."""
    n = b.size
    if (
        b.shape != (n,)
        or d.shape != (n,)
        or H.shape != (n, n)
        or any(a.dtype != jnp.float32 for a in (H, b, d))
        or not 2 <= steps <= 256
    ):
        raise ValueError(
            "Expected square FP32 matrix and two FP32 vectors, with 2 to 256 steps"
        )
    if not available(n):
        return gpu.evolve(H, b, d, steps, predictor=True)
    signature = jax.ShapeDtypeStruct((2, 2, n), jnp.float32)
    result = jax.ffi.ffi_call("mj_Resident", signature, vmap_method="broadcast_all")(
        H, b, d, steps=np.int32(steps)
    )
    return result[(steps - 1) % 2, 0]
