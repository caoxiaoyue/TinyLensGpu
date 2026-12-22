"""JAX FFI bridge. Local build only, using CUDA 12 wheels and the driver.

The JAX fallback in solver.py never imports this module. CUDA kernels
target the current architecture and are built lazily in the user cache. A single
visible GPU is assumed. Use a new process after modifying kernel sources.
"""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
from threading import RLock

import jax
from importlib.metadata import version
import jax.numpy as jnp
import numpy as np

DIR = Path(__file__).resolve().parent / "cuda"
PANEL_DEPTH = 1
BUILD = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "tinylensgpu"
    / "nnls"
)
NVIDIA = Path(sysconfig.get_path("purelib")) / "nvidia"
_LOCK = RLock()


def compile_cuda(lib, src, arch, includes=()):
    """Build for the physical SM, keeping the Python module free of nvcc."""
    prog = ct.c_void_p()
    rc = lib.nvrtcCreateProgram(ct.byref(prog), src, b"gpu_kernels.cu", 0, None, None)
    if rc:
        raise RuntimeError(f"nvrtcCreateProgram: {rc}")
    try:
        options = [
            f"--gpu-architecture=sm_{arch}".encode(),
            b"--std=c++17",
            b"--use_fast_math",
            *(os.fsencode('-I' + str(path)) for path in includes),
        ]
        if os.getenv("NNLS_VERBOSE"):
            options.append(b"--ptxas-options=-v")
        rc = lib.nvrtcCompileProgram(
            prog, len(options), (ct.c_char_p * len(options))(*options)
        )
        size = ct.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ct.byref(size))
        log = ct.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, log)
        if rc:
            raise RuntimeError(f"NVRTC compilation failed ({rc}): {log.value.decode()}")
        if log.value:
            print(log.value.decode())
        if lib.nvrtcGetCUBINSize(prog, ct.byref(size)):
            raise RuntimeError("no cubin")
        binary = ct.create_string_buffer(size.value)
        if lib.nvrtcGetCUBIN(prog, binary):
            raise RuntimeError("CUBIN download failed")
        return binary.raw
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


def register(blocked=False):
    # JIT traces can be triggered by different Python threads.
    with _LOCK:
        return _register_once(blocked)


@lru_cache(maxsize=2)
def _register_once(blocked):
    if jax.default_backend() != "gpu":
        raise RuntimeError(
            "Custom backends need NVIDIA CUDA. Select Options(backend='jax') on CPU."
        )
    device = jax.devices("gpu")[0]
    arch = str(device.compute_capability).replace(".", "")
    src = (DIR / "gpu_kernels.cu").read_bytes()
    if blocked:
        if int(arch) < 80:
            raise RuntimeError("The blocked backend requires compute capability >= 8.0")
        src += b"\n" + (DIR / "gpu_large.cu").read_bytes()
    nvrtc = ct.CDLL(str(NVIDIA / "cuda_nvrtc/lib/libnvrtc.so.12"))
    major, minor = ct.c_int(), ct.c_int()
    if nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)):
        raise RuntimeError("Cannot query CUDA toolkit version")
    stamp = f"{arch}@{major.value}.{minor.value}:fastmath".encode()
    tag = hashlib.sha256(src + stamp).hexdigest()[:16]
    cubin = BUILD / f"sweep_{tag}.cubin"
    host = DIR / ("gpu_large_ffi.cc" if blocked else "gpu_ffi.cc")
    included = (DIR / "gpu_ffi.cc").read_bytes() if blocked else b""
    htag = hashlib.sha256(
        host.read_bytes() + included + f"{jax.__version__}/{version('jaxlib')}".encode()
    ).hexdigest()[:16]
    so = BUILD / f"sweep_{htag}.so"
    if not cubin.exists() or not so.exists():
        BUILD.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Only publish completed artifacts. Concurrent processes never see
        # an incomplete shared object even if both compile the same source.
        with TemporaryDirectory(dir=BUILD) as tmp:
            if not cubin.exists():
                temp = Path(tmp) / cubin.name
                temp.write_bytes(compile_cuda(nvrtc, src, arch))
                os.replace(temp, cubin)
            if not so.exists():
                temp = Path(tmp) / so.name
                subprocess.run(
                    [
                        "g++",
                        "-std=c++17",
                        "-O3",
                        "-Wno-attributes",
                        "-Wno-return-type",
                        "-fPIC",
                        "-shared",
                        str(host),
                        "-I" + jax.ffi.include_dir(),
                        "-I" + str(NVIDIA / "cuda_runtime/include"),
                        "-lcuda",
                        "-o",
                        str(temp),
                    ],
                    check=True,
                )
                os.replace(temp, so)
    lib = ct.CDLL(str(so))
    loader = lib.load_large if blocked else lib.load_kernels
    loader.argtypes = [ct.c_char_p]
    loader.restype = ct.c_int
    rc = loader(os.fsencode(cubin))
    if rc:
        raise RuntimeError(f"CUDA driver load error {rc}")
    symbols = (
        ("BlockFactor32", "HalfStep32")
        if blocked
        else ("Sweep32", "ResidualAccurate", "Forward32", "Evolve32", "Gram32")
    )
    for symbol in symbols:
        jax.ffi.register_ffi_target(
            "tinylens_nnls_" + symbol.lower(),
            jax.ffi.pycapsule(getattr(lib, symbol)),
            platform="CUDA",
        )
    return lib


def _validate(a, *vs):
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or a.dtype != jnp.float32
        or not 1 <= a.shape[0] <= 8192
    ):
        raise ValueError(
            "Use vmap for batches of float32 square matrices of size 1 to 8192"
        )
    if any(v.shape != (a.shape[0],) or v.dtype != jnp.float32 for v in vs):
        raise ValueError("Expected matching float32 vectors")


def evolve(a, b, v, steps, *, predictor=False, alpha=1.8):
    """Fused warp GEMV and projection for predictor or recentered DR."""
    _validate(a, b, v)
    register()
    n = b.shape[0]
    spec = jax.ShapeDtypeStruct((2, 2, n), b.dtype)
    buf = jax.ffi.ffi_call("tinylens_nnls_evolve32", spec, vmap_method="broadcast_all")(
        a,
        b,
        v,
        steps=np.int32(steps),
        mode=np.int32(predictor),
        alpha=np.float32(alpha),
    )
    return buf[(steps - 1) % 2, 0]


def evolve_half(a, b, v, steps, *, alpha=1.8):
    """Store only the inner iteration matrix in FP16. The drive stays FP32."""
    _validate(a, b, v)
    n = b.shape[0]
    if n % 4:
        return evolve(a, b, v, steps, alpha=alpha)
    register(True)
    spec = jax.ShapeDtypeStruct((2, 2, n), b.dtype)
    buf = jax.ffi.ffi_call(
        "tinylens_nnls_halfstep32", spec, vmap_method="broadcast_all"
    )(
        (a * 4096.0).astype(jnp.float16),
        b,
        v,
        steps=np.int32(steps),
        alpha=np.float32(alpha),
    )
    return buf[(steps - 1) % 2, 0]


def residual(h, x, b, *, compensated=False):
    _validate(h, x, b)
    register()
    return jax.ffi.ffi_call(
        "tinylens_nnls_residualaccurate",
        jax.ShapeDtypeStruct(b.shape, b.dtype),
        vmap_method="broadcast_all",
    )(h, x, b, fp32=np.int32(compensated))


def forward(factor, b):
    _validate(factor, b)
    register()
    return jax.ffi.ffi_call(
        "tinylens_nnls_forward32",
        jax.ShapeDtypeStruct(b.shape, b.dtype),
        vmap_method="broadcast_all",
    )(factor, b)


def symmetric_product(a, *, upper=False):
    """Compute a @ a.T. With upper=True, a must be upper triangular.

    The upper path omits structurally zero tiles of L^-T. Use only when
    that structure is guaranteed. This is a first-derivative building block.
    """
    if a.ndim != 2 or a.dtype != jnp.float32:
        raise TypeError("Expected one float32 matrix")
    n, k = a.shape
    if not 1 <= n <= 8192 or k < 1 or (upper and n != k):
        raise ValueError("Invalid product dimensions")
    register()
    p, q = (-n) % 4, (-k) % 8
    if p or q:
        a = jnp.pad(a, ((0, p), (0, q)))
    shape = jax.ShapeDtypeStruct((n + p, n + p), a.dtype)
    product = jax.ffi.ffi_call(
        "tinylens_nnls_gram32", shape, vmap_method="broadcast_all"
    )(a, triangular=np.int32(upper))
    return product[:n, :n]


def sweep(a, original=None, *, tri_inv=False, blocked=False, fp32_panels=False):
    """Return shifted inverse plus paired factor(s), with identity padding."""
    _validate(a)
    if tri_inv and original is None:
        raise ValueError("tri_inv requires an unshifted matrix")
    if blocked and not tri_inv:
        raise ValueError("The blocked kernel requires a pair with tri_inv=True")
    if fp32_panels and not blocked:
        raise ValueError("fp32_panels selects the full-precision grouped kernel")
    register(blocked)
    n = a.shape[-1]
    paired = original is not None
    lead = (2,) if paired else ()
    if paired:
        if original.shape != a.shape or original.dtype != a.dtype:
            raise ValueError("Expected matching matrices")
        a = jnp.stack((a, original))
    pad = (-n) % 32
    m = n + pad
    if pad:
        a = jnp.pad(a, ((0, 0),) * len(lead) + ((0, pad), (0, pad))) + jnp.diag(
            (jnp.arange(m) >= n).astype(a.dtype)
        )
    depth = (4 if fp32_panels else 8) if blocked else PANEL_DEPTH
    shapes = [
        jax.ShapeDtypeStruct(lead + s, a.dtype)
        for s in [(m, m), (depth, m + 32, 32), (m,)]
    ]
    attrs = (
        {"fp32": np.int32(fp32_panels)}
        if blocked
        else {"pair": np.int32(2 if tri_inv else paired)}
    )
    target = "tinylens_nnls_blockfactor32" if blocked else "tinylens_nnls_sweep32"
    out, _, diag = jax.ffi.ffi_call(target, shapes, vmap_method="broadcast_all")(
        a, **attrs
    )
    if paired:
        block = out[1, :n, :n]
        chol = jnp.tril(block)
        if tri_inv:
            tri = jnp.triu(block, 1) + jnp.diag(1 / jnp.diag(block))
            return out[0, :n, :n], chol, tri
        return out[0, :n, :n], chol
    return out[:n, :n], diag[:n]
