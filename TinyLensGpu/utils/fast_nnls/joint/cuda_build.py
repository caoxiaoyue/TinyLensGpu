"""Lazy NVRTC/CUDA FFI for dense inversion. Single visible NVIDIA GPU."""

import ctypes as ct
import hashlib
from pathlib import Path
import os
import subprocess
import tempfile
import jax
import jaxlib
from TinyLensGpu.utils.fast_nnls import gpu

HERE = Path(__file__).resolve().parent
BUILD = gpu.BUILD / 'joint'


def load(filename, src, names, includes=()):
    """Content-addressed, local build. Only one NVIDIA GPU may be visible."""
    devices = jax.devices("gpu")
    if len(devices) != 1:
        raise RuntimeError(
            "Set CUDA_VISIBLE_DEVICES to a single GPU for dense CUDA inversion."
        )
    arch = str(devices[0].compute_capability).replace(".", "")
    host = filename.read_bytes()
    BUILD.mkdir(mode=0o700, parents=True, exist_ok=True)
    nvrtc = ct.CDLL(str(gpu.NVIDIA / "cuda_nvrtc/lib/libnvrtc.so.12"))
    version = ct.c_int(), ct.c_int()
    if nvrtc.nvrtcVersion(*[ct.byref(v) for v in version]):
        raise RuntimeError("NVRTC version query failed")
    tag = arch + str(tuple(x.value for x in version)) + repr(includes)
    cubin = BUILD / (hashlib.sha256(src + tag.encode()).hexdigest()[:18] + ".cubin")
    cc = BUILD / (
        hashlib.sha256(
            host + (jax.__version__ + jaxlib.__version__).encode()
        ).hexdigest()[:18]
        + ".so"
    )
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        if not cubin.exists():
            p = Path(tmp) / cubin.name
            p.write_bytes(
                gpu.compile_cuda(nvrtc, src, arch, includes)
            )
            os.replace(p, cubin)
        if not cc.exists():
            p = Path(tmp) / cc.name
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    "-Wno-attributes",
                    "-Wno-return-type",
                    str(filename),
                    "-I" + jax.ffi.include_dir(),
                    "-I" + str(gpu.NVIDIA / "cuda_runtime/include"),
                    "-lcuda",
                    "-o",
                    str(p),
                ],
                check=True,
            )
            os.replace(p, cc)
    lib = ct.CDLL(str(cc))
    lib.init.argtypes = [ct.c_char_p]
    status = lib.init(os.fsencode(cubin))
    if status:
        raise RuntimeError(f"Cannot load CUDA functions: {status}")
    for name in names:
        jax.ffi.register_ffi_target(
            "mj_" + name, jax.ffi.pycapsule(getattr(lib, name)), platform="CUDA"
        )
    return lib
