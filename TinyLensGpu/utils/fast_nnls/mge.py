"""Mixed-precision NNLS on small parametric design matrices, not Gram inputs."""

from functools import lru_cache, partial
from pathlib import Path
from subprocess import CalledProcessError
from threading import RLock

import jax
import jax.numpy as jnp
import numpy as np

# Relative diagonal stabilization in addition to the physical augmented rows.
_RIDGE = np.float32(1.5e-7)
_LOCK = RLock()


@lru_cache(maxsize=1)
def _register():
    from .joint.cuda_build import load

    base = Path(__file__).parent / "cuda" / "mge"
    return load(
        base.with_suffix(".cc"), base.with_suffix(".cu").read_bytes(), ["MgeSolve"]
    )


def unavailable(design, data):
    """Check eligibility before tracing the solve. Never retry failed members."""
    if design.ndim != 2 or data.shape != (design.shape[0],):
        return "expected a design matrix (m, n) and data vector (m,)"
    if design.dtype != jnp.float32 or data.dtype != jnp.float32:
        return "requires float32 design and data"
    m, n = design.shape
    if not 1 <= n <= 128 or not 1 <= m <= 128 * 65535:
        return "requires 1..128 columns and 1..8388480 rows"
    if (
        jax.config.jax_disable_jit
        or getattr(jax.config.jax_default_device, "platform", "gpu") != "gpu"
    ):
        return "requires JIT-enabled CUDA execution"
    if jax.default_backend() != "gpu" or len(jax.local_devices()) != 1:
        return "select a single NVIDIA GPU with CUDA_VISIBLE_DEVICES"
    try:
        with _LOCK:
            _register()
    except (OSError, RuntimeError, CalledProcessError, AttributeError) as exc:
        return str(exc)
    return None


def auto_solver_settings(design, data):
    """Identify the numerical path of an automatic all-Gaussian fit."""
    fast = unavailable(design, data) is None
    return {
        "version": 1,
        "backend": "fast_nnls" if fast else "jaxnnls",
        "dtype": np.dtype(design.dtype).name,
        "relative_ridge": float(_RIDGE if fast else 10 * np.finfo(design.dtype).eps),
    }


def _face(design, data):
    m, n = design.shape
    # One Gram per strip; only large tableaux spill out of shared memory.
    scratch = ((m + 127) // 128 + (2 if n > 64 else 0)) * n * (n + 1)
    outputs = tuple(
        jax.ShapeDtypeStruct(shape, jnp.float32) for shape in ((n,), (n, n), (scratch,))
    )
    x, inverse, _ = jax.ffi.ffi_call(
        "mj_MgeSolve", outputs, vmap_method="broadcast_all"
    )(design, data, stabilizer=_RIDGE)
    return x, inverse, jnp.asarray(_RIDGE)


def _portable_face(design, data):
    # A GPU-default process can explicitly lower a jitted auto solve to CPU.
    # Keep the while-loop inside the custom VJP, not in a differentiated cond.
    from ..linear_solver import fnnls_jax

    x, _ = fnnls_jax(design, data)
    eta = jnp.asarray(10 * jnp.finfo(design.dtype).eps, dtype=design.dtype)
    free = x > 0
    gram = design.T @ design
    gram = gram + jnp.diag(eta * jnp.diag(gram))
    mask = free[:, None] & free[None, :]
    face = jnp.where(mask, gram, jnp.eye(x.size, dtype=x.dtype))
    return x, jnp.where(mask, jnp.linalg.inv(face), 0), eta


# Stage even eager calls so explicitly placed inputs select the lowering target.
@partial(jax.jit, static_argnums=(2,), inline=True)
def _dispatch(design, data, auto):
    return jax.lax.platform_dependent(
        design, data, cuda=_face, default=_portable_face if auto else None
    )


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def coefficients(design, data, auto):
    return _dispatch(design, data, auto)[0]


def _forward(design, data, auto):
    x, inverse, eta = _dispatch(design, data, auto)
    return x, (design, data, x, inverse, eta)


@jax.default_matmul_precision("highest")
def _backward(auto, context, cotangent):
    # Differentiate the free-set equations Hx=A'b, H=A'A+eta diag(A'A).
    # Binding coordinates have zero derivative. The likelihood does not score
    # the regularizer, so detaching x in the image residual is not equivalent.
    A, b, x, inverse, eta = context
    u = inverse @ cotangent
    db = A @ u
    dA = jnp.outer(b - A @ x, u) - jnp.outer(db, x) - 2 * eta * A * (x * u)
    return dA, db


coefficients.defvjp(_forward, _backward)
