"""First-order differentiable NNLS for symmetric positive definite systems."""

from dataclasses import dataclass, replace
from functools import lru_cache, partial
from subprocess import CalledProcessError
import warnings

import jax
import jax.numpy as jnp

from . import solver


@lru_cache(maxsize=1)
def _cuda_error():
    """Probe both FFI libraries before tracing any custom calls."""
    if jax.default_backend() != "gpu":
        return "JAX has no default NVIDIA GPU"
    devices = jax.local_devices()
    if len(devices) != 1 or not hasattr(devices[0], "compute_capability"):
        return "select a single NVIDIA GPU with CUDA_VISIBLE_DEVICES"
    from . import gpu

    try:
        gpu.register(blocked=True)
        gpu.register()
    except (OSError, RuntimeError, CalledProcessError, AttributeError) as exc:
        return str(exc)
    return None


@dataclass(frozen=True)
class FastNNLSOptions:
    """Static NNLS controls. Auto falls back only before numerical execution."""

    backend: str = "auto"
    logdet_pivot_max: float | None = None
    algorithm: str = 'auto'

    def __post_init__(self):
        if self.backend not in ("auto", "jax", "cuda"):
            raise ValueError("backend must be 'auto', 'jax' or 'cuda'")
        if self.algorithm not in ('auto', 'standard', 'block_schur'):
            raise ValueError('algorithm must be auto, standard or block_schur')
        if self.algorithm == 'block_schur' and self.backend == 'jax':
            raise ValueError('block_schur requires CUDA, not the JAX backend')
        # Validate the optional pivot threshold without initializing a device.
        replace(solver.FP32, logdet_pivot_max=self.logdet_pivot_max)

    def resolve(self, dtype, size):
        """Check CUDA eligibility, not the eventual JIT execution platform."""
        if self.backend != "jax":
            if jax.config.jax_disable_jit:
                # Without staging, platform_index follows the default device,
                # not necessarily the device of explicitly placed inputs.
                reason = "CUDA NNLS requires JIT-enabled platform dispatch"
            elif dtype != jnp.float32 or size > 8192:
                reason = "CUDA NNLS requires float32 and at most 8192 unknowns"
            else:
                reason = _cuda_error()
                if reason is None:
                    return replace(solver.FP32, logdet_pivot_max=self.logdet_pivot_max)
                if self.backend == "auto" and jax.default_backend() == "gpu":
                    warnings.warn(
                        f"Using JAX NNLS instead of CUDA: {reason}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            if self.backend == "cuda":
                raise RuntimeError(reason)
        return solver.Options(backend="jax", logdet_pivot_max=self.logdet_pivot_max)

    def dispatch(self, fn, *args, size):
        """Use the compiled target, not the host's default device, for FFI."""
        opts = self.resolve(args[0].dtype, size)
        if opts.backend == "jax":
            return fn(*args, opts=opts)
        return _on_platform(fn, opts, self.backend == "auto", *args)


# Stage the choice even for eager calls with explicitly placed arrays. Without
# a default branch, forced CUDA fails at lowering on any other platform.
@partial(jax.jit, static_argnums=(0, 1, 2), inline=True)
def _on_platform(fn, opts, auto, *args):
    portable = solver.Options(backend="jax", logdet_pivot_max=opts.logdet_pivot_max)
    return jax.lax.platform_dependent(
        *args,
        cuda=partial(fn, opts=opts),
        default=partial(fn, opts=portable) if auto else None,
    )


@jax.default_matmul_precision("highest")
def solve(h, b, options=FastNNLSOptions()):
    """Return x, full Cholesky L and diagnostics for min ½ xᵀHx − bᵀx, x≥0.

    Pass one SPD matrix and vector of matching float32/64 dtype. Vmap over
    systems; check info.converged before using the result. First derivatives
    use the free principal system, choosing the binding branch at exact ties.
    """
    return options.dispatch(solver.solve, h, b, size=b.size)


__all__ = ["FastNNLSOptions", "solve"]
