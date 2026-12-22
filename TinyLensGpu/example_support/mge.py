"""Solver and precision policy for stages with two MGE foreground groups."""

from functools import wraps
from inspect import signature

import jax
import numpy as np

from TinyLensGpu.utils.fast_nnls import FastNNLSOptions, mge
from TinyLensGpu.utils.fast_nnls.precision import enable_x64


def init_mass_solver_settings(cfg, fit_mask):
    """Resolve automatic NNLS before checkpoint lookup without rendering."""
    columns = 2 * cfg.n_gaussians_lens + cfg.n_gaussians_src
    # prepare_linear_system appends a default-precision identity and zeros.
    rows = np.count_nonzero(~np.asarray(fit_mask, dtype=bool)) + columns
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    return mge.auto_solver_settings(
        jax.ShapeDtypeStruct((rows, columns), dtype),
        jax.ShapeDtypeStruct((rows,), dtype),
    )


def pixelized_mge_precision(cfg, fit_mask):
    """Scope construction, sampling and replay to the same working precision."""
    double = jax.config.x64_enabled
    if cfg.backend == "dense" and not double:
        # Standard FP32 normal equations can round away the lens-light prior
        # before factorization. Use FP64 unless mixed-precision Schur is available.
        double = not FastNNLSOptions().use_joint(
            np.float32, cfg.nsrc**2, 2 * cfg.n_gaussians_lens,
            pixels=np.count_nonzero(~fit_mask),
        )
    return enable_x64(double)


def pixelized_mge_stage(stage):
    """Keep the precision scope around JAX lowering as well as model setup."""
    params = signature(stage)

    @wraps(stage)
    def run(*args, **kwargs):
        bound = params.bind(*args, **kwargs).arguments
        # Comparison stages receive the observation as one inputs dictionary.
        observation = bound.get("inputs", bound)
        with pixelized_mge_precision(bound["cfg"], observation["fit_mask"]):
            return stage(*args, **kwargs)

    return run


def dense_mge_inputs(image, noise, psf):
    """Normalize host arrays, including rescaled noise and FITS replay data."""
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    return tuple(np.asarray(array, dtype=dtype) for array in (image, noise, psf))
