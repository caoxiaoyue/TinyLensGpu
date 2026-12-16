"""Measure one dynamic source configuration per process. See docs/validation/adaptive-source-resources.md."""

import argparse
from importlib import metadata
import json
import os
import platform
from statistics import median
import subprocess
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, Shear
from TinyLensGpu.utils.lensing import MixtureCDFConfig


def model(args, dense=False):
    gamma = ParamU("gamma1", 0.1)
    gamma.to_dynamic()
    source = PixelizedSourceModel(
        args.grid,
        log_lambda_reg=np.log(args.strength),
        source_grid_type=args.geometry,
        mixture_cdf_config=(
            MixtureCDFConfig(weighting="snr", power=2) if args.geometry == "mixture_cdf" else None
        ),
        regularization_geometry="metric_energy",
        regularization_type="first-order",
        adaptive_reg_weighting_scheme="derivative",
        adaptive_reg_rho=2.3,
        adaptive_reg_envelope="asinh",
        adaptive_reg_projection_n=args.projection,
        interpolation="bilinear",
    )
    y, x = np.mgrid[:16, :16] - 7.5
    image = np.exp(-((np.hypot(x, y) - 5) ** 2) / 2) * (1 + x / 10)
    common = dict(
        image_data=image,
        noise_map=np.full_like(image, 0.1),
        mask=np.hypot(x, y) > 7.5,
        dpix=0.1,
        nsub=2,
        adapt_image=image,
        psf_kernel=np.array([[0, 1, 0], [1, 6, 1], [0, 1, 0]]) / 10,
        phys_model=PhysicalModel(lens_mass=[Shear(gamma, 0.03)], source_light=[source]),
    )
    if dense:
        return PixelizedImageProbModel(**common, solver_type="cholesky")
    fit = PixelizedImageProbModelOperator(
        **common,
        solver_type="pcg",
        preconditioner_type="block",
        block_size=4,
        evidence_logdet=args.estimator,
        evidence_block_size=2,
        slq_seed=17,
        slq_probing_stride=args.stride,
        slq_lanczos_steps=args.steps,
    )
    fit.pcg_rtol = 1e-10 if jax.config.x64_enabled else 1e-5
    fit.pcg_max_iter = args.iterations
    return fit


def mapping_and_projection(fit):
    # Instrument the production kernels separately. Projection may retrace
    # fitted rays when the reference has its own resolution.
    import caskade as ck

    def mapping(theta):
        with ck.ActiveContext(fit):
            fit.fill_params(theta)
            bbox, data, *_ = fit._mapping_terms()
            return bbox, data

    def projection(inputs):
        theta, (bbox, data) = inputs
        with ck.ActiveContext(fit):
            fit.fill_params(theta)
            return fit._project_reference(data, bbox)

    return mapping, projection


def measure(fn, inputs, repeats):
    jax.block_until_ready(inputs)
    start = perf_counter()
    lowered = jax.jit(jax.vmap(fn)).lower(inputs)
    traced = perf_counter()
    executable = lowered.compile()
    compiled = perf_counter()
    stats = executable.memory_analysis()
    size = (
        stats.temp_size_in_bytes
        + stats.argument_size_in_bytes
        + stats.output_size_in_bytes
        - stats.alias_size_in_bytes
    )
    jax.block_until_ready(executable(inputs))
    samples = []
    for _ in range(repeats):
        start_run = perf_counter()
        result = jax.block_until_ready(executable(inputs))
        samples.append(perf_counter() - start_run)
    return result, dict(
        lower_s=traced - start,
        compile_s=compiled - traced,
        samples_s=samples,
        trials_per_s=len(jax.tree.leaves(inputs)[0]) / median(samples),
        executable_bytes=size,
        temporary_bytes=stats.temp_size_in_bytes,
    )


def run(args):
    jax.config.update("jax_enable_x64", args.precision == "float64")
    device = jax.devices()[0]
    if device.platform != args.platform:
        raise RuntimeError(f"Requested {args.platform}, got {device}")
    theta = jnp.linspace(0.13, 0.15, args.batch)[:, None]
    fit = model(args)
    row = dict(
        vars(args),
        device=device.device_kind,
        python=platform.python_version(),
        versions={
            name: metadata.version(name)
            for name in ("jax", "jaxlib", "numpy", "caskade")
        },
        shear=theta.ravel().tolist(),
        rtol=fit.pcg_rtol,
    )
    result, row["evaluate"] = measure(fit.evaluate, theta, args.repeats)
    row["peak_device_bytes_in_use"] = (device.memory_stats() or {}).get(
        "peak_bytes_in_use"
    )
    row["os"] = platform.platform()
    row["slq_seed"] = 17
    row["max_iterations"] = args.iterations
    row["preallocate"] = os.getenv("XLA_PYTHON_CLIENT_PREALLOCATE")
    if device.platform == "gpu":
        row["visible_devices"] = os.getenv("CUDA_VISIBLE_DEVICES")
        row["runtime"] = device.client.platform_version
        for name in (
            "jax-cuda12-plugin",
            "jax-cuda12-pjrt",
            "nvidia-cuda-runtime-cu12",
        ):
            try:
                row["versions"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        try:
            row["driver"] = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,uuid,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                capture_output=True,
                timeout=10,
            ).stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            row["driver"] = None
    mapping, projection = mapping_and_projection(fit)
    mapped, row["mapping"] = measure(mapping, theta, args.repeats)
    _, row["projection_only"] = measure(projection, (theta, mapped), args.repeats)
    _, row["reconstruct"] = measure(fit.reconstruct, theta, args.repeats)
    row["evidence_increment_s"] = median(row["evaluate"]["samples_s"]) - median(
        row["reconstruct"]["samples_s"]
    )
    if result.source_pixels.dtype != np.dtype(args.precision):
        raise RuntimeError("Unexpected source precision")
    info = result.solver_info
    row.update(
        converged=info.converged.tolist(),
        iterations=info.n_iter.tolist(),
        residual_norm=info.residual_norm.tolist(),
        score=result.log_evidence.tolist(),
    )
    valid = (
        np.asarray(info.converged)
        & np.isfinite(row["score"])
        & (np.array(row["score"]) != -1e10)
    )
    row["valid"] = valid.tolist()
    row["valid_trials_per_s"] = row["evaluate"]["trials_per_s"] * valid.mean()
    if args.grid <= 16:
        reference, row["dense"] = measure(
            model(args, dense=True).evaluate, theta, args.repeats
        )
        compare(row, result, reference, valid, "")
        if args.precision == "float32":
            with jax.experimental.enable_x64():
                theta64 = jnp.linspace(0.13, 0.15, args.batch)[:, None]
                reference = jax.jit(jax.vmap(model(args, dense=True).evaluate))(theta64)
        compare(row, result, reference, valid, "_vs_f64")
    return row


def compare(row, result, reference, valid, suffix):
    expected = np.asarray(reference.source_pixels, dtype=float)
    score = np.asarray(reference.log_evidence, dtype=float)
    norm = np.linalg.norm(expected, axis=1)
    ok = valid & np.isfinite(score) & (score != -1e10) & np.isfinite(norm) & (norm > 0)
    error = np.linalg.norm(np.asarray(result.source_pixels) - expected, axis=1)
    row["source_relative_error" + suffix] = [
        float(e / n) if use else None for e, n, use in zip(error, norm, ok)
    ]
    row["score_error" + suffix] = [
        float(e) if use else None
        for e, use in zip(np.asarray(result.log_evidence) - score, ok)
    ]
    row["dense_score" + suffix] = score.tolist()


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument(
        "--precision", choices=["float32", "float64"], default="float32"
    )
    parser.add_argument(
        "--geometry", choices=["mixture_cdf", "uniform"], default="mixture_cdf"
    )
    parser.add_argument(
        "--estimator", choices=["slq", "block", "overlap"], default="slq"
    )
    parser.add_argument("--strength", type=float, default=3.7)
    for key, default in dict(
        grid=8, batch=1, projection=8, repeats=5, iterations=400, stride=2, steps=8
    ).items():
        parser.add_argument("--" + key, type=int, default=default)
    args = parser.parse_args()
    if (
        min(args.batch, args.repeats) < 1
        or args.iterations < 0
        or not 0 < args.strength < np.inf
    ):
        parser.error(
            "Require positive batch, repeats and finite strength, and nonnegative iterations"
        )
    print(json.dumps(finite_json(run(args)), allow_nan=False))
