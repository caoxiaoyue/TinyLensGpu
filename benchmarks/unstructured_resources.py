"""One GPU resource measurement per process. See issue 27 for the sweep."""

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from tempfile import TemporaryFile
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from scipy.ndimage import binary_dilation, convolve

from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import SIS, PhysicalModel
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig

SIZES = {128: 500, 256: 2000, 512: 5000, 1024: 10000, 2048: 20000, 4096: 50000}
PSF = np.array([[0, 1, 0], [1, 6, 1], [0, 1, 0]]) / 10


def scene(args, report):
    side = args.side
    count = SIZES[side]
    scale = 3.2 / side
    axis = (np.arange(side) - (side - 1) / 2) * scale
    r = np.hypot(axis, axis[:, None])
    fit = (abs(r - 1) >= 0.24) & (abs(r - 1) <= 0.52)
    render = binary_dilation(fit, structure=PSF != 0)
    report.update(
        fit=int(fit.sum()),
        halo=int((render & ~fit).sum()),
        rays=int(render.sum()) * args.nsub**2,
        nodes=count,
        psf=PSF.tolist(),
    )
    x = axis * (1 - 1 / r)
    y = x.T
    image = np.exp(-((x - 0.32) ** 2 + (y - 0.12) ** 2) / 0.012)
    image += 0.7 * np.exp(-((x + 0.21) ** 2 + (y + 0.3) ** 2) / 0.004)
    image = convolve(image, PSF) + np.random.default_rng(27).normal(0, 0.05, r.shape)

    # Stagger the two SIS images of a sunflower distribution in source area.
    i = np.arange(count)
    phi = np.pi * (3 - np.sqrt(5)) * i
    radius = np.sqrt(0.21**2 + (0.55**2 - 0.21**2) * (i + 0.5) / count)
    anchors = (radius + (-1.0) ** i)[:, None] * np.column_stack(
        (np.cos(phi), np.sin(phi))
    )
    mass = SIS(1.0, 0.0, 0.0)
    mass.theta_E.to_dynamic()
    config = UnstructuredConfig(
        first_order_method=args.prior,
        bandwidth_scale=2.0,
        reg_bandwidth_scale=5.0,
        max_neighbors=args.width,
        max_reg_neighbors=args.reg_width,
        chunk_size=args.chunk,
    )
    if args.defaults:
        config = UnstructuredConfig(first_order_method=args.prior)
        report.update(
            width=config.max_neighbors,
            reg_width=config.max_reg_neighbors,
            chunk=config.chunk_size,
        )
    report["grid"] = asdict(config)
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=count,
        unstructured_config=config,
        regularization_type="first-order",
        log_lambda_reg=np.log(100.0),
    )
    source.log_lambda_reg.to_dynamic()
    options = (
        {}
        if args.defaults
        else dict(
            preconditioner_type=args.preconditioner,
            block_size=8,
            slq_seed=27,
            slq_probe_count=args.probes,
            slq_lanczos_steps=args.steps,
        )
    )
    model = PixelizedImageProbModelOperator(
        image,
        np.full_like(image, 0.05),
        PSF,
        scale,
        PhysicalModel(lens_mass=[mass], source_light=[source]),
        mask=~fit,
        image_plane_anchors=anchors,
        nsub=args.nsub,
        **options,
    )
    report.update(
        probes=model.slq_probe_count,
        steps=model.slq_lanczos_steps,
        seed=model.slq_seed,
        preconditioner=model.preconditioner_type,
    )
    return model


def measure(args, report):
    (device,) = jax.devices()
    assert device.platform == "gpu"
    report.update(
        gpu=device.device_kind,
        python=platform.python_version(),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        numpy=np.__version__,
        cuda=device.client.platform_version,
    )
    model = scene(args, report)
    theta = model.get_values()
    np.testing.assert_allclose(theta, [1.0, np.log(100.0)], rtol=1e-6)
    report.update(
        dtype=str(theta.dtype), rtol=model.pcg_rtol, max_iter=model.pcg_max_iter
    )
    params = [theta, theta + jnp.array([0.0001, 0.01], dtype=theta.dtype)]
    report["params"] = [p.tolist() for p in params]
    check = jax.jit(model.grid_diagnostics)
    report["coverage"] = [{k: v.item() for k, v in check(p).items()} for p in params]
    assert all(row["valid"] for row in report["coverage"]), report["coverage"]
    assert all(row["required_rays"] == report["rays"] for row in report["coverage"])

    def forward(p):
        result = model.evaluate(p)
        return result.log_evidence, result.solver_info

    def reconstruct(p):
        result = model.reconstruct(p)
        return result.source_pixels, result.solver_info

    def timed(name, function):
        stats = report[name] = {}
        start = perf_counter()
        lowered = jax.jit(function).lower(theta)
        stats["lower_s"] = perf_counter() - start
        start = perf_counter()
        run = lowered.compile()
        stats.update(
            compile_s=perf_counter() - start,
            temp_bytes=run.memory_analysis().temp_size_in_bytes,
        )
        print(name, stats, flush=True, file=sys.stderr)
        if stats["temp_bytes"] > device.memory_stats()["bytes_limit"]:
            report["limit"] = f"{name} temporaries exceed the JAX allocator limit"
            report["allocator_limit_bytes"] = device.memory_stats()["bytes_limit"]
            return None
        start = perf_counter()
        jax.block_until_ready(run(theta))
        stats["first_s"] = perf_counter() - start
        samples = stats["warm_s"] = []
        values = []
        for p in params:
            start = perf_counter()
            values.append(jax.block_until_ready(run(p)))
            samples.append(perf_counter() - start)
        stats["peak_bytes"] = device.memory_stats()["peak_bytes_in_use"]
        print(name, samples, flush=True, file=sys.stderr)
        return values

    baseline = timed("reconstruct", reconstruct)
    if baseline is None:
        return
    # Retain the failure mode even if the reconstruction gate stops the run.
    report["reconstruction_checks"] = [
        {
            "finite": bool(np.isfinite(source).all()),
            **{k: v.item() for k, v in info._asdict().items()},
        }
        for source, info in baseline
    ]
    assert all(
        check["converged"] and check["finite"]
        for check in report["reconstruction_checks"]
    ), report["reconstruction_checks"]
    scores = timed("forward", forward)
    if scores is None:
        return
    report["evidence_overhead_s"] = [
        a - b
        for a, b in zip(report["forward"]["warm_s"], report["reconstruct"]["warm_s"])
    ]
    report["pcg"] = [
        {k: v.item() for k, v in info._asdict().items()} for _, info in scores
    ]
    report["scores"] = [s.item() for s, _ in scores]
    assert all(info.converged and np.isfinite(s) and s != -1e10 for s, info in scores)
    gradients = timed("value_grad", jax.value_and_grad(model))
    if gradients is None:
        return
    report["grad_scores"] = [v.item() for v, _ in gradients]
    report["gradients"] = [g.tolist() for _, g in gradients]
    assert np.isfinite(report["gradients"]).all()
    np.testing.assert_allclose(report["scores"], report["grad_scores"], rtol=1e-5)
    assert report["scores"][0] != report["scores"][1]
    report["valid"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", type=int, choices=SIZES)
    parser.add_argument(
        "--preconditioner", choices=("jacobi", "block"), default="jacobi"
    )
    parser.add_argument("--prior", choices=("graph", "mls"), default="graph")
    for key, default in {
        "width": 24,
        "reg_width": 32,
        "chunk": 8192,
        "nsub": 1,
        "probes": 4,
        "steps": 12,
    }.items():
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument(
        "--defaults",
        action="store_true",
        help="Use library grid and operator settings, overriding all but side, prior and nsub",
    )
    args = parser.parse_args()
    report = dict(vars(args))
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdigit(), "Expose one GPU by index"
    query = [
        "nvidia-smi",
        "-i",
        gpu,
        "--query-gpu=memory.used,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    with (
        TemporaryFile(mode="w+") as log,
        subprocess.Popen(query + ["-lms", "100"], stdout=log) as monitor,
    ):
        try:
            with jax.experimental.disable_x64():
                measure(args, report)
        finally:
            monitor.terminate()
            monitor.wait()
            log.seek(0)
            samples = [line.strip().split(", ") for line in log]
            report.update(
                peak_device_mib=max(int(s[0]) for s in samples),
                total_mib=int(samples[0][1]),
                driver=samples[0][2],
            )
            print(json.dumps(report), flush=True)
