"""Run one source density and preconditioner per process for independent GPU peaks."""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig


def measure(side, preconditioner):
    device = jax.devices()[0]
    axis = np.linspace(-15.5, 15.5, side)
    anchors = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    shear = Shear(0.01, 0.05)
    shear.gamma1.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(anchors),
        unstructured_config=UnstructuredConfig(
            first_order_method="graph",
            max_neighbors=48,
            max_reg_neighbors=48,
            chunk_size=128,
            reg_bandwidth_scale=3,
        ),
        regularization_type="first-order",
        log_lambda_reg=np.log(0.1),
    )
    source.log_lambda_reg.to_dynamic()
    image = np.linspace(0, 1, 1024).reshape(32, 32)
    model = PixelizedImageProbModelOperator(
        image,
        np.ones_like(image),
        np.ones((1, 1)),
        1.0,
        PhysicalModel(lens_mass=[shear], source_light=[source]),
        image_plane_anchors=anchors,
        preconditioner_type=preconditioner,
        block_size=16,
    )
    theta = model.get_values()
    np.testing.assert_allclose(theta, [0.01, np.log(0.1)], rtol=1e-6)
    check = jax.jit(model.grid_diagnostics)
    start = time.perf_counter()
    run = jax.jit(model.reconstruct).lower(theta).compile()
    compile_seconds = time.perf_counter() - start
    for gamma, strength in [(0.01, 0.1), (0.22, 0.1), (0.22, 1e-6)]:
        params = jnp.asarray([gamma, np.log(strength)], dtype=theta.dtype)
        assert check(params)["valid"]
        jax.block_until_ready(run(params))
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            result = jax.block_until_ready(run(params))
            samples.append(1000 * (time.perf_counter() - start))
        info = result.solver_info
        print(
            json.dumps(
                {
                    "gpu": device.device_kind,
                    "jax": jax.__version__,
                    "dtype": str(theta.dtype),
                    "nodes": len(anchors),
                    "method": preconditioner,
                    "shear": gamma,
                    "strength": strength,
                    "iterations": int(info.n_iter),
                    "converged": bool(info.converged),
                    "residual": float(info.residual_norm),
                    "median_ms": float(np.median(samples)),
                    "compile_seconds": compile_seconds,
                    "temporary_bytes": run.memory_analysis().temp_size_in_bytes,
                    "peak_bytes": device.memory_stats()["peak_bytes_in_use"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", type=int)
    parser.add_argument("preconditioner", choices=("jacobi", "block"))
    args = parser.parse_args()
    measure(args.side, args.preconditioner)
