"""Reconstruct an analytic, noisy SIS mock on a moving source grid."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.signal import convolve2d

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.ObservationModel import (
    InversionResult,
    PixelizedImageProbModel,
    write_source_fits,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import SIS, GaussianEllipse, PhysicalModel
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig

RADIUS = 0.55
SCALE = 0.08
NODES = 32


def mock(joint):
    """Trace a Gaussian analytically, independently of the MLS reconstruction."""
    y, x = (np.indices((24, 24)) - 11.5) * SCALE
    r = np.hypot(x, y)
    bx, by = x * (1 - RADIUS / r), y * (1 - RADIUS / r)
    image = np.exp(-((bx - 0.10) ** 2 + (by + 0.04) ** 2) / (2 * 0.14**2))
    if joint:
        image += 0.2 * np.exp(-(r**2) / (2 * 0.16**2)) / (2 * np.pi * 0.16**2)
    psf = np.outer([1, 4, 1], [1, 4, 1]) / 36
    noise = np.full_like(image, 0.03)
    image = convolve2d(image, psf, mode="same")
    image += np.random.default_rng(25).normal(size=image.shape) * noise
    return image, noise, psf, r > 0.9


def build_model(placement, joint, operator):
    image, noise, psf, mask = mock(joint)
    mass = SIS(0.49, 0.0, 0.0)
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=NODES,
        unstructured_config=UnstructuredConfig(
            placement=placement,
            power=1,
            mixing_fraction=0.5,
            seed=41,
            bandwidth_scale=5,
            reg_bandwidth_scale=4,
            max_neighbors=NODES,
            max_reg_neighbors=NODES,
            chunk_size=64,
            first_order_method="graph",
        ),
        regularization_type="first-order",
        log_lambda_reg=np.log(10.0),
    )
    mass.theta_E.to_dynamic()
    source.log_lambda_reg.to_dynamic()
    light = [GaussianEllipse(1.0, 0.16, 0.0, 0.0, 0.0, 0.0)] if joint else []
    backend = PixelizedImageProbModel
    options = {"solver_type": "cholesky"}
    if operator:
        backend = PixelizedImageProbModelOperator
        options = {
            "solver_type": "pcg",
            "preconditioner_type": "block",
            "block_size": 8,
            "slq_seed": 9,
            "slq_probe_count": NODES,
            "slq_lanczos_steps": NODES,
        }
    return backend(
        image,
        noise,
        psf,
        SCALE,
        PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=light),
        source_seed_image=image if placement == "brightness" else None,
        mask=mask,
        nsub=1,
        **options,
    )


@dataclass
class Fit:
    result: InversionResult
    radius: float
    log_strength: float
    initial_score: float


def invalid_fit(model, theta):
    _, diagnostics = model.evaluate_with_diagnostics(jnp.asarray(theta))
    return RuntimeError(
        f"Invalid fit or gradient at {theta}: {diagnostics.invalid_reason}, "
        f"grid {model.grid_diagnostics(jnp.asarray(theta))}"
    )


def optimize_lens(model):
    value_grad = jax.jit(jax.value_and_grad(make_likelihood(model)))

    def objective(theta):
        score, gradient = value_grad(jnp.asarray(theta))
        if not np.isfinite(score) or score <= -1e10 or not np.isfinite(gradient).all():
            raise invalid_fit(model, theta)
        return -float(score), -np.asarray(gradient)

    start = np.asarray(model.get_values())
    loss, grad = objective(start)
    initial = -loss
    print(f"Initial log evidence gradient {-grad}")
    opt = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.45, 0.65), np.log([1e-3, 1e5])],
    )
    print(f"L-BFGS-B {opt.message}, {start} -> {opt.x}, score {initial} -> {-opt.fun}")
    if not opt.success or -opt.fun <= initial or abs(opt.x[0] - RADIUS) >= 0.02:
        raise RuntimeError("Mock optimization failed to improve and recover the radius")
    return opt.x, initial


def run(path, *, placement="uniform", optimize=False, joint=False, operator=False):
    with jax.experimental.enable_x64():
        model = build_model(placement, joint, operator)
        theta = np.array([RADIUS, np.log(10.0)])
        if optimize:
            theta, initial = optimize_lens(model)
        result = jax.jit(model.evaluate)(jnp.asarray(theta))
        if not np.isfinite(result.log_evidence) or result.log_evidence <= -1e10:
            raise invalid_fit(model, theta)
        if operator:
            print(f"PCG {result.solver_info}")
        print(
            f"score {float(result.log_evidence)}, lens amplitudes {result.lens_amplitudes}"
        )
        write_source_fits(
            path,
            result,
            intensity_unit="Jy/arcsec2",
            image_plane_anchors=model.sim_obj.grid_builder.anchors,
            raster_shape=(80, 80),
            extent=(-1, 1, -1, 1),
        )
        return Fit(result, *theta, initial if optimize else float(result.log_evidence))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="New source FITS file")
    parser.add_argument(
        "--placement", choices=["uniform", "brightness"], default="uniform"
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Fit radius and log strength with L-BFGS-B",
    )
    parser.add_argument(
        "--joint", action="store_true", help="Simulate and solve for foreground light"
    )
    parser.add_argument(
        "--operator", action="store_true", help="Use PCG with fixed-probe SLQ"
    )
    run(**vars(parser.parse_args()))
