"""Fit the Einstein radius of a synthetic ring with differentiable dense NNLS.

Run directly after installing TinyLensGpu. No external data or checkpoints.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, SIE


def build_model():
    dpix = 0.05
    axis = (np.arange(32) - 15.5) * dpix
    radius = np.hypot(axis[:, None], axis[None, :])
    image = np.exp(-0.5 * ((radius - 0.42) / 0.085) ** 2)
    lens = SIE(theta_E=0.39, center_x=0.0, center_y=0.0, e1=0.0, e2=0.0)
    lens.theta_E.to_dynamic()
    for param in (lens.e1, lens.e2, lens.center_x, lens.center_y):
        param.to_static()
    source = PixelizedSourceModel(n=15, log_lambda_reg=0.0)
    source.log_lambda_reg.to_static()
    return PixelizedImageProbModel(
        image_data=image.astype("f4"),
        noise_map=np.full_like(image, 0.04, dtype="f4"),
        psf_kernel=np.ones((1, 1), dtype="f4"),
        dpix=dpix,
        phys_model=PhysicalModel(
            lens_mass=[lens], source_light=[source], lens_light=[]
        ),
        fixed_source_bbox=(-0.75, 0.75, -0.75, 0.75),
        solver_type="nnls",
    )


def main():
    model = build_model()
    value_grad = jax.jit(jax.value_and_grad(model))

    def objective(theta):
        value, grad = jax.device_get(value_grad(jnp.asarray(theta, dtype="f4")))
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError("Invalid NNLS evaluation")
        return -float(value), -np.asarray(grad, dtype=float)

    start = np.asarray(model.get_values(), dtype=float)
    initial, _ = objective(start)
    fit = minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.34, 0.50)],
        options={"ftol": 1e-6, "maxls": 40},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    print(
        f"Einstein radius: {fit.x[0]:.5f} arcsec; score: {-initial:.3f} -> {-fit.fun:.3f}"
    )

    # The reconstruction uses the free-set derivative, not the scalar score rule.
    reconstruct = jax.jit(model.evaluate)

    def pixels(theta):
        return reconstruct(theta).source_pixels

    theta = jnp.asarray(fit.x, dtype="f4")
    source, derivative = jax.jit(lambda t: jax.jvp(pixels, (t,), (jnp.ones_like(t),)))(
        theta
    )
    print(
        f"Peak source brightness: {source.max():.4f}; |ds/dθ|: {jnp.linalg.norm(derivative):.4f}"
    )


if __name__ == "__main__":
    main()
