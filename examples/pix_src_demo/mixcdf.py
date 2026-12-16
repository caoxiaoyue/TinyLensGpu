"""Reconstruct a synthetic Einstein ring with a dense MixCDF source fit."""

import jax.numpy as jnp
import numpy as np

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import SIS, PhysicalModel, PixelizedSourceModel


def reconstruct(*, n=16, projection_n=None, nsub=4, fixed_grid=None, theta_E=0.6):
    """Evaluate one trial radius. Pass a previous result.source_grid to freeze it."""
    # Center-sampled circular Gaussian behind an SIS, with a delta-function PSF.
    dpix = 0.08
    axis = (np.arange(24) - 11.5) * dpix
    radius = np.hypot(axis[:, None], axis[None, :])
    ring = np.exp(-0.5 * ((radius - 0.6) / 0.09) ** 2)
    noise = np.full_like(ring, 0.03)
    image = ring + np.random.default_rng(25).normal(size=ring.shape) * noise

    einstein_radius = ParamU("theta_E", 0.6)
    einstein_radius.to_dynamic()
    source = PixelizedSourceModel(
        n=n,
        source_grid_type="mixture_cdf",
        interpolation="bilinear",
        regularization_geometry="metric_energy",
        regularization_type="first-order",
        log_lambda_reg=np.log(10.0),
        adaptive_reg_weighting_scheme="derivative",
        adaptive_reg_rho=2.0,
        adaptive_reg_projection_n=projection_n,
    )
    model = PhysicalModel(
        lens_mass=[SIS(theta_E=einstein_radius, center_x=0.0, center_y=0.0)],
        source_light=[source],
    )
    fit = PixelizedImageProbModel(
        image_data=image,
        noise_map=noise,
        psf_kernel=np.ones((1, 1)),
        dpix=dpix,
        phys_model=model,
        adapt_image=image,  # No foreground in this mock.
        fixed_source_grid=fixed_grid,
        nsub=nsub,
        solver_type="cholesky",
    )
    return fit.evaluate_with_diagnostics(jnp.array([theta_E]))


if __name__ == "__main__":
    result, diagnostics = reconstruct()
    if not diagnostics.valid:
        raise RuntimeError("Invalid source reconstruction")
    dx = np.diff(result.source_grid.x_axis)
    print(f"Log evidence {result.log_evidence:.3f}")
    print(f"Source x spacing {dx.min():.5f} to {dx.max():.5f} arcsec")
