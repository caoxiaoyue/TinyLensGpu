"""Self-contained synthetic strong-lens fixture and timing helper.

Builds the synthetic 100x100 SIE/EPL + Sersic + Gaussian-source observation
purely from maintained ``TinyLensGpu`` modules (zero external data or directory
dependencies).
"""

from __future__ import annotations

import math
import time
from functools import lru_cache

import jax
import numpy as np

import TinyLensGpu  # noqa: F401  (initializes JAX backend for caskade)
from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.parametric import LensSimulator
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    EPL,
    GaussianEllipse,
    PhysicalModel,
    SIE,
    SersicEllipse,
)
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import (
    PixelizedSourceModel,
)


def bench_fn(fn, *args, warmup: int = 3, repeats: int = 12):
    """Return synchronized (median_ms, min_ms, last_output) for a JAX callable."""
    out = None
    sync = lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a
    for _ in range(warmup):
        out = fn(*args)
        jax.tree_util.tree_map(sync, out)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.tree_util.tree_map(sync, out)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times)), float(np.min(times)), out


def make_gaussian_psf(dpix: float, sigma_arcsec: float, size: int = 15) -> np.ndarray:
    """Create a normalized 2D Gaussian PSF kernel."""
    ax = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    psf = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma_arcsec**2))
    psf /= psf.sum()
    return psf.astype(np.float32)


@lru_cache(maxsize=4)
def synthesize_observation(
    *,
    psf_sigma_override: float | None = None,
    lens_light_mode: str = "sersic",
):
    """Synthesize deterministic noisy image, noise map, PSF, mask, and adapt arc."""
    dpix = 0.05
    npix = 100
    psf_sigma = 0.05 if psf_sigma_override is None else float(psf_sigma_override)
    psf_base = make_gaussian_psf(dpix, 0.05, size=15)
    psf_used = make_gaussian_psf(dpix, psf_sigma, size=15)

    # Mask outside r = 1.90 arcsec -> ~4548 active fit pixels
    coords = (np.arange(npix, dtype=np.float64) - (npix - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    mask = np.hypot(xx, yy) > 1.90

    sie_true = SIE(theta_E=1.0, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
    src_true = GaussianEllipse(
        flux=1.0, sigma=0.15, e1=0.0, e2=0.0, center_x=0.1, center_y=0.1,
    )
    ll_true = SersicEllipse(
        R_sersic=1.0, n_sersic=4.0, Ie=30.0, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0,
    )
    sim_cfg = SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf_used, nsub=8)

    sim_src = LensSimulator(PhysicalModel(lens_mass=[sie_true], source_light=[src_true]), sim_cfg)
    src_noiseless = np.asarray(sim_src.simulate(use_linear=False), dtype=np.float32)

    sim_full = LensSimulator(
        PhysicalModel(lens_mass=[sie_true], source_light=[src_true], lens_light=[ll_true]),
        SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf_base, nsub=8),
    )
    full_noiseless = np.asarray(sim_full.simulate(use_linear=False), dtype=np.float32)

    # Consistent Gaussian noise RMS from full noiseless flux (exposure=100, bg=0.05)
    noise = np.sqrt(np.maximum(full_noiseless, 0.0) / 100.0 + 0.05**2).astype(np.float32)
    rng = np.random.default_rng(42)
    noisy_src = (src_noiseless + rng.normal(0.0, noise)).astype(np.float32)
    noisy_full = (
        np.asarray(
            LensSimulator(
                PhysicalModel(lens_mass=[sie_true], source_light=[src_true], lens_light=[ll_true]),
                sim_cfg,
            ).simulate(use_linear=False),
            dtype=np.float32,
        )
        + rng.normal(0.0, noise)
    ).astype(np.float32)

    image = noisy_src if lens_light_mode == "none" else noisy_full
    bbox = (-0.3, 0.5, -0.3, 0.5)
    return image, noise, psf_used, mask, dpix, bbox, src_noiseless


def build_synthetic_model(
    *,
    source_n: int = 80,
    nsub: int = 4,
    interpolation: str = "cubic_hermite",
    reg_type: str = "first-order",
    lens_light_mode: str = "none",
    adaptive_rho: float = 0.0,
    psf_sigma_override: float | None = None,
    evidence_logdet: str = "block",
    block_size: int = 10,
    use_epl: bool = False,
) -> PixelizedImageProbModelOperator:
    """Build a synthetic operator evidence model ready for profiling or parity checks."""
    image, noise, psf, mask, dpix, bbox, src_noiseless = synthesize_observation(
        psf_sigma_override=psf_sigma_override,
        lens_light_mode=lens_light_mode,
    )

    if use_epl:
        mass = EPL(
            theta_E=ParamU("theta_E", 1.0, prior_type="gaussian", prior_settings=[1.0, 0.1], limits=[0.3, 3.0]),
            gamma=ParamU("gamma", 2.0, prior_type="uniform", prior_settings=[1.5, 2.5], limits=[1.3, 2.8]),
            e1=ParamU("e1", 0.1),
            e2=ParamU("e2", 0.0),
            center_x=ParamU("center_x", 0.0),
            center_y=ParamU("center_y", 0.0),
        )
        mass.theta_E.to_dynamic()
        mass.gamma.to_dynamic()
        for attr, val in (("e1", 0.1), ("e2", 0.0), ("center_x", 0.0), ("center_y", 0.0)):
            getattr(mass, attr).to_static(val)
    else:
        mass = SIE(
            theta_E=ParamU("theta_E", 1.0, prior_type="gaussian", prior_settings=[1.0, 0.1], limits=[0.3, 3.0]),
            e1=ParamU("e1", 0.1, prior_type="gaussian", prior_settings=[0.1, 0.1], limits=[-0.9, 0.9]),
            e2=ParamU("e2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.1], limits=[-0.9, 0.9]),
            center_x=ParamU("center_x", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
            center_y=ParamU("center_y", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
        )
        for p in (mass.theta_E, mass.e1, mass.e2, mass.center_x, mass.center_y):
            p.to_dynamic()

    lens_light = []
    if lens_light_mode == "sersic":
        ll = SersicEllipse(
            R_sersic=ParamU("R_sersic_lens", 1.0, prior_type="uniform", prior_settings=[0.5, 2.0], limits=[0.1, 5.0]),
            n_sersic=ParamU("n_sersic_lens", 4.0, prior_type="uniform", prior_settings=[2.0, 6.0], limits=[1.0, 8.0]),
            e1=ParamU("e1_lens", 0.1, prior_type="gaussian", prior_settings=[0.1, 0.1], limits=[-0.9, 0.9]),
            e2=ParamU("e2_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.1], limits=[-0.9, 0.9]),
            center_x=ParamU("center_x_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
            center_y=ParamU("center_y_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
            Ie=1.0,
        )
        for p in (ll.R_sersic, ll.n_sersic, ll.e1, ll.e2, ll.center_x, ll.center_y):
            p.to_dynamic()
        lens_light = [ll]

    source = PixelizedSourceModel(
        n=source_n,
        regularization_type=reg_type,
        interpolation=interpolation,
        log_lambda_reg=ParamU(
            "log_lambda_reg",
            -6.0,
            prior_type="uniform",
            prior_settings=[float(math.log(1e-6)), float(math.log(1e3))],
            limits=[-13.815510557964274, 13.815510557964274],
        ),
        adaptive_reg_rho=adaptive_rho,
    )
    source.log_lambda_reg.to_dynamic()

    adapt_img = src_noiseless if adaptive_rho > 0.0 else None
    phys = PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=lens_light)
    return PixelizedImageProbModelOperator(
        image_data=image,
        noise_map=noise,
        psf_kernel=psf,
        dpix=dpix,
        phys_model=phys,
        mask=mask,
        nsub=nsub,
        fixed_source_bbox=bbox,
        adapt_image=adapt_img,
        solver_type="pcg",
        preconditioner_type="gmg",
        evidence_logdet=evidence_logdet,
        block_size=block_size,
    )
