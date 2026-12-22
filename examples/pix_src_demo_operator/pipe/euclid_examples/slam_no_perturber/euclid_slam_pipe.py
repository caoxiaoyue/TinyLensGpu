"""Self-contained SLaM-style six-stage pipeline for the Euclid VIS-like mock.

Stages:

  Init-Mass   : SIE + shear, decoupled 2-MGE lens light and MGE source
                with linear NNLS amplitudes. Exports the lens-light model and
                the lensed source-arc reconstruction used as adapt image.
  Arc-Mask    : Subtract the Init-Mass lens light and build a safeguarded arc
                mask from the residual. Uses the brightest pixel of the
                Init-Mass lens-light model as the lens center and solves the
                initial image positions.
  Pix-Src-1   : Brightness-adaptive MixCDF pixelized source on the full
                circular region (arc_mask for the source grid), sampling SIE +
                shear (priors transferred from Init-Mass) and a constant
                regularization strength. Fixes 2-MGE lens-light geometry to
                the Init-Mass maximum-likelihood sample and solves amplitudes with
                source pixels via NNLS (operator default: schur_apg).
  Pix-Src-2   : Fixed Pix-Src-1 SIE + shear and fixed Init-Mass 2-MGE lens
                light geometry on the full circular region. Samples
                log_lambda_reg and adaptive rho, solving MGE amplitudes
                jointly with source pixels. Uses the lensed source model from
                Pix-Src-1 as adapt image.
  Lens-Light  : Fixed Pix-Src-1 mass and Pix-Src-2 source hyperparameters on
                the full circular data region. Fits decoupled 2-MGE lens light
                jointly with source pixels and MGE linear amplitudes.
                Reuses the Pix-Src-1 lensed source model as adapt image.
  Refine-Mass : Core-noise rescaling from the Lens-Light residual and image
                positions solved from Pix-Src-1. Samples EPL + shear on the
                full circular region with the arc mask and the Pix-Src-1
                adapt image; fixes log_lambda_reg and rho to Pix-Src-2 medians
                and 2-MGE geometry to the Lens-Light maximum-likelihood sample.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from functools import partial
from multiprocessing import current_process, get_context
from pathlib import Path

if current_process().name.startswith("SpawnPoolWorker-"):
    os.environ["JAX_PLATFORMS"] = "cpu"

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CASKADE_BACKEND", "jax")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import jax

jax.config.update("jax_default_matmul_precision", "float32")

import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from nautilus import Sampler
from scipy.ndimage import binary_dilation, label
from scipy.optimize import minimize_scalar

from TinyLensGpu.Inference import ParamU, StagePosterior
from TinyLensGpu.ObservationModel import PixelizedImageProbModel, PointSourceProbModel
from TinyLensGpu.ObservationModel.LensImage.parametric_image_model import ImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    EPL,
    PhysicalModel,
    PixelizedSourceModel,
    SIE,
    Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import GaussianEllipse
from TinyLensGpu.example_support import (
    SamplingConfig,
    StageStorageConfig,
    draw_image_panel,
    load_stage,
    matches_pixelized_objective,
    pixelized_objective_provenance,
    require_valid_reconstruction,
    resolve_source_interpolation,
    resolve_stage_source_interpolation,
    run_sampling,
    save_stage,
    stage_from_payload,
)
from TinyLensGpu.example_support.adaptation import array_fingerprint, artifact_fingerprint
from TinyLensGpu.example_support.mge import dense_mge_inputs, init_mass_solver_settings, pixelized_mge_stage
from TinyLensGpu.utils import build_lensed_arc_mask, generate_radial_basis_knots
from TinyLensGpu.utils.lensing import MixtureCDFConfig
from TinyLensGpu.utils.misc import weighted_quantile
from TinyLensGpu.visualizer import overlay_critical_and_caustics, plot_model_results

import caskade as ck


ROOT = Path(__file__).resolve().parent
STAGE_ORDER = ("init-mass", "arc-mask", "pix-src-1", "pix-src-2", "lens-light", "refine-mass")
STAGE_TAGS = ("init_mass", "pix_src_1", "pix_src_2", "lens_light", "refine_mass")
C_LOG_LAMBDA_BOUNDS = (float(np.log(1e-3)), float(np.log(1e4)))
ADAPTIVE_RHO_BOUNDS = (0.0, 20.0)
MIXCDF_CONFIG = MixtureCDFConfig(power=1.0, mixing_fraction=0.85, weighting="brightness")


# The first solver is the default for each backend.
PIXEL_SOLVERS = {"dense": ("nnls",), "operator": ("schur_apg", "pnpg", "pcg")}
LENS_CENTER_PRIOR_SETTINGS = (0.0, 0.1)
LENS_CENTER_LIMITS = (-0.3, 0.3)
SHEAR_PRIOR_BOUNDS = (-0.3, 0.3)


@dataclass(frozen=True)
class PipeConfig:
    dpix: float = 0.1
    nsub: int = 4
    nsub_pix: int = 4
    nsrc: int = 30
    n_gaussians_lens: int = 20
    n_gaussians_src: int = 20
    r_out: float = 3.5
    pixel_regularization_type: str = "first-order"
    source_interpolation: str = "bilinear"
    backend: str = "dense"
    pixel_solver_type: str | None = None
    pixel_preconditioner_type: str = "gmg"
    pixel_block_size: int = 10
    evidence_logdet: str = "block"
    evidence_block_size: int = 10
    vectorized_chunk_size: int = 4
    pos_thr_pix1: float = 0.25
    pos_thr_refine: float = 0.25
    epl_gamma_range: tuple[float, float] = (1.3, 2.8)
    n_live_init: int = 300
    n_eff_init: int = 1500
    n_live_pix1: int = 300
    n_eff_pix1: int = 600
    n_live_pix2: int = 300
    n_eff_pix2: int = 800
    n_live_lens: int = 300
    n_eff_lens: int = 800
    n_live_refine: int = 300
    n_eff_refine: int = 800

    @property
    def solver(self) -> str:
        return self.pixel_solver_type or PIXEL_SOLVERS[self.backend][0]

    def __post_init__(self):
        if self.backend not in PIXEL_SOLVERS:
            raise ValueError(f"Unknown pixel backend: {self.backend}")
        if self.solver not in PIXEL_SOLVERS[self.backend]:
            raise ValueError(f"--backend {self.backend} requires --pixel-solver in {PIXEL_SOLVERS[self.backend]}")


# ------------------------------------------------------------------ #
# General helpers
# ------------------------------------------------------------------ #
def _storage(out_dir: Path, source_interpolation: str | None = None) -> StageStorageConfig:
    return StageStorageConfig(
        output_dir=out_dir,
        include_schema=True,
        source_interpolation=source_interpolation,
    )


def _sampling_config(n_live, n_eff, cfg, *, vectorized, chunk_size=None):
    if chunk_size is None:
        chunk_size = cfg.vectorized_chunk_size if vectorized else None
    return SamplingConfig(
        n_live=n_live,
        n_eff=n_eff,
        vectorized=vectorized,
        n_batch=200 if vectorized else None,
        vectorized_chunk_size=chunk_size,
        stabilize_weights=True,
    )


def build_pixelized_likelihood(
    cfg: PipeConfig, *, image_data, noise_map, psf_kernel, phys_model, mask,
    arc_mask, adapt_image, position_likelihood=None,
) -> PixelizedImageProbModel | PixelizedImageProbModelOperator:
    if cfg.backend == "dense":
        model = PixelizedImageProbModel
        image_data, noise_map, psf_kernel = dense_mge_inputs(image_data, noise_map, psf_kernel)
    else:
        model = partial(
            PixelizedImageProbModelOperator,
            preconditioner_type=cfg.pixel_preconditioner_type,
            block_size=cfg.pixel_block_size,
            evidence_logdet=cfg.evidence_logdet,
            evidence_block_size=cfg.evidence_block_size,
        )
    return model(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=cfg.dpix, nsub=cfg.nsub_pix, phys_model=phys_model, mask=mask,
        arc_mask=arc_mask, adapt_image=adapt_image,
        position_likelihood=position_likelihood, solver_type=cfg.solver,
        evidence_mode="source_only",
    )


def _pixelized_objective(likelihood, n_live, n_eff, cfg, *, upstream=None):
    upstream = {**(upstream or {}), "backend": cfg.backend}
    if cfg.backend == "dense":
        upstream["dense_mge_precision"] = "fp64" if jax.config.x64_enabled else "mixed"
    return pixelized_objective_provenance(
        likelihood,
        sampling=_sampling_config(n_live, n_eff, cfg, vectorized=True),
        upstream=upstream,
    )


def _run_sampler(
    likelihood,
    n_live: int,
    n_eff: int,
    tag: str,
    cfg: PipeConfig,
    *,
    vectorized: bool = True,
    chunk_size: int | None = None,
) -> tuple[StagePosterior, dict[str, float]]:
    t0 = time.time()
    scfg = _sampling_config(
        n_live, n_eff, cfg, vectorized=vectorized, chunk_size=chunk_size,
    )
    max_likelihood_values: dict[str, float] = {}

    def _capture_max_likelihood(sampler, stage_obj: StagePosterior) -> None:
        pts, _log_w, log_l = sampler.posterior()
        pts = np.asarray(pts, dtype=np.float64)
        log_l = np.asarray(log_l, dtype=np.float64)
        finite = np.isfinite(log_l)
        if np.any(finite):
            best_idx = int(np.argmax(np.where(finite, log_l, -np.inf)))
            for i, name in enumerate(stage_obj.param_names):
                max_likelihood_values[name] = float(pts[best_idx, i])
        else:
            raise RuntimeError(f"{tag}: no finite sampled likelihood")

    with get_context("spawn").Pool(8) as cpu_pool:
        stage = run_sampling(
            likelihood, scfg, tag=tag,
            sampler_factory=partial(Sampler, pool=(None, cpu_pool)),
            after_sample=_capture_max_likelihood,
        )
    print(f"[{tag}] Sampling finished in {time.time() - t0:.2f} s")
    return stage, max_likelihood_values


def _print_summary(tag: str, stage: StagePosterior) -> None:
    print(f"\n[{tag}] Posterior summary (weighted 16 / 50 / 84 percentiles):")
    q = np.array([0.16, 0.5, 0.84])
    for i, name in enumerate(stage.param_names):
        q16, q50, q84 = weighted_quantile(np.asarray(stage.samples[:, i]), stage.weights, q)
        print(f"    {name:24s} = {float(q50):+.4f} ({float(q16 - q50):+.4f}, {float(q84 - q50):+.4f})")


def _prior_edge_diagnostics(stage: StagePosterior, tag: str, edge_sigma: float = 3.0) -> dict:
    specs = stage.prior_specs
    if not specs:
        return {}
    report = {}
    print(f"\n[{tag}] Prior-edge check (flag if < {edge_sigma:g} posterior sigma from bound):")
    for spec in specs:
        bounds = spec.limits
        if bounds is None and spec.prior_type == "uniform":
            bounds = spec.settings[:2]
        if bounds is None:
            continue
        lo, hi = float(bounds[0]), float(bounds[1])
        col = stage.param_names.index(spec.name)
        vals = np.asarray(stage.samples[:, col], dtype=np.float64)
        q16, q50, q84 = (
            float(v) for v in weighted_quantile(vals, stage.weights, np.array([0.16, 0.5, 0.84]))
        )
        sigma_post = 0.5 * (q84 - q16)
        n_sigma = min(q50 - lo, hi - q50) / sigma_post if sigma_post > 0 else float("inf")
        flagged = bool(n_sigma < edge_sigma)
        print(
            f"    {spec.name:20s} bounds=[{lo:+.3f}, {hi:+.3f}] "
            f"med={q50:+.4f} +/- {sigma_post:.4f} "
            f"dist={n_sigma:5.2f} sigma{'  <-- PRIOR EDGE' if flagged else ''}"
        )
        report[spec.name] = {
            "lo": lo, "hi": hi, "q16": q16, "q50": q50, "q84": q84,
            "n_sigma_to_edge": float(n_sigma), "flagged": flagged,
        }
    return report


# ------------------------------------------------------------------ #
# Geometry and core-noise helpers
# ------------------------------------------------------------------ #
def coordinate_grids(image_shape, dpix, center_xy=(0.0, 0.0)):
    ny, nx = image_shape
    cx, cy = float(center_xy[0]), float(center_xy[1])
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix - cy
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix - cx
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return xx, yy, np.hypot(xx, yy)


def make_circular_mask(image_shape, dpix, radius_arcsec):
    """Exclude pixels outside the aperture centered on the image origin."""
    _, _, rr = coordinate_grids(image_shape, dpix)
    return rr > radius_arcsec


def build_core_rescaled_noise_map(
    image_data, noise_map, model_lens, model_source, center_xy, dpix, r_core, *,
    exclude_mask=None, chi2_trigger=1.5, max_sigma_trigger=3.5, f_sys_max=0.20,
    k_cap=1.5, taper_start_frac=0.7, qa_warn_f_sys=0.08,
):
    image_data = np.asarray(image_data, dtype=np.float64)
    noise_map = np.asarray(noise_map, dtype=np.float64)
    model_lens = np.asarray(model_lens, dtype=np.float64)
    model_source = np.asarray(model_source, dtype=np.float64)

    _, _, rr = coordinate_grids(image_data.shape, dpix, center_xy=center_xy)
    core = rr < float(r_core)
    if exclude_mask is not None:
        core = core & (~np.asarray(exclude_mask, dtype=bool))

    res = image_data - model_lens - model_source
    if not np.any(core):
        return noise_map.copy(), {
            "triggered": False, "f_sys": 0.0, "r_core": float(r_core), "n_core": 0,
            "n_outlier_capped": 0, "chi2_core_before": 0.0, "chi2_core_after": 0.0,
            "max_z_before": 0.0, "max_z_after": 0.0, "qa_core_warning": False,
        }

    z0 = np.abs(res[core]) / noise_map[core]
    chi2_before = float(np.mean(z0 ** 2))
    max_z_before = float(np.max(z0))
    if chi2_before <= chi2_trigger and max_z_before <= max_sigma_trigger:
        return noise_map.copy(), {
            "triggered": False, "f_sys": 0.0, "r_core": float(r_core),
            "n_core": int(core.sum()), "n_outlier_capped": 0,
            "chi2_core_before": chi2_before, "chi2_core_after": chi2_before,
            "max_z_before": max_z_before, "max_z_after": max_z_before,
            "qa_core_warning": False,
        }

    r_flat = float(taper_start_frac) * float(r_core)
    t = np.clip((rr - r_flat) / max(float(r_core) - r_flat, 1.0e-6), 0.0, 1.0)
    w = 0.5 * (1.0 + np.cos(np.pi * t))
    w = np.where(core, w, 0.0)

    lens_pos = np.maximum(model_lens, 0.0)
    r_c = res[core]
    s0_c = noise_map[core]
    lw_c = (w * lens_pos)[core]
    if np.any(lw_c > 0.0):
        def neg_log_like(f):
            var = s0_c ** 2 + (f * lw_c) ** 2
            return 0.5 * float(np.sum((r_c ** 2) / var + np.log(var)))

        opt = minimize_scalar(neg_log_like, bounds=(0.0, float(f_sys_max)), method="bounded")
        f_sys = float(getattr(opt, "x", 0.0))
    else:
        f_sys = 0.0

    noise_new = np.sqrt(noise_map ** 2 + (f_sys * w * lens_pos) ** 2)
    outlier = core & (np.abs(res) > float(k_cap) * noise_new)
    noise_new = np.where(outlier, np.abs(res) / float(k_cap), noise_new)

    z_after = np.abs(res[core]) / noise_new[core]
    info = {
        "triggered": True, "f_sys": f_sys, "r_core": float(r_core),
        "n_core": int(core.sum()), "n_outlier_capped": int(outlier.sum()),
        "chi2_core_before": chi2_before, "chi2_core_after": float(np.mean(z_after ** 2)),
        "max_z_before": max_z_before, "max_z_after": float(np.max(z_after)),
        "qa_core_warning": bool(f_sys >= qa_warn_f_sys),
    }
    return noise_new, info


def _plot_core_noise_check(
    image_data, noise_old, noise_new, model_lens, model_source,
    center_xy, r_core, dpix, info, save_path: Path,
):
    ny, nx = image_data.shape
    ext = [-nx * dpix / 2.0, nx * dpix / 2.0, -ny * dpix / 2.0, ny * dpix / 2.0]
    res = image_data - model_lens - model_source
    z_before = res / noise_old
    z_after = res / noise_new
    ratio = noise_new / noise_old
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    draw_image_panel(
        axes[0], z_before, extent=ext,
        title=f"Core norm res BEFORE\nchi2_core={info['chi2_core_before']:.2f}",
        cmap="RdBu_r", vmin=-5, vmax=5,
    )
    draw_image_panel(
        axes[1], z_after, extent=ext,
        title=f"Core norm res AFTER\nchi2_core={info['chi2_core_after']:.2f}",
        cmap="RdBu_r", vmin=-5, vmax=5,
    )
    draw_image_panel(
        axes[2], ratio, extent=ext,
        title=f"noise_new / noise_old\nf_sys={info['f_sys']:.4f}, cap={info['n_outlier_capped']}",
        cmap="magma", vmin=1.0, vmax=max(1.2, float(np.max(ratio))),
    )
    cx, cy = center_xy
    zoom = max(3.0 * r_core, 0.8)
    for ax in axes:
        ax.add_patch(Circle((cx, cy), r_core, fill=False, edgecolor="lime", lw=1.4))
        ax.set_xlim(cx - zoom, cx + zoom)
        ax.set_ylim(cy - zoom, cy + zoom)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage-refine-mass] Core noise diagnostic saved to {save_path}")


# ------------------------------------------------------------------ #
# Data loading
# ------------------------------------------------------------------ #
def _read_fits_primary(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    with fits.open(path) as hdul:
        if hdul[0].data is None:
            raise ValueError(f"Primary HDU has no data for {label}: {path}")
        arr = np.asarray(hdul[0].data, dtype=np.float64)
        header = hdul[0].header.copy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for {label} in {path}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values found in {label}: {path}")
    return arr, header


def _validate_arcsec_header(header, dpix: float, label: str) -> None:
    if header.get("CUNIT1") == "arcsec" and header.get("CUNIT2") == "arcsec":
        dx = float(header["CDELT1"])
        dy = float(header["CDELT2"])
        if dx <= 0.0 or dy <= 0.0:
            raise ValueError(f"Non-positive CDELT in {label} header: ({dx}, {dy})")
        if not np.allclose((dx, dy), dpix, rtol=1e-4, atol=1e-6):
            raise ValueError(
                f"Pixel scale mismatch in {label} header: CDELT=({dx}, {dy}), expected dpix={dpix}"
            )


def load_lens_data(data_dir: Path, dpix: float):
    data_dir = Path(data_dir)
    image, image_hdr = _read_fits_primary(data_dir / "image.fits", "image")
    if image.shape[0] != image.shape[1]:
        raise ValueError(f"Expected square image cutout, got shape {image.shape}")
    _validate_arcsec_header(image_hdr, dpix, "image")

    noise, noise_hdr = _read_fits_primary(data_dir / "noise.fits", "noise map")
    if noise.shape != image.shape:
        raise ValueError(f"Noise shape {noise.shape} does not match image shape {image.shape}")
    if not np.all(noise > 0.0):
        raise ValueError("Noise map must be strictly positive everywhere")
    _validate_arcsec_header(noise_hdr, dpix, "noise map")

    psf_raw, _ = _read_fits_primary(data_dir / "psf.fits", "PSF kernel")
    psf_clipped = np.clip(psf_raw, 0.0, None)
    psf_sum = float(np.sum(psf_clipped))
    if psf_sum <= 0.0:
        raise ValueError("PSF has non-positive total flux after clipping")
    psf_norm = psf_clipped / psf_sum

    contaminant_mask = np.zeros(image.shape, dtype=bool)
    mask_path = data_dir / "contaminant_mask.fits"
    if mask_path.is_file():
        raw_mask, mask_hdr = _read_fits_primary(mask_path, "contaminant mask")
        if raw_mask.shape != image.shape:
            raise ValueError(f"Mask shape {raw_mask.shape} does not match image shape {image.shape}")
        if not np.isin(raw_mask, (0.0, 1.0)).all():
            raise ValueError("Mask must be binary (0/1 or bool)")
        _validate_arcsec_header(mask_hdr, dpix, "contaminant mask")
        contaminant_mask = raw_mask.astype(bool)

    n_masked = int(contaminant_mask.sum())
    print(
        f"[data] Loaded {data_dir}: image={image.shape}, psf={psf_norm.shape}, "
        f"contaminant_pixels={n_masked}"
    )
    return (
        image.astype(np.float32),
        noise.astype(np.float32),
        psf_norm.astype(np.float32),
        contaminant_mask,
    )


# ------------------------------------------------------------------ #
# Shared model builders and position solver
# ------------------------------------------------------------------ #
def _fixed_mass_center(x: float, y: float):
    cx = ParamU("center_x_mass", float(x))
    cy = ParamU("center_y_mass", float(y))
    cx.to_static()
    cy.to_static()
    return cx, cy


def _fixed_sie_mass(medians: dict[str, float]):
    cx, cy = _fixed_mass_center(medians["center_x_mass"], medians["center_y_mass"])
    sie = SIE(
        theta_E=ParamU("theta_E", float(medians["theta_E"])),
        e1=ParamU("e1_mass", float(medians["e1_mass"])),
        e2=ParamU("e2_mass", float(medians["e2_mass"])),
        center_x=cx, center_y=cy,
    )
    for p in (sie.theta_E, sie.e1, sie.e2):
        p.to_static()
    shear = Shear(
        gamma1=ParamU("gamma1", float(medians["gamma1"])),
        gamma2=ParamU("gamma2", float(medians["gamma2"])),
    )
    shear.gamma1.to_static()
    shear.gamma2.to_static()
    return sie, shear


def _brightest_pixel_xy(image, dpix: float) -> tuple[float, float]:
    """Return the image-plane center coordinate (x, y) of the brightest pixel."""
    arr = np.asarray(image, dtype=np.float64)
    xx, yy, _ = coordinate_grids(arr.shape, dpix)
    iy, ix = np.unravel_index(int(np.argmax(arr)), arr.shape)
    return float(xx[iy, ix]), float(yy[iy, ix])


def _lens_mge_sigmas(cfg: PipeConfig):
    sigma_min_lens = max(0.25 * cfg.dpix, 0.02)
    return generate_radial_basis_knots(
        dpix=cfg.dpix, n_sigmas=cfg.n_gaussians_lens,
        log_rmin=np.log10(sigma_min_lens), log_rmax=np.log10(cfg.r_out), mode="mge",
    )


def _build_double_mge_dynamic(cfg: PipeConfig):
    sigma_list_lens = _lens_mge_sigmas(cfg)
    lens_gaussians = []
    for gid in (1, 2):
        cx = ParamU(
            f"center_x_lens_{gid}", 0.0,
            prior_type="truncated_gaussian",
            prior_settings=list(LENS_CENTER_PRIOR_SETTINGS),
            limits=list(LENS_CENTER_LIMITS),
        )
        cy = ParamU(
            f"center_y_lens_{gid}", 0.0,
            prior_type="truncated_gaussian",
            prior_settings=list(LENS_CENTER_PRIOR_SETTINGS),
            limits=list(LENS_CENTER_LIMITS),
        )
        e1 = ParamU(f"e1_lens_{gid}", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
        e2 = ParamU(f"e2_lens_{gid}", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
        for p in (cx, cy, e1, e2):
            p.to_dynamic()
        for i, sigma in enumerate(sigma_list_lens):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_lens_{gid}_{i}", float(sigma)),
                center_x=cx, center_y=cy, e1=e1, e2=e2,
                flux=ParamU(f"flux_lens_{gid}_{i}", 1.0),
            )
            g.sigma.to_static(float(sigma))
            g.flux.to_static(1.0)
            lens_gaussians.append(g)
    return lens_gaussians


def _build_double_mge_fixed(params: dict[str, float], cfg: PipeConfig):
    sigma_list_lens = _lens_mge_sigmas(cfg)
    lens_gaussians = []
    for gid in (1, 2):
        cx = ParamU(f"center_x_lens_{gid}", float(params[f"center_x_lens_{gid}"]))
        cy = ParamU(f"center_y_lens_{gid}", float(params[f"center_y_lens_{gid}"]))
        e1 = ParamU(f"e1_lens_{gid}", float(params[f"e1_lens_{gid}"]))
        e2 = ParamU(f"e2_lens_{gid}", float(params[f"e2_lens_{gid}"]))
        for p in (cx, cy, e1, e2):
            p.to_static()
        for i, sigma in enumerate(sigma_list_lens):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_lens_{gid}_{i}", float(sigma)),
                center_x=cx, center_y=cy, e1=e1, e2=e2,
                flux=ParamU(f"flux_lens_{gid}_{i}", 1.0),
            )
            g.sigma.to_static(float(sigma))
            g.flux.to_static(1.0)
            lens_gaussians.append(g)
    return lens_gaussians


def _solve_position_likelihood(mass_medians, source_xy, *, threshold_arcsec, min_log_like=-1.0e10, tag="pos-like"):
    mass = PhysicalModel(lens_mass=[*_fixed_sie_mass(mass_medians)], source_light=[], lens_light=[])
    solver = PointSourceProbModel(
        phys_model=mass,
        observed_positions=[[0.0, 0.0]],
        position_sigma=[0.01],
        source_x=float(source_xy[0]),
        source_y=float(source_xy[1]),
        source_position_fixed=True,
        solver="optimization",
        solver_config={
            "initial_range": 4.0, "n_x": 400, "n_y": 400, "k_keep": 30,
            "num_iters": 20, "tolerance": 5.0e-4, "cluster_tol": 0.08,
        },
    )
    img_positions, _ = solver.solve_image_positions()
    img_positions = np.asarray(img_positions, dtype=np.float64)
    if img_positions.ndim != 2 or img_positions.shape[1] != 2 or img_positions.shape[0] < 2:
        raise RuntimeError(
            f"[{tag}] Lens-equation solver returned fewer than 2 image positions "
            f"(shape={img_positions.shape})."
        )
    print(f"[{tag}] Solved {img_positions.shape[0]} image positions (thr={threshold_arcsec:.2f}\"):")
    for p in img_positions:
        print(f"    ({p[0]:+.4f}, {p[1]:+.4f})")
    return {
        "positions": img_positions.tolist(),
        "threshold_arcsec": float(threshold_arcsec),
        "min_log_like": float(min_log_like),
    }


def _source_peak_xy(result, n: int):
    pixels = np.asarray(result.source_pixels, dtype=np.float64).reshape(n, n)
    grid = getattr(result, "source_grid", None)
    if grid is not None and getattr(grid, "x_axis", None) is not None:
        x_axis = np.asarray(grid.x_axis, dtype=np.float64)
        y_axis = np.asarray(grid.y_axis, dtype=np.float64)
    else:
        xmin, xmax, ymin, ymax = (float(v) for v in result.source_bbox)
        x_axis = np.linspace(xmin, xmax, n)
        y_axis = np.linspace(ymin, ymax, n)
    iy, ix = np.unravel_index(int(np.argmax(pixels)), pixels.shape)
    return float(x_axis[ix]), float(y_axis[iy])


# ------------------------------------------------------------------ #
# Stage Init-Mass
# ------------------------------------------------------------------ #
def build_init_mass_likelihood(image_data, noise_map, psf_kernel, mask, cfg: PipeConfig):
    sie = SIE(
        theta_E=ParamU("theta_E", 1.0, prior_type="uniform", prior_settings=[0.3, 3.5], limits=[0.1, 5.0]),
        e1=ParamU("e1_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-0.9, 0.9]),
        e2=ParamU("e2_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-0.9, 0.9]),
        center_x=ParamU("center_x_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0]),
        center_y=ParamU("center_y_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=ParamU("gamma1", 0.0, prior_type="uniform", prior_settings=list(SHEAR_PRIOR_BOUNDS), limits=[-0.5, 0.5]),
        gamma2=ParamU("gamma2", 0.0, prior_type="uniform", prior_settings=list(SHEAR_PRIOR_BOUNDS), limits=[-0.5, 0.5]),
    )
    for p in (sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y, shear.gamma1, shear.gamma2):
        p.to_dynamic()

    cx_s = ParamU("center_x_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.5], limits=[-3.0, 3.0])
    cy_s = ParamU("center_y_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.5], limits=[-3.0, 3.0])
    e1_s = ParamU("e1_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e2_s = ParamU("e2_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    for p in (cx_s, cy_s, e1_s, e2_s):
        p.to_dynamic()

    sigma_min_src = max(0.2 * cfg.dpix, 0.02)
    sigma_list_src = generate_radial_basis_knots(
        dpix=cfg.dpix, n_sigmas=cfg.n_gaussians_src,
        log_rmin=np.log10(sigma_min_src), log_rmax=np.log10(1.0), mode="mge",
    )
    source_gaussians = []
    for i, sigma in enumerate(sigma_list_src):
        g = GaussianEllipse(
            sigma=ParamU(f"sigma_src_{i}", float(sigma)),
            center_x=cx_s, center_y=cy_s, e1=e1_s, e2=e2_s,
            flux=ParamU(f"flux_src_{i}", 1.0),
        )
        g.sigma.to_static(float(sigma))
        g.flux.to_static(1.0)
        source_gaussians.append(g)

    lens_gaussians = _build_double_mge_dynamic(cfg)

    phys = PhysicalModel(
        lens_mass=[sie, shear], source_light=source_gaussians, lens_light=lens_gaussians,
    )
    return ImageProbModel(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=cfg.dpix, nsub=cfg.nsub, phys_model=phys, use_linear=True,
        solver_type="nnls", mask=mask,
    )


def run_init_mass(image_data, noise_map, psf_kernel, fit_mask, out_dir, cfg, *, skip_done=False):
    print("\n" + "=" * 66)
    print(" Stage Init-Mass : SIE + shear + decoupled 2-MGE lens + MGE source")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_init_mass.pkl"
    objective = artifact_fingerprint(dict(
        image=image_data, noise=noise_map, psf_kernel=psf_kernel, mask=fit_mask, r_out=cfg.r_out,
        dpix=cfg.dpix, nsub=cfg.nsub, n_gaussians_lens=cfg.n_gaussians_lens,
        n_gaussians_src=cfg.n_gaussians_src,
        lens_light_model="2-mge-decoupled",
        lens_center_prior=dict(type="truncated_gaussian", settings=LENS_CENTER_PRIOR_SETTINGS, limits=LENS_CENTER_LIMITS),
        shear_prior=SHEAR_PRIOR_BOUNDS,
        linear_solver=init_mass_solver_settings(cfg, fit_mask),
        n_live=cfg.n_live_init, n_eff=cfg.n_eff_init,
    ))
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "init_mass")
        extra = payload["extra"]
        if extra.get("objective") == objective and extra.get("max_likelihood_values"):
            print("[stage-init-mass] Loaded cached checkpoint.")
            return (
                stage_from_payload(payload),
                extra["medians"],
                extra["max_likelihood_values"],
                np.asarray(extra["lens_light_model"], dtype=np.float64),
                np.asarray(extra["source_light_model"], dtype=np.float64),
            )

    likelihood = build_init_mass_likelihood(
        image_data, noise_map, psf_kernel, fit_mask, cfg,
    )
    stage, max_likelihood_values = _run_sampler(
        likelihood, cfg.n_live_init, cfg.n_eff_init, "stage-init-mass", cfg,
        chunk_size=200,
    )
    _print_summary("stage-init-mass", stage)
    medians = stage.medians()
    q_max_likelihood = [max_likelihood_values[n] for n in stage.param_names]

    likelihood.set_values(q_max_likelihood)
    fwd = likelihood.forward_model(
        use_linear=True, return_intensity=True, ret_each_plane=True,
        image_map=likelihood.image_data, noise_map=likelihood.noise_map,
    )
    source_light_model = np.asarray(fwd[0], dtype=np.float64)
    lens_light_model = np.asarray(fwd[1], dtype=np.float64)

    save_stage(
        storage, "init_mass", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            max_likelihood_values=max_likelihood_values,
            objective=objective,
            lens_light_model=lens_light_model,
            source_light_model=source_light_model,
        ),
    )
    try:
        plot_model_results(
            likelihood, jnp.asarray(q_max_likelihood),
            save_path=str(out_dir / "stage_init_mass_model.png"),
            title="Stage Init-Mass : SIE + 2-MGE lens + MGE source (maximum likelihood)",
            show_critical_lines=True, show_caustics=True,
        )
    except Exception as err:
        print(f"[stage-init-mass] Plotting failed (non-fatal): {err}")
    return stage, medians, max_likelihood_values, lens_light_model, source_light_model


# ------------------------------------------------------------------ #
# Stage Arc-Mask
# ------------------------------------------------------------------ #
def run_arc_mask(
    image_data, noise_map, psf_kernel, lens_light_model, stage_init, medians_init,
    source_light_model, fit_mask, out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Arc-Mask : lens-light residual QA and automated arc mask")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    theta_e = float(medians_init["theta_E"])
    r_out = cfg.r_out
    cx_l, cy_l = _brightest_pixel_xy(lens_light_model, cfg.dpix)
    cx_s = float(medians_init["center_x_src"])
    cy_s = float(medians_init["center_y_src"])
    lens_sub = np.asarray(image_data, dtype=np.float64) - np.asarray(lens_light_model, dtype=np.float64)
    psf_for_mask = np.asarray(psf_kernel, dtype=np.float64)
    stage_init_fingerprint = dict(
        samples=np.asarray(stage_init.samples, dtype=np.float64),
        weights=np.asarray(stage_init.weights, dtype=np.float64),
        param_names=list(stage_init.param_names),
    )
    objective = artifact_fingerprint(dict(
        residual=lens_sub, noise=noise_map, fit_mask=fit_mask, medians=medians_init,
        lens_center=[cx_l, cy_l],
        psf_kernel=psf_for_mask, stage_init=stage_init_fingerprint,
        source_model=np.asarray(source_light_model, dtype=np.float64),
        dpix=cfg.dpix, r_out=r_out, position_threshold=cfg.pos_thr_pix1,
    ))
    meta_path = out_dir / "stage_arc_mask_meta.json"
    arc_path = out_dir / "stage_arc_mask.fits"
    if skip_done and meta_path.exists() and arc_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            meta = None
        if isinstance(meta, dict) and meta.get("objective") == objective:
            print("[stage-arc-mask] Loaded cached mask metadata.")
            return meta

    fits.writeto(out_dir / "stage_arc_mask_lens_subtracted.fits", lens_sub.astype(np.float32), overwrite=True)
    arc_mask, arc_mask_info = build_lensed_arc_mask(
        lens_sub=lens_sub,
        noise_map=noise_map,
        psf_kernel=psf_for_mask,
        fit_mask=fit_mask,
        dpix=cfg.dpix,
        lens_center=(cx_l, cy_l),
        mass_params=medians_init,
        posterior_samples=stage_init,
        source_model=np.asarray(source_light_model, dtype=np.float64),
        los_config=None,
        r_in=0.0,  # Search the entire fit, including the lens center.
        r_out=r_out,
        return_info=True,
    )
    arc_count = int(np.count_nonzero(~arc_mask))
    if arc_count < 2:
        raise ValueError("The arc mask must include at least two fitted pixels.")
    _, _, rr_b = coordinate_grids(lens_sub.shape, cfg.dpix, center_xy=(cx_l, cy_l))
    arc_inner = float(rr_b[~arc_mask].min())
    arc_outer = float(rr_b[~arc_mask].max())
    diag_b = arc_mask_info["diagnostics"]
    print(
        f"[stage-arc-mask] Auto arc mask: mode={diag_b['mode']}, kept={arc_count} pixels "
        f"(r={arc_inner:.3f}\"–{arc_outer:.3f}\"), runtime={arc_mask_info['runtime_ms']:.1f} ms"
    )

    pos_like = _solve_position_likelihood(
        medians_init, (cx_s, cy_s), threshold_arcsec=cfg.pos_thr_pix1,
        tag="stage arc-mask pos-like",
    )
    img_pos = np.asarray(pos_like["positions"], dtype=np.float64)
    dists = np.hypot(img_pos[:, 0] - cx_l, img_pos[:, 1] - cy_l)
    min_img_dist = float(np.min(dists))
    print(f"[stage-arc-mask] theta_E={theta_e:.3f}\", r_out={r_out:.2f}\"")
    print(f"[stage-arc-mask] Min predicted image distance from lens center = {min_img_dist:.3f}\"")

    fits.writeto(arc_path, arc_mask.astype(np.uint8), overwrite=True)

    snr_map = lens_sub / np.asarray(noise_map, dtype=np.float64)
    valid = ~fit_mask
    snr_plot = np.where(valid, snr_map, np.nan)
    img_valid = np.asarray(image_data, dtype=np.float64)[valid]
    sub_valid = lens_sub[valid]
    snr_valid = snr_map[valid]
    ny, nx = image_data.shape
    extent = [-nx * cfg.dpix / 2.0, nx * cfg.dpix / 2.0, -ny * cfg.dpix / 2.0, ny * cfg.dpix / 2.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    draw_image_panel(
        axes[0], image_data, extent=extent, title="Data image",
        cmap="viridis", vmin=0.0, vmax=float(np.nanpercentile(img_valid, 99.5)),
    )
    draw_image_panel(
        axes[1], lens_sub, extent=extent, title="Data - Init-Mass lens light",
        cmap="viridis", vmin=float(np.nanpercentile(sub_valid, 1.0)),
        vmax=float(np.nanpercentile(sub_valid, 99.5)),
    )
    draw_image_panel(
        axes[2], snr_plot, extent=extent,
        title=f"S/N map (white: fit, R={r_out:.2f}\")",
        cmap="RdBu_r", vmin=-5.0, vmax=max(5.0, float(np.nanpercentile(snr_valid, 99.5))),
    )
    for ax in axes:
        if np.any(fit_mask):
            ax.contour(valid, levels=[0.5], origin="lower", extent=extent, colors="white", linewidths=1.0)
        ax.plot(img_pos[:, 0], img_pos[:, 1], "kx", markersize=7, markeredgewidth=1.6)
    if np.any(arc_mask):
        axes[2].contour(~arc_mask, levels=[0.5], origin="lower", extent=extent, colors="cyan")
    axes[2].set_title(axes[2].get_title() + "\nCyan: arc mask")
    plt.tight_layout()
    fig_path = out_dir / "stage_arc_mask_check.png"
    plt.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage-arc-mask] Diagnostic check panel saved to {fig_path}")

    meta = dict(
        theta_E_init=theta_e,
        r_out=r_out,
        lens_center=[cx_l, cy_l],
        source_center=[cx_s, cy_s],
        arc_mask_method="auto",
        arc_mask_info=arc_mask_info,
        arc_radii=[arc_inner, arc_outer],
        arc_pixels=arc_count,
        objective=objective,
        position_likelihood_pix1=pos_like,
        min_predicted_image_dist=min_img_dist,
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


# ------------------------------------------------------------------ #
# Plotting helper for pixelized stages
# ------------------------------------------------------------------ #
def _plot_pixelized_diagnostics(
    tag, likelihood: PixelizedImageProbModel | PixelizedImageProbModelOperator, theta_dict, param_names,
    dpix, save_path: Path, *, core_center=None,
):
    theta = jnp.asarray([theta_dict[n] for n in param_names])
    result, diag = likelihood.evaluate_with_diagnostics(theta, include_components=True)
    require_valid_reconstruction(result, diag, context=f"plotting {tag}")

    img = np.asarray(likelihood.image_data, dtype=np.float64)
    mask = ~np.asarray(likelihood.unmask, dtype=bool)
    model_tot = np.asarray(result.model_image, dtype=np.float64)
    norm_res = np.asarray(diag.normalized_residuals, dtype=np.float64)
    source = likelihood.source_model
    n = int(source.n)
    src_plane = np.asarray(result.source_pixels, dtype=np.float64).reshape(n, n)

    ny, nx = img.shape
    ext_i = [-nx * dpix / 2.0, nx * dpix / 2.0, -ny * dpix / 2.0, ny * dpix / 2.0]
    vmax = float(np.nanpercentile(img[~mask], 99.5)) if np.any(~mask) else 1.0

    has_lens = likelihood.has_lens_light
    n_panels = 6 if has_lens else 4
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 4.1))
    draw_image_panel(axes[0], img, extent=ext_i, title="Data", cmap="viridis", vmin=0.0, vmax=vmax)
    draw_image_panel(axes[1], model_tot, extent=ext_i, title="Total model", cmap="viridis", vmin=0.0, vmax=vmax)

    idx = 2
    if has_lens:
        lens_img = np.asarray(diag.lens_light_image, dtype=np.float64)
        src_img = np.asarray(diag.source_image, dtype=np.float64)
        title = "Lens light (2-MGE)"
        draw_image_panel(axes[idx], lens_img, extent=ext_i, title=title, cmap="viridis", vmin=0.0, vmax=vmax)
        idx += 1
        draw_image_panel(
            axes[idx], src_img, extent=ext_i, title="Source model (image plane)",
            cmap="viridis", vmin=0.0,
            vmax=max(1e-6, float(np.nanpercentile(src_img[~mask], 99.5))),
        )
        idx += 1

    draw_image_panel(
        axes[idx], np.where(mask, np.nan, norm_res), extent=ext_i,
        title=f"Norm residual\nchi2={diag.chi2:.1f}", cmap="RdBu_r", vmin=-3.5, vmax=3.5,
    )
    if core_center is not None:
        axes[idx].add_patch(Circle(core_center, 0.2, fill=False, edgecolor="lime", lw=1.2, ls="--"))
    idx += 1

    rho = getattr(diag, "adaptive_reg_rho", None)
    if rho is not None and float(rho) > 1e-10:
        src_title = f"Source plane\n(lam={diag.lambda_reg:.2e}, rho={float(rho):.2f})"
    else:
        src_title = f"Source plane\n(lam={diag.lambda_reg:.2e})"
    if source.source_grid_type == "mixture_cdf":
        grid = result.source_grid
        x_axis = np.asarray(grid.x_axis, dtype=np.float64)
        y_axis = np.asarray(grid.y_axis, dtype=np.float64)
        mesh = axes[idx].pcolormesh(x_axis, y_axis, src_plane, shading="nearest", cmap="viridis")
        axes[idx].set(title=src_title, xlabel="arcsec", aspect="equal")
        fig.colorbar(mesh, ax=axes[idx], fraction=0.046, pad=0.04)
    else:
        draw_image_panel(
            axes[idx], src_plane, title=src_title, xlabel="arcsec",
            extent=[float(v) for v in result.source_bbox], cmap="viridis",
        )

    with ck.ActiveContext(likelihood):
        if param_names:
            likelihood.fill_params(theta)
        overlay_critical_and_caustics(
            image_axes=[axes[0], axes[1]],
            source_ax=axes[idx],
            lens_mass=likelihood.phys_model,
        )
    if source.source_grid_type != "mixture_cdf":
        xmin, xmax, ymin, ymax = (float(v) for v in result.source_bbox)
        axes[idx].set_xlim(xmin, xmax)
        axes[idx].set_ylim(ymin, ymax)

    fig.suptitle(f"[{tag}]", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[{tag}] Diagnostic plot saved to {save_path}")
    return result, diag


# ------------------------------------------------------------------ #
# Stage Pix-Src-1
# ------------------------------------------------------------------ #
@pixelized_mge_stage
def run_pix_src_1(
    image_data, noise_map, psf_kernel, fit_mask, arc_mask, stage_init, init_ml,
    adapt_image, stage_b_meta, out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Pix-Src-1 : SIE + shear + fixed 2-MGE geometry + brightness-adaptive pixel source")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_pix_src_1.pkl"

    sie = SIE(
        theta_E=stage_init.gaussian("theta_E", model="SIE", attr="theta_E", limits=[0.1, 5.0]),
        e1=stage_init.gaussian("e1_mass", model="SIE", attr="e1", limits=[-0.9, 0.9]),
        e2=stage_init.gaussian("e2_mass", model="SIE", attr="e2", limits=[-0.9, 0.9]),
        center_x=stage_init.gaussian("center_x_mass", model="SIE", attr="center_x", limits=[-1.0, 1.0]),
        center_y=stage_init.gaussian("center_y_mass", model="SIE", attr="center_y", limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=stage_init.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_init.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    log_lam = ParamU(
        "log_lambda_reg", float(np.mean(C_LOG_LAMBDA_BOUNDS)),
        prior_type="uniform", prior_settings=C_LOG_LAMBDA_BOUNDS, limits=C_LOG_LAMBDA_BOUNDS,
    )
    log_lam.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
        adaptive_reg_rho=0.0,
    )
    lens_mge = _build_double_mge_fixed(init_ml, cfg)
    phys = PhysicalModel(lens_mass=[sie, shear], source_light=[pix_src], lens_light=lens_mge)
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image,
        position_likelihood=stage_b_meta["position_likelihood_pix1"],
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image),
        init_mass_ml=artifact_fingerprint(init_ml),
        lens_light_model="2-mge-decoupled",
        n_gaussians_lens=cfg.n_gaussians_lens,
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_pix1, cfg.n_eff_pix1, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "pix_src_1")
        extra = payload["extra"]
        if matches_pixelized_objective(extra.get("objective"), objective):
            print("[stage-pix-src-1] Loaded cached checkpoint.")
            return (
                stage_from_payload(payload),
                extra["medians"],
                np.asarray(extra["arc_model_source"], dtype=np.float64),
                tuple(extra["source_peak_xy"]),
            )

    stage, max_likelihood_values = _run_sampler(likelihood, cfg.n_live_pix1, cfg.n_eff_pix1, "stage-pix-src-1", cfg)
    _print_summary("stage-pix-src-1", stage)
    medians = stage.medians()
    result, diag = _plot_pixelized_diagnostics(
        "stage-pix-src-1", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_pix_src_1_model.png",
    )
    arc_model_source = np.asarray(diag.source_image, dtype=np.float64)
    source_peak_xy = _source_peak_xy(result, cfg.nsrc)
    fits.writeto(
        out_dir / "stage_pix_src_1_arc.fits", arc_model_source.astype(np.float32), overwrite=True,
    )
    save_stage(
        storage, "pix_src_1", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            max_likelihood_values=max_likelihood_values,
            objective=objective,
            arc_model_source=arc_model_source,
            source_peak_xy=list(source_peak_xy),
            log_lambda_best=float(medians["log_lambda_reg"]),
            lambda_best=float(np.exp(medians["log_lambda_reg"])),
        ),
    )
    return stage, medians, arc_model_source, source_peak_xy


# ------------------------------------------------------------------ #
# Stage Pix-Src-2
# ------------------------------------------------------------------ #
@pixelized_mge_stage
def run_pix_src_2(
    image_data, noise_map, psf_kernel, fit_mask, arc_mask, init_ml, medians_pix1, adapt_image_pix1,
    out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Pix-Src-2 : fixed SIE + shear + 2-MGE geometry, sample log_lambda and adaptive rho")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_pix_src_2.pkl"
    sie, shear = _fixed_sie_mass(medians_pix1)

    log_lam = ParamU(
        "log_lambda_reg",
        float(np.clip(medians_pix1["log_lambda_reg"], *C_LOG_LAMBDA_BOUNDS)),
        prior_type="uniform", prior_settings=C_LOG_LAMBDA_BOUNDS, limits=C_LOG_LAMBDA_BOUNDS,
    )
    rho = ParamU(
        "adaptive_reg_rho", float(np.mean(ADAPTIVE_RHO_BOUNDS)),
        prior_type="uniform", prior_settings=ADAPTIVE_RHO_BOUNDS, limits=ADAPTIVE_RHO_BOUNDS,
    )
    log_lam.to_dynamic()
    rho.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        adaptive_reg_rho=rho,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    lens_mge = _build_double_mge_fixed(init_ml, cfg)
    phys = PhysicalModel(lens_mass=[sie, shear], source_light=[pix_src], lens_light=lens_mge)
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image_pix1,
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image_pix1),
        init_mass_ml=artifact_fingerprint(init_ml),
        pix_src_1=artifact_fingerprint(medians_pix1),
        lens_light_model="2-mge-decoupled",
        n_gaussians_lens=cfg.n_gaussians_lens,
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_pix2, cfg.n_eff_pix2, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "pix_src_2")
        extra = payload["extra"]
        if matches_pixelized_objective(extra.get("objective"), objective):
            print("[stage-pix-src-2] Loaded cached checkpoint.")
            return stage_from_payload(payload), extra["medians"]

    stage, max_likelihood_values = _run_sampler(likelihood, cfg.n_live_pix2, cfg.n_eff_pix2, "stage-pix-src-2", cfg)
    _print_summary("stage-pix-src-2", stage)
    medians = stage.medians()
    _plot_pixelized_diagnostics(
        "stage-pix-src-2", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_pix_src_2_model.png",
    )
    save_stage(
        storage, "pix_src_2", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(medians=medians, max_likelihood_values=max_likelihood_values, objective=objective),
    )
    return stage, medians


# ------------------------------------------------------------------ #
# Stage Lens-Light
# ------------------------------------------------------------------ #
@pixelized_mge_stage
def run_lens_light(
    image_data, noise_map, psf_kernel, fit_mask, arc_mask,
    medians_pix1, medians_pix2, adapt_image_pix1, lens_center,
    out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Lens-Light : fixed mass + source hyperparams, full-circle decoupled 2-MGE")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_lens_light.pkl"

    log_lam = ParamU("log_lambda_reg", float(medians_pix2["log_lambda_reg"]))
    rho = ParamU("adaptive_reg_rho", float(medians_pix2["adaptive_reg_rho"]))
    log_lam.to_static()
    rho.to_static()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        adaptive_reg_rho=rho,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    lens_mge = _build_double_mge_dynamic(cfg)
    sie, shear = _fixed_sie_mass(medians_pix1)
    phys = PhysicalModel(
        lens_mass=[sie, shear], source_light=[pix_src], lens_light=lens_mge,
    )
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image_pix1,
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image_pix1),
        pix_src_1=artifact_fingerprint(medians_pix1),
        pix_src_2=artifact_fingerprint(medians_pix2),
        lens_light_model="2-mge-decoupled",
        lens_light_export="maximum_likelihood",
        lens_center_prior=dict(type="truncated_gaussian", settings=LENS_CENTER_PRIOR_SETTINGS, limits=LENS_CENTER_LIMITS),
        n_gaussians_lens=cfg.n_gaussians_lens,
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_lens, cfg.n_eff_lens, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "lens_light")
        extra = payload["extra"]
        if extra.get("max_likelihood_values") and matches_pixelized_objective(extra.get("objective"), objective):
            print("[stage-lens-light] Loaded cached checkpoint.")
            return (
                stage_from_payload(payload),
                extra["max_likelihood_values"],
                np.asarray(extra["model_lens_light"], dtype=np.float64),
                np.asarray(extra["model_source"], dtype=np.float64),
                np.asarray(extra["lens_amplitudes"], dtype=np.float64).tolist(),
            )

    stage, max_likelihood_values = _run_sampler(likelihood, cfg.n_live_lens, cfg.n_eff_lens, "stage-lens-light", cfg)
    _print_summary("stage-lens-light", stage)
    medians = stage.medians()
    result, diag = _plot_pixelized_diagnostics(
        "stage-lens-light", likelihood, max_likelihood_values, stage.param_names, cfg.dpix,
        out_dir / "stage_lens_light_model.png",
        core_center=tuple(float(v) for v in lens_center),
    )
    model_lens = np.asarray(diag.lens_light_image, dtype=np.float64)
    model_source = np.asarray(diag.source_image, dtype=np.float64)
    lens_amps = np.asarray(result.lens_amplitudes, dtype=np.float64).tolist()
    print(f"[stage-lens-light] Solved lens-light amplitudes: {lens_amps}")
    save_stage(
        storage, "lens_light", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            max_likelihood_values=max_likelihood_values,
            lens_amplitudes=lens_amps,
            model_lens_light=model_lens,
            model_source=model_source,
            objective=objective,
        ),
    )
    return stage, max_likelihood_values, model_lens, model_source, lens_amps


# ------------------------------------------------------------------ #
# Stage Refine-Mass
# ------------------------------------------------------------------ #
@pixelized_mge_stage
def run_refine_mass(
    image_data, noise_map, psf_kernel, fit_mask, arc_mask,
    stage_pix1, medians_pix1, medians_pix2, source_peak_pix1,
    lens_ml, model_lens_lens, model_source_lens, adapt_image_pix1,
    stage_b_meta, out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Refine-Mass : core noise + EPL + shear + fixed-source-hyperparams joint fit")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_refine_mass.pkl"

    center_lens = (
        float(stage_b_meta["lens_center"][0]), float(stage_b_meta["lens_center"][1]),
    )
    r_core = float(np.clip(0.35 * stage_b_meta["theta_E_init"], 0.15, 0.30))
    noise_map_f, core_info = build_core_rescaled_noise_map(
        image_data, noise_map, model_lens_lens, model_source_lens,
        center_xy=center_lens, dpix=cfg.dpix, r_core=r_core,
        exclude_mask=fit_mask,
    )
    print(
        f"[stage-refine-mass] Core noise rescaling: triggered={core_info['triggered']}, "
        f"f_sys={core_info['f_sys']:.4f}, "
        f"chi2_core={core_info['chi2_core_before']:.2f} -> {core_info['chi2_core_after']:.2f}, "
        f"outliers_capped={core_info['n_outlier_capped']}"
    )
    if core_info["qa_core_warning"]:
        print("[stage-refine-mass] QA WARNING: f_sys >= 8% — inspect core lens-light residuals!")
    fits.writeto(out_dir / "stage_refine_mass_noise_map.fits", noise_map_f.astype(np.float32), overwrite=True)
    _plot_core_noise_check(
        image_data, noise_map, noise_map_f, model_lens_lens, model_source_lens,
        center_lens, r_core, cfg.dpix, core_info, out_dir / "stage_refine_mass_core_noise.png",
    )

    try:
        pos_like = _solve_position_likelihood(
            medians_pix1, source_peak_pix1, threshold_arcsec=cfg.pos_thr_refine,
            tag="stage refine-mass pos-like",
        )
    except RuntimeError as err:
        print(f"[stage-refine-mass] Pix-Src-1 peak solver fallback ({err}); reusing Arc-Mask positions.")
        pos_like = dict(stage_b_meta["position_likelihood_pix1"])
        pos_like["threshold_arcsec"] = float(cfg.pos_thr_refine)

    gamma_lo, gamma_hi = cfg.epl_gamma_range
    gamma = ParamU(
        "gamma", 2.0,
        prior_type="uniform", prior_settings=[gamma_lo, gamma_hi], limits=[gamma_lo, gamma_hi],
    )
    gamma.to_dynamic()
    epl = EPL(
        theta_E=stage_pix1.gaussian("theta_E", model="EPL", attr="theta_E", limits=[0.1, 5.0]),
        gamma=gamma,
        e1=stage_pix1.gaussian("e1_mass", model="EPL", attr="e1", limits=[-0.9, 0.9]),
        e2=stage_pix1.gaussian("e2_mass", model="EPL", attr="e2", limits=[-0.9, 0.9]),
        center_x=stage_pix1.gaussian("center_x_mass", model="EPL", attr="center_x", limits=[-1.0, 1.0]),
        center_y=stage_pix1.gaussian("center_y_mass", model="EPL", attr="center_y", limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=stage_pix1.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_pix1.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    lens_mge = _build_double_mge_fixed(lens_ml, cfg)

    log_lam = ParamU("log_lambda_reg", float(medians_pix2["log_lambda_reg"]))
    rho = ParamU("adaptive_reg_rho", float(medians_pix2["adaptive_reg_rho"]))
    log_lam.to_static()
    rho.to_static()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        adaptive_reg_rho=rho,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    phys = PhysicalModel(
        lens_mass=[epl, shear], source_light=[pix_src], lens_light=lens_mge,
    )
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map_f, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image_pix1,
        position_likelihood=pos_like,
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image_pix1),
        pix_src_1=artifact_fingerprint(medians_pix1),
        pix_src_2=artifact_fingerprint(medians_pix2),
        lens_light_ml=artifact_fingerprint(lens_ml),
        lens_light_model="2-mge-decoupled",
        lens_center=list(center_lens),
        n_gaussians_lens=cfg.n_gaussians_lens,
        noise_map=array_fingerprint(noise_map_f),
        position_likelihood=artifact_fingerprint(pos_like),
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_refine, cfg.n_eff_refine, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "refine_mass")
        extra = payload["extra"]
        if (
            matches_pixelized_objective(extra.get("objective"), objective)
            and extra.get("core_noise_info") == core_info
            and extra.get("source_settings") == objective["source"]
        ):
            print("[stage-refine-mass] Loaded cached checkpoint.")
            return stage_from_payload(payload), extra

    stage, _ = _run_sampler(likelihood, cfg.n_live_refine, cfg.n_eff_refine, "stage-refine-mass", cfg)
    _print_summary("stage-refine-mass", stage)
    medians = stage.medians()
    edge_report = _prior_edge_diagnostics(stage, "stage-refine-mass")
    result, diag = _plot_pixelized_diagnostics(
        "stage-refine-mass", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_refine_mass_model.png", core_center=center_lens,
    )

    pos_penalty = float(diag.position.penalty) if diag.position is not None else 0.0
    pos_max_sep = float(diag.position.max_separation) if diag.position is not None else 0.0
    _, _, rr = coordinate_grids(image_data.shape, cfg.dpix, center_xy=center_lens)
    src_img = np.asarray(diag.source_image, dtype=np.float64)
    core_src_flux = float(np.sum(np.maximum(src_img[(rr < 0.2) & ~fit_mask], 0.0)))
    tot_src_flux = float(np.sum(np.maximum(src_img[~fit_mask], 0.0)))
    core_src_frac = core_src_flux / max(tot_src_flux, 1.0e-12)
    shallow_core_warning = bool(medians["gamma"] < 1.6 and core_src_frac > 0.02)
    print(
        f"[stage-refine-mass] QA: pos_penalty={pos_penalty:.3e} (max_sep={pos_max_sep:.4f}\"), "
        f"core_source_flux_frac={core_src_frac:.3%}, "
        f"lens_amps={np.asarray(result.lens_amplitudes).tolist()}"
    )
    if pos_penalty < 0.0:
        print("[stage-refine-mass] QA WARNING: position_likelihood penalty is active at median!")
    if shallow_core_warning:
        print("[stage-refine-mass] QA WARNING: shallow gamma < 1.6 with >2% source flux inside r<0.2\"!")

    summary = dict(
        medians=medians,
        log_z=float(stage.log_z),
        chi2=float(diag.chi2),
        position_likelihood=pos_like,
        source_settings=objective["source"],
        regularization_units=objective["regularization_units"],
        source_bbox=[float(bound) for bound in result.source_bbox],
        lens_amplitudes=np.asarray(result.lens_amplitudes, dtype=np.float64).tolist(),
        position_penalty=pos_penalty,
        position_max_sep=pos_max_sep,
        core_source_flux_frac=core_src_frac,
        shallow_core_warning=shallow_core_warning,
        core_noise_info=core_info,
        prior_edge_report=edge_report,
    )
    (out_dir / "stage_refine_mass_summary.json").write_text(json.dumps(summary, indent=2))
    save_stage(
        storage, "refine_mass", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage, extra={**summary, "objective": objective},
    )
    return stage, summary


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Self-contained SLaM-style Euclid VIS mock pipeline")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data",
                   help="Directory with image.fits, noise.fits, psf.fits and optional contaminant_mask.fits")
    p.add_argument("--backend", choices=PIXEL_SOLVERS, default=PipeConfig.backend,
                   help="Backend for all four pixelized stages (default: %(default)s)")
    p.add_argument("--out-dir", type=Path,
                   help="Output directory (default: output_slam_<backend> beside this script)")
    p.add_argument("--dpix", type=float, default=0.1, help="Pixel scale in arcsec (Euclid VIS = 0.1)")
    p.add_argument("--nsrc", type=int, default=PipeConfig.nsrc, help="Pixelized source grid side length n (n x n)")
    p.add_argument("--nsub", type=int, default=4, help="Subpixel oversampling factor")
    p.add_argument("--r-out", type=float, default=PipeConfig.r_out,
                   help="Image-centered fit radius in arcsec (default: %(default)s)")
    p.add_argument("--pixel-solver", help="Dense: nnls (fixed); operator: schur_apg (default), pnpg, pcg")
    op = p.add_argument_group("operator only")
    op.add_argument("--pixel-preconditioner", choices=("gmg", "block"), dest="pixel_preconditioner_type")
    op.add_argument("--pixel-block-size", type=int)
    op.add_argument("--evidence-logdet", choices=("block", "overlap"))
    op.add_argument("--evidence-block-size", type=int)
    p.add_argument("--source-interpolation", choices=("bilinear", "cubic_hermite"), default=None)
    p.add_argument("--vectorized-chunk-size", type=int, default=4,
                   help="Vectorized chunk size for pixelized sampling (default: 4)")
    p.add_argument("--skip-done", action="store_true", help="Reuse completed stage checkpoints")
    p.add_argument("--stop-after", choices=STAGE_ORDER, default="refine-mass",
                   help="Stop after the named stage")
    args = p.parse_args()
    if args.pixel_solver is not None and args.pixel_solver not in PIXEL_SOLVERS[args.backend]:
        p.error(f"--backend {args.backend} requires --pixel-solver in {PIXEL_SOLVERS[args.backend]}")
    for name in ("pixel_preconditioner_type", "pixel_block_size", "evidence_logdet", "evidence_block_size"):
        if getattr(args, name) is None:
            setattr(args, name, getattr(PipeConfig, name))
        elif args.backend != "operator":
            p.error(f"--{name.removesuffix('_type').replace('_', '-')} requires --backend operator")
    if args.out_dir is None:
        args.out_dir = ROOT / f"output_slam_{args.backend}"
    return args


def main() -> None:
    args = parse_args()
    if args.pixel_block_size < 1 or args.evidence_block_size < 1:
        raise SystemExit("Block widths must be positive integers.")
    if not np.isfinite(args.dpix) or args.dpix <= 0.0:
        raise SystemExit("--dpix must be finite and positive.")
    if args.vectorized_chunk_size < 1:
        raise SystemExit("--vectorized-chunk-size must be positive.")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    source_interpolation = resolve_stage_source_interpolation(
        out_dir, STAGE_TAGS, requested=args.source_interpolation, resume=args.skip_done,
    )
    cfg = PipeConfig(
        dpix=args.dpix,
        nsub=args.nsub,
        nsub_pix=args.nsub,
        nsrc=args.nsrc,
        r_out=args.r_out,
        source_interpolation=source_interpolation,
        backend=args.backend,
        pixel_solver_type=args.pixel_solver,
        pixel_preconditioner_type=args.pixel_preconditioner_type,
        pixel_block_size=args.pixel_block_size,
        evidence_logdet=args.evidence_logdet,
        evidence_block_size=args.evidence_block_size,
        vectorized_chunk_size=args.vectorized_chunk_size,
    )

    print(f"[pipeline] Pixel backend={cfg.backend}, solver={cfg.solver}, output={out_dir}")
    if not np.isfinite(cfg.r_out) or cfg.r_out <= 0.0:
        raise SystemExit("Outer fit radius must be finite and positive.")
    image_data, noise_map, psf_kernel, contaminant_mask = load_lens_data(args.data_dir, cfg.dpix)
    fit_mask = make_circular_mask(image_data.shape, cfg.dpix, cfg.r_out) | contaminant_mask
    if fit_mask.all():
        raise SystemExit("No fitted pixels remain after aperture and contaminant masking.")
    print(f"[pipeline] Fit radius r_out={cfg.r_out:.3f}\" ({int((~fit_mask).sum())} active pixels)")

    t_start = time.time()
    stage_init, medians_init, init_ml, lens_light_init, source_light_init = run_init_mass(
        image_data, noise_map, psf_kernel, fit_mask, out_dir, cfg,
        skip_done=args.skip_done,
    )
    if args.stop_after == "init-mass":
        return

    stage_b_meta = run_arc_mask(
        image_data, noise_map, psf_kernel, lens_light_init, stage_init, medians_init,
        source_light_init, fit_mask, out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "arc-mask":
        return

    with fits.open(out_dir / "stage_arc_mask.fits") as hdul:
        arc_mask = np.asarray(hdul[0].data, dtype=bool)
    lens_center_init = tuple(float(v) for v in stage_b_meta["lens_center"])

    stage_pix1, medians_pix1, arc_model_pix1, source_peak_pix1 = run_pix_src_1(
        image_data, noise_map, psf_kernel, fit_mask, arc_mask, stage_init, init_ml,
        source_light_init, stage_b_meta, out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "pix-src-1":
        return

    _stage_pix2, medians_pix2 = run_pix_src_2(
        image_data, noise_map, psf_kernel, fit_mask, arc_mask, init_ml, medians_pix1,
        arc_model_pix1, out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "pix-src-2":
        return

    _stage_lens, lens_ml, model_lens_lens, model_source_lens, _lens_amps = run_lens_light(
        image_data, noise_map, psf_kernel, fit_mask, arc_mask,
        medians_pix1, medians_pix2, arc_model_pix1, lens_center_init,
        out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "lens-light":
        return

    _stage_refine, summary_refine = run_refine_mass(
        image_data, noise_map, psf_kernel, fit_mask, arc_mask,
        stage_pix1, medians_pix1, medians_pix2, source_peak_pix1,
        lens_ml, model_lens_lens, model_source_lens, arc_model_pix1,
        stage_b_meta, out_dir, cfg, skip_done=args.skip_done,
    )
    print("\n" + "=" * 66)
    print(f" Pipeline complete in {time.time() - t_start:.1f} s")
    print(f" Refine-Mass posterior medians: {summary_refine['medians']}")
    print("=" * 66)


if __name__ == "__main__":
    main()
