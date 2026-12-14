"""Fit Euclid VIS-like FITS images and compare smooth and Pseudo-Jaffe models.

Stages A/B/C/D/F follow the DR1 example's MGE fit, arc selection, annular
inversion, full-image double-Sersic fit, and final EPL fit. Stages G/H refit
with a shared comparison setup, without/with a subhalo. See README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from multiprocessing import current_process, get_context
from pathlib import Path

# Spawned sampler workers import this module before running their first task.
if current_process().name.startswith("SpawnPoolWorker-"):
    os.environ["JAX_PLATFORMS"] = "cpu"

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import jax
jax.config.update("jax_default_matmul_precision", "float32")

import jax.numpy as jnp
from jax.scipy.signal import fftconvolve
import numpy as np
from astropy.io import fits
from nautilus import Sampler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from subhalo_core_noise import (
    adaptive_inner_radius,
    build_core_rescaled_noise_map,
    coordinate_grids,
    make_annular_mask,
    make_circular_mask,
)

from TinyLensGpu.ForwardSimulation.LensImage.parametric import bin_image_general
from TinyLensGpu.Inference import ParamU, StagePosterior
from TinyLensGpu.ObservationModel import PointSourceProbModel
from TinyLensGpu.ObservationModel.LensImage.parametric_image_model import ImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    EPL,
    PhysicalModel,
    PixelizedSourceModel,
    PseudoJaffeSubhalo,
    SIE,
    SIS,
    SersicEllipse,
    Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import GaussianEllipse
from TinyLensGpu.example_support import (
    SamplingConfig,
    StageStorageConfig,
    draw_image_panel,
    export_source_package,
    load_stage,
    pixelized_objective_provenance,
    posterior_quantiles,
    require_valid_reconstruction,
    resolve_source_interpolation,
    resolve_stage_source_interpolation,
    run_sampling,
    save_stage,
    stage_from_payload,
)
from TinyLensGpu.example_support.adaptation import array_fingerprint, artifact_fingerprint
from TinyLensGpu.utils import build_lensed_arc_mask, generate_radial_basis_knots
from TinyLensGpu.utils.misc import weighted_quantile
from TinyLensGpu.visualizer import overlay_critical_and_caustics, plot_model_results

import caskade as ck


STAGE_ORDER = ("a", "b", "c", "d", "f", "g", "h")
C_LOG_LAMBDA_BOUNDS = (float(np.log(1e-3)), float(np.log(1e4)))
F_LOG_LAMBDA_BOUNDS = (float(np.log(1e-3)), float(np.log(1e4)))
F_ADAPTIVE_RHO_BOUNDS = (0.0, 20.0)
SUBHALO_PARAMETER_NAMES = {"b_sub", "center_x_subhalo", "center_y_subhalo"}


@dataclass(frozen=True)
class LosGalaxyConfig:
    center: tuple[float, float]
    profile: str = "gaussian"
    center_sigma: float = 0.1
    center_half_width: float = 0.3
    size_range: tuple[float, float] = (0.02, 0.5)
    elliptical: bool = False
    theta_e_max: float | None = None


@dataclass(frozen=True)
class PipeConfig:
    dpix: float = 0.1
    nsub: int = 4
    nsub_pix: int = 4
    nsrc: int = 60
    n_gaussians_lens: int = 20
    n_gaussians_src: int = 20
    r_out_default: float = 2.0
    r_in_override: float | None = None
    r_out_override: float | None = None
    seed_radii: tuple[float, float] | None = None
    pixel_regularization_type: str = "first-order"
    source_interpolation: str = "bilinear"
    pixel_solver_type: str = "pcg"
    pixel_preconditioner_type: str = "gmg"
    pixel_block_size: int = 10
    evidence_logdet: str = "block"
    evidence_block_size: int = 10
    vectorized_chunk_size: int = 50
    pos_thr_stage_c: float = 0.25
    pos_thr_stage_f: float = 0.25
    epl_gamma_range: tuple[float, float] = (1.3, 2.8)
    free_n2: bool = False
    co_center: bool = False
    los_galaxy: LosGalaxyConfig | None = None
    # Sampling budgets
    n_live_a: int = 300
    n_eff_a: int = 1500
    n_live_c: int = 300
    n_eff_c: int = 600
    n_live_d: int = 300
    n_eff_d: int = 800
    n_live_f: int = 300
    n_eff_f: int = 800
    adaptive_source_reg: bool = False


@dataclass(frozen=True)
class ComparisonConfig:
    prior_scale: float = 1.0
    source_padding: float = 0.25
    position_half_width: float = 2.0
    b_sub_max: float = 0.10
    n_live: int = 1000
    n_eff: int = 1500

# ------------------------------------------------------------------ #
# General helpers
# ------------------------------------------------------------------ #
def _storage(out_dir: Path, source_interpolation: str | None = None) -> StageStorageConfig:
    return StageStorageConfig(
        output_dir=out_dir,
        include_schema=True,
        source_interpolation=source_interpolation,
    )


def _pixelized_objective(likelihood, n_live, n_eff, cfg, *, upstream=None):
    return pixelized_objective_provenance(
        likelihood,
        sampling=_sampling_config(n_live, n_eff, cfg, vectorized=True),
        upstream=upstream,
    )


def _sampling_config(n_live, n_eff, cfg, *, vectorized):
    return SamplingConfig(
        n_live=n_live,
        n_eff=n_eff,
        vectorized=vectorized,
        n_batch=200 if vectorized else None,
        vectorized_chunk_size=cfg.vectorized_chunk_size if vectorized else None,
        stabilize_weights=True,
    )


def _run_sampler(
    likelihood,
    n_live: int,
    n_eff: int,
    tag: str,
    cfg: PipeConfig,
    *,
    vectorized: bool = True,
) -> tuple[StagePosterior, dict[str, float]]:
    """Run Nautilus nested sampling and return ``(stage, map_values)``."""
    t0 = time.time()
    scfg = _sampling_config(n_live, n_eff, cfg, vectorized=vectorized)
    captured_map: dict[str, float] = {}

    def _capture_map(sampler, stage_obj: StagePosterior) -> None:
        pts, _log_w, log_l = sampler.posterior()
        pts = np.asarray(pts, dtype=np.float64)
        log_l = np.asarray(log_l, dtype=np.float64)
        finite = np.isfinite(log_l)
        if np.any(finite):
            best_idx = int(np.argmax(np.where(finite, log_l, -np.inf)))
            for i, name in enumerate(stage_obj.param_names):
                captured_map[name] = float(pts[best_idx, i])
        else:
            captured_map.update(stage_obj.medians())

    # Keep the JAX likelihood in the main process and avoid forking its runtime.
    with get_context("spawn").Pool(8) as cpu_pool:
        stage = run_sampling(
            likelihood, scfg, tag=tag,
            sampler_factory=partial(Sampler, pool=(None, cpu_pool)),
            after_sample=_capture_map,
        )
    print(f"[{tag}] Sampling finished in {time.time() - t0:.2f} s")
    return stage, (captured_map or stage.medians())


def _print_summary(tag: str, stage: StagePosterior) -> None:
    print(f"\n[{tag}] Posterior summary (weighted 16 / 50 / 84 percentiles):")
    q = np.array([0.16, 0.5, 0.84])
    for i, name in enumerate(stage.param_names):
        q16, q50, q84 = weighted_quantile(np.asarray(stage.samples[:, i]), stage.weights, q)
        print(f"    {name:24s} = {float(q50):+.4f} ({float(q16 - q50):+.4f}, {float(q84 - q50):+.4f})")


def _normalize_stage_a_position_likelihood(config: dict | None) -> dict | None:
    """Validate image-plane positions and provide nonzero penalty defaults."""
    if config is None:
        return None
    positions = np.asarray(config.get("positions"), dtype=np.float64)
    if (
        positions.ndim != 2
        or positions.shape[1] != 2
        or positions.shape[0] < 2
        or not np.all(np.isfinite(positions))
        or np.unique(positions, axis=0).shape[0] < 2
    ):
        raise ValueError("Stage A position likelihood requires at least two distinct finite (x, y) positions.")
    threshold = float(config.get("threshold_arcsec", 0.25))
    min_log_like = float(config.get("min_log_like", -1.0e10))
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("Stage A position likelihood threshold must be finite and positive.")
    if not np.isfinite(min_log_like) or min_log_like >= 0.0:
        raise ValueError("Stage A position likelihood min_log_like must be finite and negative.")
    normalized = {
        "positions": positions.tolist(),
        "threshold_arcsec": threshold,
        "min_log_like": min_log_like,
    }
    if config.get("source_file") is not None:
        normalized["source_file"] = str(config["source_file"])
    return normalized


def _solve_position_likelihood(
    mass_medians: dict[str, float],
    source_xy: tuple[float, float],
    *,
    threshold_arcsec: float,
    min_log_like: float = -1.0e10,
    tag: str = "pos-like",
    los_galaxy: LosGalaxyConfig | None = None,
) -> dict:
    """Solve lensed image positions for the full reference mass model."""
    mass = PhysicalModel(
        lens_mass=[*_fixed_sie_mass(mass_medians), *_build_los_mass(los_galaxy, reference=mass_medians)],
        source_light=[],
        lens_light=[],
    )
    solver = PointSourceProbModel(
        phys_model=mass,
        observed_positions=[[0.0, 0.0]],
        position_sigma=[0.01],
        source_x=float(source_xy[0]),
        source_y=float(source_xy[1]),
        source_position_fixed=True,
        solver="optimization",
        solver_config={
            "initial_range": 4.0,
            "n_x": 400,
            "n_y": 400,
            "k_keep": 30,
            "num_iters": 20,
            "tolerance": 5.0e-4,
            "cluster_tol": 0.08,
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


def _source_peak_from_package(source_package: dict) -> tuple[float, float]:
    """Return ``(x, y)`` of the brightest reconstructed pixel in the source grid."""
    src_img = np.asarray(source_package["source_image"], dtype=np.float64)
    x_axis = np.asarray(source_package["source_x_axis"], dtype=np.float64)
    y_axis = np.asarray(source_package["source_y_axis"], dtype=np.float64)
    iy, ix = np.unravel_index(int(np.argmax(src_img)), src_img.shape)
    return float(x_axis[ix]), float(y_axis[iy])


def _prior_edge_diagnostics(stage: StagePosterior, tag: str, edge_sigma: float = 3.0) -> dict:
    """Flag parameters whose posterior median sits within ``edge_sigma`` of a bound."""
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
            float(v) for v in weighted_quantile(vals, stage.weights, [0.16, 0.5, 0.84])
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
            "lo": lo,
            "hi": hi,
            "q16": q16,
            "q50": q50,
            "q84": q84,
            "n_sigma_to_edge": float(n_sigma),
            "flagged": flagged,
        }
    return report


def _read_fits_primary(path: Path, label: str) -> tuple[np.ndarray, fits.Header]:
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


def _validate_arcsec_header(header: fits.Header, dpix: float, label: str) -> None:
    if header.get("CUNIT1") == "arcsec" and header.get("CUNIT2") == "arcsec":
        dx = float(header["CDELT1"])
        dy = float(header["CDELT2"])
        if dx <= 0.0 or dy <= 0.0:
            raise ValueError(f"Non-positive CDELT in {label} header: ({dx}, {dy})")
        if not np.allclose((dx, dy), dpix, rtol=1e-4, atol=1e-6):
            raise ValueError(
                f"Pixel scale mismatch in {label} header: CDELT=({dx}, {dy}), expected dpix={dpix}"
            )


def load_dataset_inputs(
    data_dir: Path,
    dpix: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Load data, noise map, normalized PSF, and optional contamination mask.

    Accepts the DR1 filenames or the image/noise names from sim.py.
    Neither the simulator's ideal images nor its masks enter the fit.
    """
    image_path = data_dir / "data.fits"
    noise_path = data_dir / "noise_map.fits"
    if not image_path.exists() and not noise_path.exists():
        image_path = data_dir / "image.fits"
        noise_path = data_dir / "noise.fits"
    psf_path = data_dir / "psf.fits"
    mask_path = data_dir / "contamination_mask.fits"

    image, image_hdr = _read_fits_primary(image_path, "data image")
    if image.shape[0] != image.shape[1]:
        raise ValueError(f"Expected square image cutout, got shape {image.shape} in {image_path}")
    _validate_arcsec_header(image_hdr, dpix, "data image")

    noise, noise_hdr = _read_fits_primary(noise_path, "noise map")
    if noise.shape != image.shape:
        raise ValueError(
            f"Noise map shape {noise.shape} does not match image shape {image.shape} ({noise_path})"
        )
    if not np.all(noise > 0.0):
        raise ValueError(f"Noise map must be strictly positive everywhere: {noise_path}")
    _validate_arcsec_header(noise_hdr, dpix, "noise map")

    psf_raw, _ = _read_fits_primary(psf_path, "PSF kernel")
    psf_raw_sum = float(np.sum(psf_raw))
    psf_clipped = np.clip(psf_raw, 0.0, None)
    psf_sum = float(np.sum(psf_clipped))
    if psf_sum <= 0.0:
        raise ValueError(f"PSF has non-positive total flux after clipping: {psf_path}")
    psf_norm = psf_clipped / psf_sum

    external_mask: np.ndarray | None = None
    if mask_path.is_file():
        with fits.open(mask_path) as hdul:
            if hdul[0].data is None:
                raise ValueError(f"Primary HDU has no data for contamination mask: {mask_path}")
            raw_mask = np.asarray(hdul[0].data)
            mask_hdr = hdul[0].header.copy()
        if raw_mask.ndim != 2 or raw_mask.shape != image.shape:
            raise ValueError(
                f"Mask shape {raw_mask.shape} does not match image shape {image.shape} ({mask_path})"
            )
        if np.issubdtype(raw_mask.dtype, np.floating) and not np.all(np.isfinite(raw_mask)):
            raise ValueError(f"Non-finite values in mask: {mask_path}")
        if raw_mask.dtype != np.bool_ and not np.isin(raw_mask, (0, 1)).all():
            raise ValueError(f"Mask must be binary (0/1 or bool): {mask_path}")
        _validate_arcsec_header(mask_hdr, dpix, "contamination mask")
        external_mask = np.asarray(raw_mask, dtype=bool)

    n_masked = int(external_mask.sum()) if external_mask is not None else 0
    print(
        f"[data] Loaded {data_dir}: image={image.shape}, psf={psf_norm.shape} "
        f"(raw_sum={psf_raw_sum:.6f} -> 1.000000), masked_pixels={n_masked}"
    )
    return (
        image.astype(np.float32),
        noise.astype(np.float32),
        psf_norm.astype(np.float32),
        external_mask,
    )


def load_stage_a_position_likelihood(
    position_path: Path,
    *,
    image_shape: tuple[int, int],
    dpix: float,
    threshold_arcsec: float,
    min_log_like: float,
) -> dict:
    """Load Stage-A image positions strictly from ``stage_a_predicted_image_family.json``."""
    if not position_path.is_file():
        raise FileNotFoundError(f"Missing Stage-A position file: {position_path}")

    payload = json.loads(position_path.read_text())
    if "images" not in payload or not isinstance(payload["images"], list):
        raise ValueError(
            f"Expected 'images' list in stage_a_predicted_image_family.json schema: {position_path}"
        )

    frame = payload.get("coordinate_system")
    if frame is not None:
        if frame.get("name") != "centered_image_plane_arcsec":
            raise ValueError(f"Unexpected coordinate_system.name in {position_path}: {frame.get('name')}")
        if frame.get("x_axis") != "column" or frame.get("y_axis") != "row":
            raise ValueError(f"Unexpected coordinate axes in {position_path}: {frame}")
        if "image_shape" in frame and tuple(frame["image_shape"]) != tuple(image_shape):
            raise ValueError(
                f"Position image_shape {frame['image_shape']} != data shape {list(image_shape)} in {position_path}"
            )
        if "pixel_scale_arcsec" in frame and not np.allclose(
            (dpix, dpix), frame["pixel_scale_arcsec"], rtol=1e-4, atol=1e-6,
        ):
            raise ValueError(
                f"Position pixel_scale_arcsec {frame['pixel_scale_arcsec']} != dpix={dpix} in {position_path}"
            )
        if "origin_pixel" in frame:
            expected_origin = ((image_shape[1] - 1) / 2.0, (image_shape[0] - 1) / 2.0)
            if not np.allclose(frame["origin_pixel"], expected_origin, atol=1e-6):
                raise ValueError(
                    f"Position origin_pixel {frame['origin_pixel']} != expected {expected_origin} in {position_path}"
                )

    images = payload["images"]
    if "image_count" in payload and len(images) != int(payload["image_count"]):
        raise ValueError(
            f"image_count ({payload['image_count']}) != len(images) ({len(images)}) in {position_path}"
        )

    positions = [
        [float(item["position_arcsec"][0]), float(item["position_arcsec"][1])]
        for item in images
    ]
    if len(positions) < 2:
        raise ValueError(
            f"Stage-A position likelihood requires at least 2 images, got {len(positions)} in {position_path}"
        )
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"Non-finite coordinates in {position_path}")

    return _normalize_stage_a_position_likelihood({
        "positions": positions,
        "threshold_arcsec": float(threshold_arcsec),
        "min_log_like": min_log_like,
        "source_file": str(position_path),
    })


# ------------------------------------------------------------------ #
# Model builders (shared across stages)
# ------------------------------------------------------------------ #
def _fixed_mass_center(x: float, y: float) -> tuple[ParamU, ParamU]:
    cx = ParamU("center_x_mass", float(x))
    cy = ParamU("center_y_mass", float(y))
    cx.to_static()
    cy.to_static()
    return cx, cy


def _fixed_sie_mass(medians: dict[str, float]) -> tuple[SIE, Shear]:
    cx, cy = _fixed_mass_center(medians["center_x_mass"], medians["center_y_mass"])
    sie = SIE(
        theta_E=ParamU("theta_E", float(medians["theta_E"])),
        e1=ParamU("e1_mass", float(medians["e1_mass"])),
        e2=ParamU("e2_mass", float(medians["e2_mass"])),
        center_x=cx,
        center_y=cy,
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


def _build_double_sersic_dynamic(
    center_xy: tuple[float, float],
    *,
    free_n2: bool = False,
) -> list[SersicEllipse]:
    """Build co-centered Double Sersic with static unit ``Ie=1.0`` linear bases."""
    cx0, cy0 = float(center_xy[0]), float(center_xy[1])
    cx = ParamU(
        "center_x_lens", cx0,
        prior_type="gaussian", prior_settings=[cx0, 0.1],
        limits=[cx0 - 0.5, cx0 + 0.5],
    )
    cy = ParamU(
        "center_y_lens", cy0,
        prior_type="gaussian", prior_settings=[cy0, 0.1],
        limits=[cy0 - 0.5, cy0 + 0.5],
    )
    cx.to_dynamic()
    cy.to_dynamic()

    # Component 1: exponential-like outer component (fixed n=1 breaks label switching)
    r1 = ParamU("R_sersic_1", 1.2, prior_type="uniform", prior_settings=[0.1, 8.0], limits=[0.05, 10.0])
    e1_1 = ParamU("e1_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    e2_1 = ParamU("e2_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    n1 = ParamU("n_sersic_1", 1.0)
    ie1 = ParamU("Ie_lens_1", 1.0)
    for p in (r1, e1_1, e2_1):
        p.to_dynamic()
    n1.to_static(1.0)
    ie1.to_static(1.0)

    # Component 2: bulge-like inner component (fixed n=4 by default, or free [0.5, 5.0])
    r2 = ParamU("R_sersic_2", 0.5, prior_type="uniform", prior_settings=[0.05, 5.0], limits=[0.03, 8.0])
    e1_2 = ParamU("e1_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    e2_2 = ParamU("e2_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    if free_n2:
        n2 = ParamU("n_sersic_2", 4.0, prior_type="uniform", prior_settings=[0.5, 5.0], limits=[0.5, 5.0])
        n2.to_dynamic()
    else:
        n2 = ParamU("n_sersic_2", 4.0)
        n2.to_static(4.0)
    ie2 = ParamU("Ie_lens_2", 1.0)
    for p in (r2, e1_2, e2_2):
        p.to_dynamic()
    ie2.to_static(1.0)

    s1 = SersicEllipse(R_sersic=r1, n_sersic=n1, e1=e1_1, e2=e2_1, center_x=cx, center_y=cy, Ie=ie1)
    s2 = SersicEllipse(R_sersic=r2, n_sersic=n2, e1=e1_2, e2=e2_2, center_x=cx, center_y=cy, Ie=ie2)
    return [s1, s2]


def _build_double_sersic_fixed(params_d: dict[str, float]) -> list[SersicEllipse]:
    """Build co-centered Double Sersic with fixed nonlinear params and unit ``Ie=1.0``."""
    cx = ParamU("center_x_lens", float(params_d["center_x_lens"]))
    cy = ParamU("center_y_lens", float(params_d["center_y_lens"]))
    cx.to_static()
    cy.to_static()

    r1 = ParamU("R_sersic_1", float(params_d["R_sersic_1"]))
    n1 = ParamU("n_sersic_1", float(params_d.get("n_sersic_1", 1.0)))
    e1_1 = ParamU("e1_lens_1", float(params_d["e1_lens_1"]))
    e2_1 = ParamU("e2_lens_1", float(params_d["e2_lens_1"]))
    ie1 = ParamU("Ie_lens_1", 1.0)

    r2 = ParamU("R_sersic_2", float(params_d["R_sersic_2"]))
    n2 = ParamU("n_sersic_2", float(params_d.get("n_sersic_2", 4.0)))
    e1_2 = ParamU("e1_lens_2", float(params_d["e1_lens_2"]))
    e2_2 = ParamU("e2_lens_2", float(params_d["e2_lens_2"]))
    ie2 = ParamU("Ie_lens_2", 1.0)

    for p in (r1, n1, e1_1, e2_1, ie1, r2, n2, e1_2, e2_2, ie2):
        p.to_static()

    s1 = SersicEllipse(R_sersic=r1, n_sersic=n1, e1=e1_1, e2=e2_1, center_x=cx, center_y=cy, Ie=ie1)
    s2 = SersicEllipse(R_sersic=r2, n_sersic=n2, e1=e1_2, e2=e2_2, center_x=cx, center_y=cy, Ie=ie2)
    return [s1, s2]


# ------------------------------------------------------------------ #
# Stage A : SIE + shear + co-centered 2-MGE lens light + 1-MGE source
# ------------------------------------------------------------------ #
def _build_los_light(
    config: LosGalaxyConfig | None,
    fixed: dict[str, float] | None = None,
) -> list[GaussianEllipse | SersicEllipse]:
    """Return the optional image-plane component as a unit-amplitude basis."""
    if config is None:
        return []

    def param(name, value, prior, settings, limits, *, vary=True):
        full_name = f"{name}_los"
        p = ParamU(full_name, value, prior_type=prior, prior_settings=settings, limits=limits)
        if vary and fixed is None:
            p.to_dynamic()
        else:
            p.to_static(float(fixed[full_name]) if vary else value)
        return p

    centers = {}
    for axis, mean in zip(("x", "y"), config.center):
        half_width = config.center_half_width
        centers[f"center_{axis}"] = param(
            f"center_{axis}", mean, "truncated_gaussian", [mean, config.center_sigma],
            [mean - half_width, mean + half_width],
        )
    ellipticity = {
        name: param(name, 0.0, "truncated_gaussian", [0.0, 0.2], [-0.4, 0.4],
                    vary=config.elliptical)
        for name in ("e1", "e2")
    }
    is_gaussian = config.profile == "gaussian"
    low, high = config.size_range
    size = param(
        "sigma" if is_gaussian else "R_sersic",
        float(np.sqrt(low * high)), "log_uniform", [low, high], [low, high],
    )
    amplitude = ParamU("flux_los" if is_gaussian else "Ie_los", 1.0)
    amplitude.to_static(1.0)
    if is_gaussian:
        return [GaussianEllipse(sigma=size, flux=amplitude, **centers, **ellipticity)]
    index = ParamU("n_sersic_los", 1.0)
    index.to_static(1.0)
    return [SersicEllipse(R_sersic=size, n_sersic=index, Ie=amplitude, **centers, **ellipticity)]


def _build_los_mass(
    config: LosGalaxyConfig | None,
    *,
    light: GaussianEllipse | SersicEllipse | None = None,
    reference: dict[str, float] | None = None,
    posterior: StagePosterior | None = None,
) -> list[SIS]:
    """Build the optional SIS at the fitted light center or a fixed reference."""
    if config is None or config.theta_e_max is None:
        return []

    name = "theta_E_los"
    limits = (0.0, config.theta_e_max)
    if posterior is not None:
        median, std = posterior.median_std(name)
        sigma = max(posterior.factor_std * std, 0.1 * abs(median), 0.01)
        strength = ParamU(
            name, median, prior_type="truncated_gaussian",
            prior_settings=(median, sigma), limits=limits,
        )
        strength.to_dynamic()
    elif reference is not None:
        strength = ParamU(name, reference[name])
        strength.to_static()
    else:
        strength = ParamU(name, limits[1] / 2, prior_type="uniform", prior_settings=limits, limits=limits)
        strength.to_dynamic()

    if light is not None:
        cx, cy = light.center_x, light.center_y
    else:
        cx, cy = (ParamU(f"center_{axis}_los", reference[f"center_{axis}_los"]) for axis in ("x", "y"))
        cx.to_static()
        cy.to_static()
    return [SIS(theta_E=strength, center_x=cx, center_y=cy)]


def _export_los_light(likelihood, theta, amplitude, total_light, out_dir, stage, *, mask=False):
    """Export the fitted PSF-convolved LOS basis and the remaining main-lens light."""
    simulator = likelihood.sim_obj
    grid = simulator.sim_config
    component = likelihood.phys_model.lens_light[-1]
    with ck.ActiveContext(likelihood):
        likelihood.fill_params(jnp.asarray(theta))
        profile = component.light(x=grid.xgrid_sub, y=grid.ygrid_sub)
    image = np.asarray(
        amplitude * fftconvolve(bin_image_general(profile, grid.nsub),
                                simulator.psf_kernel, mode="same"),
        dtype=np.float64,
    )
    if mask:
        image = np.where(np.asarray(likelihood.unmask, dtype=bool), image, 0.0)
    for name, pixels in (("los_light", image), ("main_lens_light", total_light - image)):
        fits.writeto(out_dir / f"stage_{stage}_{name}.fits", pixels.astype(np.float32), overwrite=True)


def build_stage_a_likelihood(
    image_data,
    noise_map,
    psf_kernel,
    mask,
    cfg: PipeConfig,
    *,
    position_likelihood: dict | None = None,
) -> ImageProbModel:
    position_likelihood = _normalize_stage_a_position_likelihood(position_likelihood)
    r_out = cfg.r_out_override if cfg.r_out_override is not None else cfg.r_out_default
    sie = SIE(
        theta_E=ParamU("theta_E", 1.0, prior_type="uniform", prior_settings=[0.3, 3.5], limits=[0.1, 5.0]),
        e1=ParamU("e1_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-0.9, 0.9]),
        e2=ParamU("e2_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-0.9, 0.9]),
        center_x=ParamU("center_x_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0]),
        center_y=ParamU("center_y_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=ParamU("gamma1", 0.0, prior_type="uniform", prior_settings=[-0.2, 0.2], limits=[-0.5, 0.5]),
        gamma2=ParamU("gamma2", 0.0, prior_type="uniform", prior_settings=[-0.2, 0.2], limits=[-0.5, 0.5]),
    )
    for p in (sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y, shear.gamma1, shear.gamma2):
        p.to_dynamic()

    # 1-MGE source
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

    # Both lens light components share a center, optionally with the SIE.
    if cfg.co_center:
        cx_l, cy_l = sie.center_x, sie.center_y
    else:
        cx_l = ParamU("center_x_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0])
        cy_l = ParamU("center_y_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0])
        cx_l.to_dynamic()
        cy_l.to_dynamic()
    e1_l1 = ParamU("e1_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e2_l1 = ParamU("e2_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e1_l2 = ParamU("e1_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e2_l2 = ParamU("e2_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    for p in (e1_l1, e2_l1, e1_l2, e2_l2):
        p.to_dynamic()

    sigma_min_lens = max(0.25 * cfg.dpix, 0.02)
    sigma_list_lens = generate_radial_basis_knots(
        dpix=cfg.dpix, n_sigmas=cfg.n_gaussians_lens,
        log_rmin=np.log10(sigma_min_lens), log_rmax=np.log10(r_out), mode="mge",
    )
    lens_gaussians = []
    for gid, (e1_l, e2_l) in ((1, (e1_l1, e2_l1)), (2, (e1_l2, e2_l2))):
        for i, sigma in enumerate(sigma_list_lens):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_lens_{gid}_{i}", float(sigma)),
                center_x=cx_l, center_y=cy_l, e1=e1_l, e2=e2_l,
                flux=ParamU(f"flux_lens_{gid}_{i}", 1.0),
            )
            g.sigma.to_static(float(sigma))
            g.flux.to_static(1.0)
            lens_gaussians.append(g)

    los_light = _build_los_light(cfg.los_galaxy)
    los_mass = _build_los_mass(cfg.los_galaxy, light=los_light[0] if los_light else None)
    phys = PhysicalModel(
        lens_mass=[sie, shear, *los_mass],
        source_light=source_gaussians,
        lens_light=lens_gaussians + los_light,
    )
    return ImageProbModel(
        image_data=image_data,
        noise_map=noise_map,
        psf_kernel=psf_kernel,
        dpix=cfg.dpix,
        nsub=cfg.nsub,
        phys_model=phys,
        use_linear=True,
        solver_type="nnls",
        mask=mask,
        position_likelihood=position_likelihood,
    )


def run_stage_a(
    image_data,
    noise_map,
    psf_kernel,
    external_mask,
    out_dir: Path,
    cfg: PipeConfig,
    *,
    position_likelihood: dict | None = None,
    skip_done: bool = False,
):
    print("\n" + "=" * 66)
    print(" Stage A : SIE + shear + co-centered 2-MGE lens + 1-MGE source")
    print("=" * 66)
    position_likelihood = _normalize_stage_a_position_likelihood(position_likelihood)
    if position_likelihood is not None:
        print(
            f"[stage-A] Using {len(position_likelihood['positions'])} image positions "
            f"from {position_likelihood.get('source_file', 'command line')} "
            f"(source-plane threshold={position_likelihood['threshold_arcsec']:.3f}\", "
            f"min_log_like={position_likelihood['min_log_like']:.3g}): "
            f"{position_likelihood['positions']}"
        )
    else:
        print("[stage-A] Position likelihood disabled.")
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_a.pkl"
    r_out = cfg.r_out_override if cfg.r_out_override is not None else cfg.r_out_default
    mask_a = make_circular_mask(image_data.shape, cfg.dpix, r_out, external_mask=external_mask)
    cfg_a = replace(cfg, vectorized_chunk_size=200)
    objective = artifact_fingerprint(dict(
        image=image_data, noise=noise_map, psf=psf_kernel, mask=mask_a,
        dpix=cfg.dpix, nsub=cfg.nsub, n_gaussians_lens=cfg.n_gaussians_lens,
        n_gaussians_src=cfg.n_gaussians_src, r_out=r_out, co_center=cfg.co_center,
        los=asdict(cfg.los_galaxy) if cfg.los_galaxy is not None else None,
        position=position_likelihood,
        sampling=asdict(_sampling_config(cfg.n_live_a, cfg.n_eff_a, cfg_a, vectorized=True)),
    ))
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "a")
        extra = payload["extra"]
        if extra.get("objective") != objective:
            raise ValueError(
                "[stage-A] Cached inputs or settings differ from the requested ones. "
                "Use a fresh output directory or rerun the full pipeline without --skip-done."
            )
        stage = stage_from_payload(payload)
        print("[stage-A] Loaded cached checkpoint.")
        src_model = extra.get("source_light_model")
        return (
            stage,
            extra["medians"],
            extra["map_values"],
            np.asarray(extra["lens_light_model"]),
            np.asarray(src_model, dtype=np.float64) if src_model is not None else None,
        )

    likelihood = build_stage_a_likelihood(
        image_data, noise_map, psf_kernel, mask_a, cfg,
        position_likelihood=position_likelihood,
    )
    stage, map_values = _run_sampler(
        likelihood, cfg.n_live_a, cfg.n_eff_a, "stage-A",
        cfg_a,
    )
    _print_summary("stage-A", stage)

    medians = stage.medians()
    if cfg.co_center:
        for params in (medians, map_values):
            params.update(center_x_lens=params["center_x_mass"], center_y_lens=params["center_y_mass"])
    q_map = [map_values[n] for n in stage.param_names]

    # Use MAP for 2-MGE lens-light export to avoid label-switching median bias.
    likelihood.set_values(q_map)
    fwd = likelihood.forward_model(
        use_linear=True, return_intensity=True, ret_each_plane=True,
        image_map=likelihood.image_data, noise_map=likelihood.noise_map,
    )
    source_light_model = np.asarray(fwd[0], dtype=np.float64)
    lens_light_model = np.asarray(fwd[1], dtype=np.float64)
    los_amplitude = None
    if cfg.los_galaxy is not None:
        los_amplitude = float(fwd[2][-1])
        _export_los_light(likelihood, q_map, los_amplitude, lens_light_model, out_dir, "a")

    pos_penalty_map = None
    pos_max_sep_map = None
    if likelihood._has_pos_penalty:
        with ck.ActiveContext(likelihood):
            likelihood.fill_params(jnp.asarray(q_map))
            beta_x, beta_y = likelihood.phys_model.deflection(
                likelihood._pos_px, likelihood._pos_py,
            )
        bx = np.asarray(beta_x, dtype=np.float64)
        by = np.asarray(beta_y, dtype=np.float64)
        pos_max_sep_map = float(
            np.max(np.hypot(bx[:, None] - bx[None, :], by[:, None] - by[None, :]))
        )
        threshold = position_likelihood["threshold_arcsec"]
        min_log_like = position_likelihood["min_log_like"]
        ratio = max(0.0, pos_max_sep_map - threshold) / threshold
        pos_penalty_map = float(np.clip(min_log_like * (-np.expm1(-ratio)), min_log_like, 0.0))
        print(
            f"[stage-A] Position check at MAP: penalty={pos_penalty_map:.3e}, "
            f"max_sep={pos_max_sep_map:.4f}\""
        )

    save_stage(
        storage, "a", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            map_values=map_values,
            lens_light_model=lens_light_model,
            source_light_model=source_light_model,
            r_out_stage_a=float(r_out),
            co_center=cfg.co_center,
            position_likelihood=position_likelihood,
            position_penalty_map=pos_penalty_map,
            position_max_sep_map=pos_max_sep_map,
            los_amplitude=los_amplitude,
            objective=objective,
        ),
    )
    try:
        plot_model_results(
            likelihood, jnp.asarray(q_map),
            save_path=str(out_dir / "stage_a_model.png"),
            title="Stage A : SIE + 2-MGE lens + 1-MGE source"
                  + (" + LOS light" if cfg.los_galaxy is not None else "") + " (MAP)",
            show_critical_lines=True,
            show_caustics=True,
        )
    except Exception as err:
        print(f"[stage-A] Plotting failed (non-fatal): {err}")

    return stage, medians, map_values, lens_light_model, source_light_model


# ------------------------------------------------------------------ #
# Stage B : Subtracted image diagnostics and automated arc mask
# ------------------------------------------------------------------ #
def run_stage_b(
    image_data,
    noise_map,
    lens_light_model,
    medians_a: dict[str, float],
    external_mask,
    out_dir: Path,
    cfg: PipeConfig,
    *,
    psf_kernel=None,
    stage_a: StagePosterior | None = None,
    source_light_model=None,
    skip_done: bool = False,
) -> dict:
    print("\n" + "=" * 66)
    print(" Stage B : Lens-light-subtracted QA and automated arc mask")
    print("=" * 66)
    theta_e_a = float(medians_a["theta_E"])
    r_in = float(cfg.r_in_override) if cfg.r_in_override is not None else adaptive_inner_radius(theta_e_a)
    r_out = float(cfg.r_out_override) if cfg.r_out_override is not None else cfg.r_out_default

    cx_l = float(medians_a["center_x_lens"])
    cy_l = float(medians_a["center_y_lens"])
    cx_s = float(medians_a["center_x_src"])
    cy_s = float(medians_a["center_y_src"])
    lens_sub = np.asarray(image_data, dtype=np.float64) - np.asarray(lens_light_model, dtype=np.float64)
    fit_mask = make_annular_mask(
        lens_sub.shape, cfg.dpix, r_in, r_out, center_xy=(cx_l, cy_l),
        external_mask=external_mask,
    )
    psf_for_mask = (
        np.asarray(psf_kernel, dtype=np.float64)
        if psf_kernel is not None
        else np.ones((1, 1), dtype=np.float64)
    )
    los_cfg_dict = asdict(cfg.los_galaxy) if cfg.los_galaxy is not None else None
    stage_a_fingerprint = (
        dict(
            samples=np.asarray(stage_a.samples, dtype=np.float64),
            weights=np.asarray(stage_a.weights, dtype=np.float64),
            param_names=list(stage_a.param_names),
        )
        if stage_a is not None
        else None
    )
    source_model_arr = (
        np.asarray(source_light_model, dtype=np.float64)
        if source_light_model is not None
        else None
    )
    objective = artifact_fingerprint(dict(
        residual=lens_sub, noise=noise_map, fit_mask=fit_mask, medians=medians_a,
        psf_kernel=psf_for_mask, stage_a=stage_a_fingerprint,
        source_model=source_model_arr, los_galaxy=los_cfg_dict,
        dpix=cfg.dpix, radii=(r_in, r_out), seed_radii=cfg.seed_radii,
        arc_mask_method="manual_annulus" if cfg.seed_radii is not None else "build_lensed_arc_mask",
        position_threshold=cfg.pos_thr_stage_c,
    ))
    meta_path = out_dir / "stage_b_meta.json"
    seed_path = out_dir / "stage_b_source_seed_mask.fits"
    if skip_done and meta_path.exists() and seed_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("objective") == objective:
            print("[stage-B] Loaded cached mask metadata.")
            return meta

    fits.writeto(out_dir / "stage_b_lens_subtracted.fits", lens_sub.astype(np.float32), overwrite=True)
    if cfg.seed_radii is None:
        seed_mask, arc_mask_info = build_lensed_arc_mask(
            lens_sub=lens_sub,
            noise_map=noise_map,
            psf_kernel=psf_for_mask,
            fit_mask=fit_mask,
            dpix=cfg.dpix,
            lens_center=(cx_l, cy_l),
            mass_params=medians_a,
            posterior_samples=stage_a,
            source_model=source_model_arr,
            los_config=los_cfg_dict,
            r_in=r_in,
            r_out=r_out,
            return_info=True,
        )
        arc_mask_method = "auto"
    else:
        seed_in, seed_out = cfg.seed_radii
        seed_mask = make_annular_mask(
            lens_sub.shape, cfg.dpix, seed_in, seed_out, center_xy=(cx_l, cy_l),
            external_mask=fit_mask,
        )
        arc_mask_method = "manual_annulus"
        arc_mask_info = None

    seed_count = int(np.count_nonzero(~seed_mask))
    if seed_count < 2:
        raise ValueError("The source seed/arc mask must include at least two fitted pixels.")
    if cfg.seed_radii is None:
        _, _, rr_b = coordinate_grids(lens_sub.shape, cfg.dpix, center_xy=(cx_l, cy_l))
        seed_in = float(rr_b[~seed_mask].min())
        seed_out = float(rr_b[~seed_mask].max())
        diag_b = arc_mask_info["diagnostics"]
        print(
            f"[stage-B] Auto arc mask: mode={diag_b['mode']}, "
            f"kept={seed_count} pixels (r={seed_in:.3f}\"–{seed_out:.3f}\"), "
            f"runtime={arc_mask_info['runtime_ms']:.1f} ms"
        )
    else:
        print(f'[stage-B] Manual source seed: {seed_in:.3f}"–{seed_out:.3f}", {seed_count} pixels.')

    pos_like_a = _solve_position_likelihood(
        medians_a, (cx_s, cy_s), threshold_arcsec=cfg.pos_thr_stage_c, tag="stage-B pos-like",
        los_galaxy=cfg.los_galaxy,
    )
    img_pos = np.asarray(pos_like_a["positions"], dtype=np.float64)
    dists_from_lens = np.hypot(img_pos[:, 0] - cx_l, img_pos[:, 1] - cy_l)
    min_img_dist = float(np.min(dists_from_lens))
    core_image_warning = bool(min_img_dist < r_in + 0.15)
    print(f"[stage-B] theta_E_A={theta_e_a:.3f}\" -> r_in={r_in:.3f}\", r_out={r_out:.2f}\"")
    print(f"[stage-B] Min predicted image distance from lens center = {min_img_dist:.3f}\"")
    if core_image_warning:
        print(
            f"[stage-B] WARNING: Predicted image at {min_img_dist:.3f}\" is close to "
            f"r_in={r_in:.3f}\" — inspect stage_b_check.png before trusting Stage C!"
        )

    snr_map = lens_sub / np.asarray(noise_map, dtype=np.float64)
    if external_mask is not None and np.any(~np.asarray(external_mask, dtype=bool)):
        unmasked = ~np.asarray(external_mask, dtype=bool)
        snr_plot = np.where(unmasked, snr_map, np.nan)
        img_valid = image_data[unmasked]
        sub_valid = lens_sub[unmasked]
        snr_valid = snr_map[unmasked]
    else:
        snr_plot, img_valid, sub_valid, snr_valid = snr_map, image_data, lens_sub, snr_map

    fits.writeto(seed_path, seed_mask.astype(np.uint8), overwrite=True)

    # Display the fit and source seed annuli alongside the residuals.
    ny, nx = image_data.shape
    extent = [-nx * cfg.dpix / 2.0, nx * cfg.dpix / 2.0, -ny * cfg.dpix / 2.0, ny * cfg.dpix / 2.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    draw_image_panel(
        axes[0], image_data, extent=extent, title="Data image",
        cmap="viridis", vmin=0.0, vmax=float(np.nanpercentile(img_valid, 99.5)),
    )
    draw_image_panel(
        axes[1], lens_sub, extent=extent, title="Data - Stage-A lens light",
        cmap="viridis", vmin=float(np.nanpercentile(sub_valid, 1.0)),
        vmax=float(np.nanpercentile(sub_valid, 99.5)),
    )
    draw_image_panel(
        axes[2], snr_plot, extent=extent,
        title=f"S/N map (red: r_in={r_in:.2f}\", white: r_out={r_out:.2f}\")",
        cmap="RdBu_r", vmin=-5.0, vmax=max(5.0, float(np.nanpercentile(snr_valid, 99.5))),
    )
    for ax in axes:
        ax.add_patch(Circle((cx_l, cy_l), r_in, fill=False, edgecolor="red", lw=1.6))
        ax.add_patch(Circle((cx_l, cy_l), r_out, fill=False, edgecolor="white", ls="--", lw=1.2))
        ax.plot(img_pos[:, 0], img_pos[:, 1], "kx", markersize=7, markeredgewidth=1.6)
        if external_mask is not None and np.any(external_mask):
            ax.contour(external_mask, levels=[0.5], origin="lower", extent=extent, colors="orange", linewidths=1.0)
    if np.any(seed_mask):
        axes[2].contour(
            ~seed_mask, levels=[0.5], origin="lower", extent=extent, colors="cyan",
        )
    axes[2].set_title(axes[2].get_title() + "\nCyan: arc mask")
    plt.tight_layout()
    fig_path = out_dir / "stage_b_check.png"
    plt.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage-B] Diagnostic check panel saved to {fig_path}")

    meta = dict(
        r_in=r_in,
        r_out=r_out,
        lens_center_a=[cx_l, cy_l],
        source_center_a=[cx_s, cy_s],
        arc_mask_method=arc_mask_method,
        arc_mask_info=arc_mask_info,
        source_seed_radii=[seed_in, seed_out],
        source_seed_pixels=seed_count,
        objective=objective,
        position_likelihood_stage_c=pos_like_a,
        min_predicted_image_dist=min_img_dist,
        core_image_warning=core_image_warning,
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


# ------------------------------------------------------------------ #
# Plotting helper for pixelized stages (C, D, F)
# ------------------------------------------------------------------ #
def _plot_pixelized_diagnostics(
    tag: str,
    likelihood: PixelizedImageProbModelOperator,
    theta_dict: dict[str, float],
    param_names: list[str],
    dpix: float,
    save_path: Path,
    *,
    core_center: tuple[float, float] | None = None,
) -> tuple[object, object]:
    theta = jnp.asarray([theta_dict[n] for n in param_names])
    result, diag = likelihood.evaluate_with_diagnostics(theta, include_components=True)
    require_valid_reconstruction(result, diag, context=f"plotting {tag}")

    img = np.asarray(likelihood.image_data, dtype=np.float64)
    mask = ~np.asarray(likelihood.unmask, dtype=bool)
    model_tot = np.asarray(result.model_image, dtype=np.float64)
    norm_res = np.asarray(diag.normalized_residuals, dtype=np.float64)
    n = int(likelihood.phys_model.source_light[0].n)
    src_plane = np.asarray(result.source_pixels, dtype=np.float64).reshape(n, n)
    xmin, xmax, ymin, ymax = (float(v) for v in result.source_bbox)

    ny, nx = img.shape
    ext_i = [-nx * dpix / 2.0, nx * dpix / 2.0, -ny * dpix / 2.0, ny * dpix / 2.0]
    ext_s = [xmin, xmax, ymin, ymax]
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
        title = "Main lens + LOS light" if len(likelihood.phys_model.lens_light) > 2 else "Lens light (2-Sersic)"
        draw_image_panel(axes[idx], lens_img, extent=ext_i, title=title, cmap="viridis", vmin=0.0, vmax=vmax)
        idx += 1
        draw_image_panel(
            axes[idx], src_img, extent=ext_i, title="Source model (image plane)",
            cmap="viridis", vmin=0.0, vmax=max(1e-6, float(np.nanpercentile(src_img[~mask], 99.5))),
        )
        idx += 1

    draw_image_panel(
        axes[idx], np.where(mask, np.nan, norm_res), extent=ext_i,
        title=f"Norm residual\nchi2={diag.chi2:.1f}", cmap="RdBu_r", vmin=-3.5, vmax=3.5,
    )
    if core_center is not None:
        axes[idx].add_patch(Circle(core_center, 0.2, fill=False, edgecolor="lime", lw=1.2, ls="--"))
    idx += 1

    draw_image_panel(
        axes[idx], src_plane, extent=ext_s,
        title=f"Source plane\n(lam={diag.lambda_reg:.2e})",
        cmap="viridis",
    )

    with ck.ActiveContext(likelihood):
        if param_names:
            likelihood.fill_params(theta)
        overlay_critical_and_caustics(
            image_axes=[axes[0], axes[1]],
            source_ax=axes[idx],
            lens_mass=likelihood.phys_model,
        )
    axes[idx].set_xlim(xmin, xmax)
    axes[idx].set_ylim(ymin, ymax)

    fig.suptitle(f"[{tag}]", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[{tag}] Diagnostic plot saved to {save_path}")
    return result, diag


# ------------------------------------------------------------------ #
# Stage C : SIE + shear + uniform pixelized source on annulus
# ------------------------------------------------------------------ #
def run_stage_c(
    lens_sub,
    noise_map,
    psf_kernel,
    annular_mask,
    stage_a: StagePosterior,
    stage_b_meta: dict,
    source_seed_mask,
    out_dir: Path,
    cfg: PipeConfig,
    *,
    skip_done: bool = False,
):
    print("\n" + "=" * 66)
    print(" Stage C : SIE + shear + uniform pix source on [r_in, r_out]")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_c.pkl"

    if cfg.co_center:
        center = _fixed_mass_center(*stage_b_meta["lens_center_a"])
    else:
        center = (
            stage_a.gaussian("center_x_mass", model="SIE", attr="center_x", limits=[-1.0, 1.0]),
            stage_a.gaussian("center_y_mass", model="SIE", attr="center_y", limits=[-1.0, 1.0]),
        )
    sie = SIE(
        theta_E=stage_a.gaussian("theta_E", model="SIE", attr="theta_E", limits=[0.1, 5.0]),
        e1=stage_a.gaussian("e1_mass", model="SIE", attr="e1", limits=[-0.9, 0.9]),
        e2=stage_a.gaussian("e2_mass", model="SIE", attr="e2", limits=[-0.9, 0.9]),
        center_x=center[0],
        center_y=center[1],
    )
    shear = Shear(
        gamma1=stage_a.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_a.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    log_lam = ParamU(
        "log_lambda_reg", float(np.mean(C_LOG_LAMBDA_BOUNDS)),
        prior_type="uniform", prior_settings=C_LOG_LAMBDA_BOUNDS, limits=C_LOG_LAMBDA_BOUNDS,
    )
    log_lam.to_dynamic()

    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        log_lambda_reg=log_lam,
        regularization_type=cfg.pixel_regularization_type,
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    los_mass = _build_los_mass(cfg.los_galaxy, reference=stage_a.medians(), posterior=stage_a)
    phys = PhysicalModel(lens_mass=[sie, shear, *los_mass], source_light=[pix_src], lens_light=[])
    likelihood = PixelizedImageProbModelOperator(
        image_data=lens_sub,
        noise_map=noise_map,
        psf_kernel=psf_kernel,
        dpix=cfg.dpix,
        nsub=cfg.nsub_pix,
        phys_model=phys,
        mask=annular_mask,
        position_likelihood=stage_b_meta["position_likelihood_stage_c"],
        solver_type=cfg.pixel_solver_type,
        preconditioner_type=cfg.pixel_preconditioner_type,
        block_size=cfg.pixel_block_size,
        evidence_logdet=cfg.evidence_logdet,
        evidence_block_size=cfg.evidence_block_size,
        source_seed_mask=source_seed_mask,
        source_support_mask=source_seed_mask,
    )

    objective = _pixelized_objective(likelihood, cfg.n_live_c, cfg.n_eff_c, cfg)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "c")
        extra = payload["extra"]
        if extra.get("objective") == objective:
            print("[stage-C] Loaded cached checkpoint.")
            return stage_from_payload(payload), extra["medians"], extra["s1_package"]

    stage, _map_c = _run_sampler(likelihood, cfg.n_live_c, cfg.n_eff_c, "stage-C", cfg)
    _print_summary("stage-C", stage)
    medians = stage.medians()
    if cfg.co_center:
        medians["center_x_mass"], medians["center_y_mass"] = stage_b_meta["lens_center_a"]
    if los_mass:
        medians.update(center_x_los=float(los_mass[0].center_x.value),
                       center_y_los=float(los_mass[0].center_y.value))

    s1_package = export_source_package(
        likelihood, medians, stage.param_names, n=cfg.nsrc,
        context="exporting Stage-C reference source",
        record_source_interpolation=True,
    )
    s1_package["log_lambda_best"] = float(medians["log_lambda_reg"])
    s1_package["lambda_best"] = float(np.exp(medians["log_lambda_reg"]))
    s1_package["source_peak_xy"] = list(_source_peak_from_package(s1_package))

    save_stage(
        storage, "c", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage, extra=dict(medians=medians, s1_package=s1_package, objective=objective),
    )
    _plot_pixelized_diagnostics(
        "stage-C", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_c_model.png",
    )
    return stage, medians, s1_package


# ------------------------------------------------------------------ #
# Stage D : Full circle [0, r_out] joint Double Sersic + pix source
# ------------------------------------------------------------------ #
def run_stage_d(
    image_data,
    noise_map,
    psf_kernel,
    full_circle_mask,
    medians_a: dict[str, float],
    medians_c: dict[str, float],
    source_seed_mask,
    out_dir: Path,
    cfg: PipeConfig,
    *,
    skip_done: bool = False,
):
    print("\n" + "=" * 66)
    print(" Stage D : Full-circle joint Double Sersic with fixed SIE and lambda")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_d.pkl"
    log_lam = ParamU("log_lambda_reg", float(medians_c["log_lambda_reg"]))
    log_lam.to_static()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        log_lambda_reg=log_lam,
        regularization_type=cfg.pixel_regularization_type,
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    lens_sersics = _build_double_sersic_dynamic(
        (float(medians_a["center_x_lens"]), float(medians_a["center_y_lens"])),
        free_n2=cfg.free_n2,
    )
    sie, shear = _fixed_sie_mass(medians_c)
    lens_sersics += _build_los_light(cfg.los_galaxy)
    los_mass = _build_los_mass(cfg.los_galaxy, reference=medians_c)
    phys = PhysicalModel(lens_mass=[sie, shear, *los_mass], source_light=[pix_src], lens_light=lens_sersics)
    likelihood = PixelizedImageProbModelOperator(
        image_data=image_data,
        noise_map=noise_map,
        psf_kernel=psf_kernel,
        dpix=cfg.dpix,
        nsub=cfg.nsub_pix,
        phys_model=phys,
        mask=full_circle_mask,
        position_likelihood=None,
        solver_type=cfg.pixel_solver_type,
        preconditioner_type=cfg.pixel_preconditioner_type,
        block_size=cfg.pixel_block_size,
        evidence_logdet=cfg.evidence_logdet,
        evidence_block_size=cfg.evidence_block_size,
        source_seed_mask=source_seed_mask,
        source_support_mask=source_seed_mask,
    )

    objective = _pixelized_objective(likelihood, cfg.n_live_d, cfg.n_eff_d, cfg)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "d")
        extra = payload["extra"]
        if extra.get("objective") == objective:
            print("[stage-D] Loaded cached checkpoint.")
            return (
                stage_from_payload(payload), extra["medians"], extra["map_values"],
                np.asarray(extra["model_lens_d"]), np.asarray(extra["model_source_d"]),
            )

    stage, map_values = _run_sampler(likelihood, cfg.n_live_d, cfg.n_eff_d, "stage-D", cfg)
    _print_summary("stage-D", stage)
    medians = stage.medians()
    best_params = medians  # n_1=1 fixed breaks label switching cleanly

    result_d, diag_d = _plot_pixelized_diagnostics(
        "stage-D", likelihood, best_params, stage.param_names, cfg.dpix,
        out_dir / "stage_d_model.png",
        core_center=(float(best_params["center_x_lens"]), float(best_params["center_y_lens"])),
    )
    model_lens_d = np.asarray(diag_d.lens_light_image, dtype=np.float64)
    model_source_d = np.asarray(diag_d.source_image, dtype=np.float64)
    lens_amps = np.asarray(result_d.lens_amplitudes, dtype=np.float64).tolist()
    print(f"[stage-D] Solved image-plane light amplitudes: {lens_amps}")
    if cfg.los_galaxy is not None:
        _export_los_light(
            likelihood, [best_params[n] for n in stage.param_names], lens_amps[-1],
            model_lens_d, out_dir, "d", mask=True,
        )

    save_stage(
        storage, "d", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            map_values=map_values,
            lens_amplitudes=lens_amps,
            model_lens_d=model_lens_d,
            model_source_d=model_source_d,
            objective=objective,
        ),
    )
    return stage, medians, map_values, model_lens_d, model_source_d


# ------------------------------------------------------------------ #
# Stage F : Core noise and image-position diagnostics
# ------------------------------------------------------------------ #
def _plot_core_noise_check(
    image_data,
    noise_old,
    noise_new,
    model_lens_d,
    model_source_d,
    center_xy,
    r_core,
    dpix,
    info,
    save_path: Path,
) -> None:
    ny, nx = image_data.shape
    ext = [-nx * dpix / 2.0, nx * dpix / 2.0, -ny * dpix / 2.0, ny * dpix / 2.0]
    res = image_data - model_lens_d - model_source_d
    z_before = res / noise_old
    z_after = res / noise_new
    ratio = noise_new / noise_old

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    draw_image_panel(axes[0], z_before, extent=ext, title=f"Core norm res BEFORE\nchi2_core={info['chi2_core_before']:.2f}", cmap="RdBu_r", vmin=-5, vmax=5)
    draw_image_panel(axes[1], z_after, extent=ext, title=f"Core norm res AFTER\nchi2_core={info['chi2_core_after']:.2f}", cmap="RdBu_r", vmin=-5, vmax=5)
    draw_image_panel(axes[2], ratio, extent=ext, title=f"noise_new / noise_old\nf_sys={info['f_sys']:.4f}, cap={info['n_outlier_capped']}", cmap="magma", vmin=1.0, vmax=max(1.2, float(np.max(ratio))))
    cx, cy = center_xy
    zoom = max(3.0 * r_core, 0.8)
    for ax in axes:
        ax.add_patch(Circle((cx, cy), r_core, fill=False, edgecolor="lime", lw=1.4))
        ax.set_xlim(cx - zoom, cx + zoom)
        ax.set_ylim(cy - zoom, cy + zoom)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage-F] Core noise diagnostic saved to {save_path}")


def _build_full_joint_likelihood(
    image_data, noise_map, psf_kernel, full_circle_mask, source_seed_mask,
    phys, position_likelihood, cfg, *, adapt_image=None, fixed_source_bbox=None,
):
    return PixelizedImageProbModelOperator(
        image_data=image_data,
        noise_map=noise_map,
        psf_kernel=psf_kernel,
        dpix=cfg.dpix,
        nsub=cfg.nsub_pix,
        phys_model=phys,
        mask=full_circle_mask,
        position_likelihood=position_likelihood,
        solver_type=cfg.pixel_solver_type,
        preconditioner_type=cfg.pixel_preconditioner_type,
        block_size=cfg.pixel_block_size,
        evidence_logdet=cfg.evidence_logdet,
        evidence_block_size=cfg.evidence_block_size,
        source_seed_mask=source_seed_mask,
        source_support_mask=source_seed_mask,
        adapt_image=adapt_image,
        fixed_source_bbox=fixed_source_bbox,
    )


def run_stage_f(
    image_data,
    noise_map,
    psf_kernel,
    full_circle_mask,
    stage_c: StagePosterior,
    medians_c: dict[str, float],
    medians_d: dict[str, float],
    model_lens_d: np.ndarray,
    model_source_d: np.ndarray,
    s1_package: dict,
    stage_b_meta: dict,
    source_seed_mask,
    out_dir: Path,
    cfg: PipeConfig,
    *,
    skip_done: bool = False,
):
    print("\n" + "=" * 66)
    regularization = "adaptive" if cfg.adaptive_source_reg else "uniform"
    print(f" Stage F : EPL + shear + joint Double Sersic + {regularization} source regularization")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_f.pkl"

    # 1. Core noise rescaling (Scheme 3) strictly inside r < r_in
    center_d = (float(medians_d["center_x_lens"]), float(medians_d["center_y_lens"]))
    r_core = float(stage_b_meta["r_in"])
    noise_map_f, core_info = build_core_rescaled_noise_map(
        image_data, noise_map, model_lens_d, model_source_d,
        center_xy=center_d, dpix=cfg.dpix, r_core=r_core,
        exclude_mask=full_circle_mask,
    )
    print(
        f"[stage-F] Core noise rescaling: triggered={core_info['triggered']}, "
        f"f_sys={core_info['f_sys']:.4f}, "
        f"chi2_core={core_info['chi2_core_before']:.2f} -> {core_info['chi2_core_after']:.2f}, "
        f"outliers_capped={core_info['n_outlier_capped']}"
    )
    if core_info["qa_core_warning"]:
        print("[stage-F] QA WARNING: f_sys >= 8% — inspect core lens-light residuals!")
    noise_map_f = noise_map_f.astype(np.float32)
    fits.writeto(out_dir / "stage_f_noise_map.fits", noise_map_f, overwrite=True)
    _plot_core_noise_check(
        image_data, noise_map, noise_map_f, model_lens_d, model_source_d,
        center_d, r_core, cfg.dpix, core_info, out_dir / "stage_f_core_noise.png",
    )

    # 2. Update position_likelihood for Stage F from Stage-C SIE + Stage-C source peak
    src_peak = tuple(s1_package["source_peak_xy"])
    try:
        pos_like_f = _solve_position_likelihood(
            medians_c, src_peak, threshold_arcsec=cfg.pos_thr_stage_f, tag="stage-F pos-like",
            los_galaxy=cfg.los_galaxy,
        )
    except RuntimeError as err:
        print(f"[stage-F] Stage-C peak solver fallback ({err}); reusing Stage-B positions with thr={cfg.pos_thr_stage_f}\"")
        pos_like_f = dict(stage_b_meta["position_likelihood_stage_c"])
        pos_like_f["threshold_arcsec"] = float(cfg.pos_thr_stage_f)

    gamma_lo, gamma_hi = cfg.epl_gamma_range
    gamma = ParamU(
        "gamma", 2.0,
        prior_type="uniform", prior_settings=[gamma_lo, gamma_hi], limits=[gamma_lo, gamma_hi],
    )
    gamma.to_dynamic()
    lens_sersics = _build_double_sersic_fixed(medians_d)
    if cfg.co_center:
        center = (lens_sersics[0].center_x, lens_sersics[0].center_y)
    else:
        center = (
            stage_c.gaussian("center_x_mass", model="EPL", attr="center_x", limits=[-1.0, 1.0]),
            stage_c.gaussian("center_y_mass", model="EPL", attr="center_y", limits=[-1.0, 1.0]),
        )
    epl = EPL(
        theta_E=stage_c.gaussian("theta_E", model="EPL", attr="theta_E", limits=[0.1, 5.0]),
        gamma=gamma,
        e1=stage_c.gaussian("e1_mass", model="EPL", attr="e1", limits=[-0.9, 0.9]),
        e2=stage_c.gaussian("e2_mass", model="EPL", attr="e2", limits=[-0.9, 0.9]),
        center_x=center[0],
        center_y=center[1],
    )
    shear = Shear(
        gamma1=stage_c.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_c.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    los_light = _build_los_light(cfg.los_galaxy, fixed=medians_d)
    lens_sersics += los_light
    los_mass = _build_los_mass(
        cfg.los_galaxy, light=los_light[0] if los_light else None, posterior=stage_c,
    )

    log_lam = ParamU(
        "log_lambda_reg", float(np.clip(medians_c["log_lambda_reg"], *F_LOG_LAMBDA_BOUNDS)),
        prior_type="uniform", prior_settings=F_LOG_LAMBDA_BOUNDS, limits=F_LOG_LAMBDA_BOUNDS,
    )
    log_lam.to_dynamic()
    rho = 0.0
    adapt_image = None
    upstream = None
    if cfg.adaptive_source_reg:
        rho = ParamU(
            "adaptive_reg_rho", float(np.mean(F_ADAPTIVE_RHO_BOUNDS)),
            prior_type="uniform", prior_settings=F_ADAPTIVE_RHO_BOUNDS,
            limits=F_ADAPTIVE_RHO_BOUNDS,
        )
        rho.to_dynamic()
        adapt_image = model_source_d
        upstream = {"stage_d_model_source": array_fingerprint(adapt_image)}
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        log_lambda_reg=log_lam,
        regularization_type=cfg.pixel_regularization_type,
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
        adaptive_reg_rho=rho,
    )
    phys = PhysicalModel(lens_mass=[epl, shear, *los_mass], source_light=[pix_src], lens_light=lens_sersics)
    likelihood = _build_full_joint_likelihood(
        image_data, noise_map_f, psf_kernel, full_circle_mask, source_seed_mask,
        phys, pos_like_f, cfg, adapt_image=adapt_image,
    )

    objective = _pixelized_objective(likelihood, cfg.n_live_f, cfg.n_eff_f, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "f")
        extra = payload["extra"]
        if (
            extra.get("objective") == objective
            and extra.get("core_noise_info") == core_info
            and extra.get("source_settings") == objective["source"]
        ):
            print("[stage-F] Loaded cached checkpoint.")
            return stage_from_payload(payload), extra

    stage, _map_f = _run_sampler(likelihood, cfg.n_live_f, cfg.n_eff_f, "stage-F", cfg)
    _print_summary("stage-F", stage)
    medians = stage.medians()
    edge_report = _prior_edge_diagnostics(stage, "stage-F")

    if cfg.co_center:
        medians["center_x_mass"], medians["center_y_mass"] = center_d
    result_f, diag_f = _plot_pixelized_diagnostics(
        "stage-F", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_f_model.png", core_center=center_d,
    )

    # Post-sampling QA checks
    pos_penalty = float(diag_f.position.penalty) if diag_f.position is not None else 0.0
    pos_max_sep = float(diag_f.position.max_separation) if diag_f.position is not None else 0.0
    _, _, rr = coordinate_grids(image_data.shape, cfg.dpix, center_xy=center_d)
    src_img_f = np.asarray(diag_f.source_image, dtype=np.float64)
    core_src_flux = float(np.sum(np.maximum(src_img_f[rr < 0.2], 0.0)))
    tot_src_flux = float(np.sum(np.maximum(src_img_f[~full_circle_mask], 0.0)))
    core_src_frac = core_src_flux / max(tot_src_flux, 1.0e-12)
    shallow_core_warning = bool(medians["gamma"] < 1.6 and core_src_frac > 0.02)

    print(
        f"[stage-F] QA: pos_penalty={pos_penalty:.3e} (max_sep={pos_max_sep:.4f}\"), "
        f"core_source_flux_frac={core_src_frac:.3%}, "
        f"lens_amps={np.asarray(result_f.lens_amplitudes).tolist()}"
    )
    if pos_penalty < 0.0:
        print("[stage-F] QA WARNING: position_likelihood penalty is active at median!")
    if shallow_core_warning:
        print("[stage-F] QA WARNING: shallow gamma < 1.6 with >2% source flux inside r<0.2\"!")

    summary = dict(
        medians=medians,
        log_z=float(stage.log_z),
        co_center=cfg.co_center,
        chi2=float(diag_f.chi2),
        log_lambda_prior_bounds=list(F_LOG_LAMBDA_BOUNDS),
        co_center_shift_arcsec=float(np.hypot(
            center_d[0] - medians_c["center_x_mass"],
            center_d[1] - medians_c["center_y_mass"],
        )) if cfg.co_center else None,
        position_likelihood=pos_like_f,
        source_grid_mode=objective["update"],
        source_settings=objective["source"],
        regularization_units=objective["regularization_units"],
        source_bbox=[float(bound) for bound in result_f.source_bbox],
        lens_amplitudes=np.asarray(result_f.lens_amplitudes, dtype=np.float64).tolist(),
        position_penalty=pos_penalty,
        position_max_sep=pos_max_sep,
        core_source_flux_frac=core_src_frac,
        shallow_core_warning=shallow_core_warning,
        core_noise_info=core_info,
        prior_edge_report=edge_report,
    )
    if cfg.adaptive_source_reg:
        summary["adaptive_source_regularization"] = {
            "rho_prior_bounds": list(F_ADAPTIVE_RHO_BOUNDS),
            "template": "stage_d_model_source",
            "template_fingerprint": upstream["stage_d_model_source"],
        }
    if cfg.los_galaxy is not None:
        los_amplitude = float(result_f.lens_amplitudes[-1])
        _export_los_light(
            likelihood, [medians[n] for n in stage.param_names], los_amplitude,
            np.asarray(diag_f.lens_light_image), out_dir, "f", mask=True,
        )
        summary["los_light"] = dict(
            config=asdict(cfg.los_galaxy),
            geometry={name: value for name, value in medians_d.items() if name.endswith("_los")},
            amplitude=los_amplitude,
            amplitude_parameter="flux" if cfg.los_galaxy.profile == "gaussian" else "Ie",
        )
    if los_mass:
        summary["los_mass"] = dict(
            profile="SIS",
            plane="main_lens",
            theta_E_arcsec=medians["theta_E_los"],
            center_xy_arcsec=[medians_d["center_x_los"], medians_d["center_y_los"]],
            theta_E_prior_limits_arcsec=[0.0, cfg.los_galaxy.theta_e_max],
        )
    (out_dir / "stage_f_summary.json").write_text(json.dumps(summary, indent=2))
    save_stage(
        storage, "f", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage, extra={**summary, "objective": objective},
    )
    return stage, summary


# ------------------------------------------------------------------ #
# Stages G/H: matched-evidence comparison, with H adding a subhalo
# ------------------------------------------------------------------ #
def _uniform_parameter(name, value, bounds):
    lo, hi = bounds
    if not np.isfinite([value, lo, hi]).all() or not lo < hi:
        raise ValueError(f"Invalid comparison prior for {name}: center={value}, bounds={bounds}")
    param = ParamU(
        name, float(np.clip(value, lo, hi)), prior_type="uniform",
        prior_settings=[float(lo), float(hi)], limits=[float(lo), float(hi)],
    )
    param.to_dynamic()
    return param


def build_comparison_likelihood(
    image_data, noise_map, psf_kernel, full_circle_mask, source_seed_mask,
    medians_d, summary_f, cfg, comparison, *, with_subhalo, adapt_image=None,
):
    """Build one arm from the same smooth-model reference and observation."""
    medians = summary_f["medians"]

    def shared(name, half_width, hard_limits):
        center = float(medians[name])
        width = comparison.prior_scale * half_width
        lo, hi = hard_limits
        return _uniform_parameter(name, center, (max(lo, center - width), min(hi, center + width)))

    lens_sersics = _build_double_sersic_fixed(medians_d)
    if cfg.co_center:
        center = (lens_sersics[0].center_x, lens_sersics[0].center_y)
    else:
        center = (
            shared("center_x_mass", 0.05, (-1.0, 1.0)),
            shared("center_y_mass", 0.05, (-1.0, 1.0)),
        )
    epl = EPL(
        theta_E=shared("theta_E", 0.10 * medians["theta_E"], (0.1, 5.0)),
        gamma=shared("gamma", 0.2, cfg.epl_gamma_range),
        e1=shared("e1_mass", 0.1, (-0.9, 0.9)),
        e2=shared("e2_mass", 0.1, (-0.9, 0.9)),
        center_x=center[0], center_y=center[1],
    )
    lens_mass = [epl, Shear(
        gamma1=shared("gamma1", 0.05, (-0.5, 0.5)),
        gamma2=shared("gamma2", 0.05, (-0.5, 0.5)),
    )]
    los_light = _build_los_light(cfg.los_galaxy, fixed=medians_d)
    if cfg.los_galaxy is not None and cfg.los_galaxy.theta_e_max is not None:
        lens_mass.append(SIS(
            theta_E=shared("theta_E_los", 0.05, (0.0, cfg.los_galaxy.theta_e_max)),
            center_x=los_light[0].center_x, center_y=los_light[0].center_y,
        ))
    if with_subhalo:
        half = comparison.position_half_width
        lens_mass.append(PseudoJaffeSubhalo(
            b_sub=_uniform_parameter("b_sub", 0.5 * comparison.b_sub_max, (0.0, comparison.b_sub_max)),
            theta_E_host=epl.theta_E,
            center_x=_uniform_parameter("center_x_subhalo", 0.0, (-half, half)),
            center_y=_uniform_parameter("center_y_subhalo", 0.0, (-half, half)),
        ))

    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        log_lambda_reg=shared("log_lambda_reg", 0.5 * np.log(10.0), F_LOG_LAMBDA_BOUNDS),
        regularization_type=cfg.pixel_regularization_type,
        interpolation=cfg.source_interpolation,
        adaptive_reg_rho=(
            shared("adaptive_reg_rho", 5.0, F_ADAPTIVE_RHO_BOUNDS)
            if cfg.adaptive_source_reg else 0.0
        ),
    )
    if summary_f.get("source_settings") != pix_src.source_settings:
        raise ValueError("Missing or incompatible stage F source settings. Refit stage F.")
    xmin, xmax, ymin, ymax = summary_f["source_bbox"]
    pad = comparison.source_padding
    phys = PhysicalModel(lens_mass=lens_mass, source_light=[pix_src], lens_light=lens_sersics + los_light)
    return _build_full_joint_likelihood(
        image_data, noise_map, psf_kernel, full_circle_mask, source_seed_mask,
        phys, summary_f["position_likelihood"], cfg,
        adapt_image=adapt_image, fixed_source_bbox=(xmin - pad, xmax + pad, ymin - pad, ymax + pad),
    )


def _require_matched_comparison(null, candidate):
    """Compare actual observation/model provenance, allowing only the added halo."""
    def shared(objective):
        result = {k: v for k, v in objective.items() if k not in {"fingerprint", "priors", "lens_mass"}}
        result["priors"] = {
            p["name"]: p for p in objective["priors"] if p["name"] not in SUBHALO_PARAMETER_NAMES
        }
        result["lens_mass"] = [c for c in objective["lens_mass"] if c["profile"] != "PseudoJaffeSubhalo"]
        return result

    def added(objective):
        return (
            {p["name"] for p in objective["priors"]} & SUBHALO_PARAMETER_NAMES,
            sum(c["profile"] == "PseudoJaffeSubhalo" for c in objective["lens_mass"]),
        )

    if added(null) != (set(), 0) or added(candidate) != (SUBHALO_PARAMETER_NAMES, 1):
        raise ValueError("Comparison must have exactly one Pseudo-Jaffe subhalo in H only.")
    left, right = shared(null), shared(candidate)
    mismatches = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
    if mismatches:
        raise ValueError(f"G/H comparison has different shared settings: {', '.join(mismatches)}")


def _run_comparison_arm(tag, likelihood, objective, cfg, comparison, out_dir, *, skip_done):
    storage = _storage(out_dir, cfg.source_interpolation)
    if skip_done and (out_dir / f"stage_{tag}.pkl").exists():
        payload = load_stage(storage, tag)
        if payload["extra"]["objective"] == objective:
            print(f"[stage-{tag.upper()}] Loaded cached checkpoint.")
            return stage_from_payload(payload), payload["extra"]

    label = f"stage-{tag.upper()}"
    stage, best = _run_sampler(likelihood, comparison.n_live, comparison.n_eff, label, cfg)
    if stage.log_z is None or not np.isfinite(stage.log_z):
        raise RuntimeError(f"{label} did not return finite evidence.")
    _print_summary(label, stage)
    theta = jnp.asarray([best[name] for name in stage.param_names])
    # The best draw is more informative than componentwise medians for a multimodal search.
    result, diagnostics = _plot_pixelized_diagnostics(
        label, likelihood, best, stage.param_names, cfg.dpix, out_dir / f"stage_{tag}_model.png",
    )
    with ck.ActiveContext(likelihood):
        likelihood.fill_params(theta)
        xs, ys = (np.asarray(v) for v in likelihood.sim_obj.ray_trace_seed())
    xmin, xmax, ymin, ymax = (float(v) for v in result.source_bbox)
    outside = (xs < xmin) | (xs > xmax) | (ys < ymin) | (ys > ymax)
    extra = dict(
        objective=objective,
        best_sample=best,
        quantiles={k: v.tolist() for k, v in posterior_quantiles(stage).items()},
        prior_edges=_prior_edge_diagnostics(stage, label),
        best_sample_chi2=float(diagnostics.chi2),
        best_sample_seed_rays_outside_box_fraction=float(outside.mean()),
        effective_posterior_samples=float(1.0 / np.sum(stage.weights**2)),
    )
    save_stage(storage, tag, stage.samples, stage.weights, stage.param_names, stage.log_z,
               extra=extra, stage=stage)
    return stage, extra


def _plot_subhalo_posterior(stage, best, comparison, path):
    x, y, strength = (
        stage.samples[:, stage.param_names.index(name)]
        for name in ("center_x_subhalo", "center_y_subhalo", "b_sub")
    )
    half = comparison.position_half_width
    fig, (ax_pos, ax_b) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    bin_weights = ax_pos.hist2d(
        x, y, bins=50, range=[[-half, half]] * 2, weights=stage.weights, cmap="magma",
    )[-1]
    ax_pos.scatter(best["center_x_subhalo"], best["center_y_subhalo"], marker="+",
                   color="cyan", label="Best sample")
    ax_pos.set(xlabel="x (arcsec)", ylabel="y (arcsec)", aspect="equal", title="Subhalo position")
    ax_pos.legend(loc="upper right")
    fig.colorbar(bin_weights, ax=ax_pos, label="Posterior mass per bin")
    ax_b.hist(strength, bins=40, range=(0.0, comparison.b_sub_max),
              weights=stage.weights, color="tab:blue")
    ax_b.axvline(best["b_sub"], color="black", ls="--")
    ax_b.set(xlabel="b_sub (arcsec)", ylabel="Posterior mass per bin", title="Subhalo strength")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_comparison(
    image_data, noise_map, psf_kernel, full_circle_mask, source_seed_mask,
    medians_d, summary_f, cfg, comparison, out_dir, *,
    adapt_image=None, stop_after="h", skip_done=False,
):
    models = {
        tag: build_comparison_likelihood(
            image_data, noise_map, psf_kernel, full_circle_mask, source_seed_mask,
            medians_d, summary_f, cfg, comparison, with_subhalo=(tag == "h"), adapt_image=adapt_image,
        )
        for tag in ("g", "h")
    }
    upstream = None if adapt_image is None else {"adapt_image": array_fingerprint(adapt_image)}
    objectives = {
        tag: _pixelized_objective(model, comparison.n_live, comparison.n_eff, cfg, upstream=upstream)
        for tag, model in models.items()
    }
    _require_matched_comparison(objectives["g"], objectives["h"])

    smooth, details_g = _run_comparison_arm(
        "g", models["g"], objectives["g"], cfg, comparison, out_dir, skip_done=skip_done,
    )
    if stop_after == "g":
        return None
    subhalo, details_h = _run_comparison_arm(
        "h", models["h"], objectives["h"], cfg, comparison, out_dir, skip_done=skip_done,
    )
    shared_edge_parameters = sorted({
        name for details in (details_g, details_h) for name, edge in details["prior_edges"].items()
        if edge["flagged"] and name not in SUBHALO_PARAMETER_NAMES
    })
    summary = dict(
        interpretation="Conditional evidence difference: comparison priors and geometry were set using these data.",
        settings=asdict(comparison),
        log_z_f_reference_only=float(summary_f["log_z"]),
        log_z_g=float(smooth.log_z),
        log_z_h=float(subhalo.log_z),
        delta_log_z=float(subhalo.log_z - smooth.log_z),
        search_area_arcsec2=float((2.0 * comparison.position_half_width) ** 2),
        shared_prior_edges=shared_edge_parameters,
        g=details_g,
        h=details_h,
    )
    (out_dir / "subhalo_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    _plot_subhalo_posterior(subhalo, details_h["best_sample"], comparison, out_dir / "subhalo_posterior.png")
    print(f"[G/H] logZ(H) - logZ(G) = {summary['delta_log_z']:+.3f} (conditional comparison)")
    for name in sorted(SUBHALO_PARAMETER_NAMES):
        print(f"[G/H] {name}: weighted 16/50/84 percentiles = {details_h['quantiles'][name]}")
    if shared_edge_parameters:
        print(f"[G/H] Inspect shared prior edges and refit both arms if widening: {shared_edge_parameters}")
    return summary


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Euclid VIS-like smooth lens modeling and subhalo search")
    p.add_argument("--data-dir", type=Path, required=True,
                   help="Directory with data.fits, noise_map.fits, psf.fits and optional contamination_mask.fits")
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "output",
                   help="Output directory (default: output/ next to the script)")
    p.add_argument("--dpix", type=float, default=0.1, help="Pixel scale in arcsec (Euclid VIS = 0.1)")
    p.add_argument("--nsrc", type=int, default=60, help="Pixelized source grid side length n (n x n)")
    p.add_argument("--nsub", type=int, default=4, help="Subpixel oversampling factor")
    p.add_argument("--r-out", type=float, default=None,
                   help="Override Stage A/B outer radius in arcsec (default: 2.0)")
    p.add_argument("--r-in", type=float, default=None,
                   help="Override Stage B inner radius in arcsec (default: clip(0.35 * theta_E, 0.15, 0.30))")
    p.add_argument("--seed-r-in", type=float, help="Override the source seed annulus inner radius in arcsec")
    p.add_argument("--seed-r-out", type=float, help="Override the source seed annulus outer radius in arcsec")
    p.add_argument("--pixel-solver", choices=("pcg", "pnpg", "schur_apg"), default="pcg",
                   help="Pixelized-stage linear solver (default: pcg)")
    p.add_argument("--pixel-preconditioner", choices=("gmg", "block"), default="gmg",
                   help="Pixelized-stage source preconditioner (default: gmg)")
    p.add_argument("--pixel-block-size", type=int, default=10,
                   help="Block width used by the block preconditioner and block evidence (default: 10)")
    p.add_argument("--evidence-logdet", choices=("block", "overlap"), default="block",
                   help="Pixelized-stage evidence log-determinant method (default: block)")
    p.add_argument("--evidence-block-size", type=int, default=10,
                   help="Evidence tile width for overlap only (default: 10)")
    p.add_argument("--adaptive-source-reg", action="store_true",
                   help="Use the Stage D source arc for Stage F adaptive regularization and sample rho in [0, 20]")
    p.add_argument(
        "--source-interpolation",
        choices=("bilinear", "cubic_hermite"),
        default=None,
        help="Pixelized source interpolation for a fresh run (default: bilinear) or explicit resume check",
    )
    positions = p.add_mutually_exclusive_group()
    positions.add_argument("--position-file", type=Path,
                           help="Stage A predicted-image-family JSON (default: <data-dir>/stage_a_predicted_image_family.json)")
    positions.add_argument("--stage-a-position", action="append", nargs=2, type=float, metavar=("X", "Y"),
                           help="Stage A image-plane position in arcsec; repeat for at least two images")
    p.add_argument("--stage-a-position-threshold", type=float, default=0.25,
                   help="Maximum source-plane separation in arcsec without penalty (default: 0.25)")
    p.add_argument("--stage-a-position-min-log-like", type=float, default=-1.0e10,
                   help="Stage A position penalty amplitude (default: -1e10)")
    p.add_argument("--stage-f-position-threshold", type=float, default=PipeConfig.pos_thr_stage_f,
                   help="Stage F source-plane position separation threshold in arcsec (default: 0.25)")
    p.add_argument("--co-center", action="store_true",
                   help="Share the mass and light center in A and fix the final mass center to the Stage D light center")
    p.add_argument("--free-n2", action="store_true", help="Free the inner Sersic index n_2 in [0.5, 5.0] in Stage D")
    p.add_argument("--los-center", type=float, nargs=2, metavar=("X", "Y"),
                   help="Enable LOS light at this prior center in centered image-plane arcsec")
    p.add_argument("--los-profile", choices=("gaussian", "sersic"), default="gaussian",
                   help="LOS profile (default: gaussian; sersic uses n=1)")
    p.add_argument("--los-center-sigma", type=float, default=0.1,
                   help="Per-axis Gaussian centroid prior width in arcsec (default: 0.1)")
    p.add_argument("--los-center-half-width", type=float, default=0.3,
                   help="Per-axis centroid truncation half-width in arcsec (default: 0.3)")
    p.add_argument("--los-size-range", nargs=2, type=float, metavar=("MIN", "MAX"),
                   default=(0.02, 0.5), help="Log-uniform intrinsic size bounds in arcsec")
    p.add_argument("--los-elliptical", action="store_true", help="Fit LOS ellipticity")
    p.add_argument("--skip-done", action="store_true", help="Reuse completed stage checkpoints in --out-dir")
    p.add_argument("--stop-after", choices=STAGE_ORDER, default="h", help="Stop after the named stage (e.g. 'b' for QA review)")
    p.add_argument("--comparison-prior-scale", type=float, default=ComparisonConfig.prior_scale,
                   help="Scale all shared G/H prior half-widths before clipping to physical bounds")
    p.add_argument("--comparison-source-padding", type=float, default=ComparisonConfig.source_padding,
                   help="Padding in arcsec per side for the shared fixed G/H source box")
    p.add_argument("--search-half-width", type=float, default=ComparisonConfig.position_half_width,
                   help="Half-width in arcsec of the blind image-plane square")
    p.add_argument("--b-sub-max", type=float, default=ComparisonConfig.b_sub_max,
                   help="Upper bound in arcsec of the uniform subhalo-strength prior")
    p.add_argument("--comparison-n-live", type=int, default=ComparisonConfig.n_live,
                   help="Number of live points per G/H arm")
    p.add_argument("--comparison-n-eff", type=int, default=ComparisonConfig.n_eff,
                   help="Target effective samples per G/H arm")
    p.add_argument("--los-mass", action="store_true", help="Add a SIS for the LOS galaxy in the main lens plane")
    p.add_argument("--los-theta-e-max", type=float, help="SIS Einstein-radius prior upper bound in arcsec (default: 0.3)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not np.isfinite(args.dpix) or args.dpix <= 0 or args.nsrc < 2 or args.nsub < 1:
        raise SystemExit("Require positive finite dpix, nsub >= 1 and nsrc >= 2.")
    comparison = ComparisonConfig(
        prior_scale=args.comparison_prior_scale, source_padding=args.comparison_source_padding,
        position_half_width=args.search_half_width, b_sub_max=args.b_sub_max,
        n_live=args.comparison_n_live, n_eff=args.comparison_n_eff,
    )
    if any(not np.isfinite(v) or v <= 0 for v in asdict(comparison).values()):
        raise SystemExit("G/H comparison settings must be finite and positive.")
    if args.los_mass and args.los_center is None:
        raise SystemExit("--los-mass requires --los-center X Y.")
    if args.los_theta_e_max is not None and (
        not args.los_mass or not np.isfinite(args.los_theta_e_max) or args.los_theta_e_max <= 0
    ):
        raise SystemExit("--los-theta-e-max requires --los-mass and a finite, positive value.")
    los_galaxy = None
    if args.los_center is not None:
        if (
            not np.isfinite([*args.los_center, args.los_center_sigma,
                             args.los_center_half_width, *args.los_size_range]).all()
            or min(args.los_center_sigma, args.los_center_half_width) <= 0
            or not 0 < args.los_size_range[0] < args.los_size_range[1]
        ):
            raise SystemExit("LOS center and prior bounds must be finite, with positive widths and 0 < MIN < MAX.")
        los_galaxy = LosGalaxyConfig(
            center=tuple(args.los_center), profile=args.los_profile,
            center_sigma=args.los_center_sigma, center_half_width=args.los_center_half_width,
            size_range=tuple(args.los_size_range), elliptical=args.los_elliptical,
            theta_e_max=(args.los_theta_e_max or 0.3) if args.los_mass else None,
        )
    elif (args.los_profile != "gaussian" or args.los_elliptical
          or args.los_center_sigma != 0.1 or args.los_center_half_width != 0.3
          or tuple(args.los_size_range) != (0.02, 0.5)):
        raise SystemExit("LOS light options require --los-center X Y.")
    if args.pixel_block_size < 1 or args.evidence_block_size < 1:
        raise SystemExit("Block widths must be positive integers.")
    seed_radii = None
    if args.seed_r_in is not None or args.seed_r_out is not None:
        if (
            args.seed_r_in is None or args.seed_r_out is None
            or not np.isfinite([args.seed_r_in, args.seed_r_out]).all()
            or not 0 <= args.seed_r_in < args.seed_r_out
        ):
            raise SystemExit("--seed-r-in and --seed-r-out require finite radii with 0 <= inner < outer.")
        seed_radii = (args.seed_r_in, args.seed_r_out)
    if not np.isfinite(args.stage_f_position_threshold) or args.stage_f_position_threshold <= 0:
        raise SystemExit("--stage-f-position-threshold must be finite and positive.")
    out_dir = args.out_dir
    source_interpolation = resolve_stage_source_interpolation(
        out_dir,
        ("a", "c", "d", "f", "g", "h"),
        requested=args.source_interpolation,
        resume=args.skip_done,
    )
    cfg = PipeConfig(
        dpix=args.dpix,
        nsub=args.nsub,
        nsub_pix=args.nsub,
        nsrc=args.nsrc,
        r_in_override=args.r_in,
        r_out_override=args.r_out,
        seed_radii=seed_radii,
        pos_thr_stage_f=args.stage_f_position_threshold,
        source_interpolation=source_interpolation,
        pixel_solver_type=args.pixel_solver,
        pixel_preconditioner_type=args.pixel_preconditioner,
        pixel_block_size=args.pixel_block_size,
        evidence_logdet=args.evidence_logdet,
        evidence_block_size=args.evidence_block_size,
        free_n2=args.free_n2,
        co_center=args.co_center,
        los_galaxy=los_galaxy,
        adaptive_source_reg=args.adaptive_source_reg,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    los_config_path = out_dir / "los_light_config.json"
    # Preserve the original sidecar format for light-only runs.
    requested_los = json.dumps(
        {key: value for key, value in asdict(los_galaxy).items() if value is not None},
        sort_keys=True, indent=2,
    ) if los_galaxy is not None else None
    stored_los = los_config_path.read_text() if los_config_path.exists() else None
    if requested_los != stored_los and (
        stored_los is not None or any(out_dir.glob("stage_*"))
    ):
        raise SystemExit("The output directory contains a different LOS configuration. Use a new --out-dir.")
    if requested_los is not None and stored_los is None:
        los_config_path.write_text(requested_los)
    data_dir = args.data_dir
    image_data, noise_map, psf_kernel, external_mask = load_dataset_inputs(data_dir, cfg.dpix)

    position_likelihood_a = None
    if args.stage_a_position is not None:
        position_likelihood_a = _normalize_stage_a_position_likelihood({
            "positions": args.stage_a_position,
            "threshold_arcsec": args.stage_a_position_threshold,
            "min_log_like": args.stage_a_position_min_log_like,
        })
    else:
        position_path = args.position_file if args.position_file is not None else (
            data_dir / "stage_a_predicted_image_family.json"
        )
        position_likelihood_a = load_stage_a_position_likelihood(
            position_path, image_shape=image_data.shape, dpix=cfg.dpix,
            threshold_arcsec=args.stage_a_position_threshold,
            min_log_like=args.stage_a_position_min_log_like,
        )

    t_start = time.time()
    stage_a, medians_a, _map_a, lens_light_a, source_light_a = run_stage_a(
        image_data, noise_map, psf_kernel, external_mask, out_dir, cfg,
        position_likelihood=position_likelihood_a, skip_done=args.skip_done,
    )
    if args.stop_after == "a":
        return

    stage_b_meta = run_stage_b(
        image_data, noise_map, lens_light_a, medians_a, external_mask, out_dir, cfg,
        psf_kernel=psf_kernel, stage_a=stage_a, source_light_model=source_light_a,
        skip_done=args.skip_done,
    )
    if args.stop_after == "b":
        return

    lens_center_a = tuple(stage_b_meta["lens_center_a"])
    annular_mask = make_annular_mask(
        image_data.shape, cfg.dpix, stage_b_meta["r_in"], stage_b_meta["r_out"],
        center_xy=lens_center_a, external_mask=external_mask,
    )
    full_circle_mask = make_circular_mask(
        image_data.shape, cfg.dpix, stage_b_meta["r_out"],
        center_xy=lens_center_a, external_mask=external_mask,
    )
    lens_sub_a = np.asarray(image_data, dtype=np.float32) - np.asarray(lens_light_a, dtype=np.float32)

    with fits.open(out_dir / "stage_b_source_seed_mask.fits") as hdul:
        source_seed_mask = np.asarray(hdul[0].data, dtype=bool) | annular_mask
    stage_c, medians_c, s1_package = run_stage_c(
        lens_sub_a, noise_map, psf_kernel, annular_mask, stage_a, stage_b_meta,
        source_seed_mask, out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "c":
        return

    _stage_d, medians_d, _map_d, model_lens_d, model_source_d = run_stage_d(
        image_data, noise_map, psf_kernel, full_circle_mask, medians_a, medians_c, source_seed_mask,
        out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "d":
        return

    _, summary_f = run_stage_f(
        image_data, noise_map, psf_kernel, full_circle_mask, stage_c, medians_c, medians_d,
        model_lens_d, model_source_d, s1_package, stage_b_meta, source_seed_mask,
        out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after in ("g", "h"):
        # Stage F always exports the exact noise map it used, including on resume.
        noise_map_f = fits.getdata(out_dir / "stage_f_noise_map.fits").astype(np.float32)
        run_comparison(
            image_data, noise_map_f, psf_kernel, full_circle_mask, source_seed_mask,
            medians_d, summary_f, cfg, comparison, out_dir,
            adapt_image=model_source_d if cfg.adaptive_source_reg else None,
            stop_after=args.stop_after, skip_done=args.skip_done,
        )

    print("\n" + "=" * 66)
    print(f" Pipeline complete in {time.time() - t_start:.1f} s")
    print("=" * 66)


if __name__ == "__main__":
    main()
