"""Non-parametric L-BFGS potential correction from J0946 Refine-Mass outputs.

Replays the completed Refine-Mass stage from ``slam_pipe.py`` at its posterior
medians to obtain the exact 2-MGE foreground subtraction, core-rescaled noise
map, frozen MixCDF source grid, and adaptive source regularization scale.
Restricts the observation domain to the arc mask, initializes the source with an
unconstrained cubic Hermite linear inversion on the lens-subtracted arc image,
and jointly reconstructs the signed source and local lens-potential perturbation
using ``LBFGSPotentialCorrection``.

By default, selects ``(lambda_s, lambda_4, lambda_0)`` with SciPy differential
evolution maximizing the local Gauss-Newton log evidence (Float64 dense
backend). On the default GPU problem the full dense solve uses JAX.
Use ``--dense-solver scipy`` for the original data-space L-BFGS-B path.
Supports ``--fixed-strengths`` for single-point fits, ``--dtype
float32`` and ``--backend operator`` for comparisons, and ``--plot-only`` to
regenerate diagnostics from a completed output directory.
"""

from __future__ import annotations

# ruff: noqa: E402

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path and (REPO_ROOT / "TinyLensGpu").is_dir():
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CASKADE_BACKEND", "jax")

from astropy import constants as const
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy
from scipy.optimize import differential_evolution

from TinyLensGpu.ForwardSimulation import PotentialCorrectionRenderer, SimulatorConfig
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import (
    LBFGSPotentialCorrection,
    PixelizedImageProbModel,
    PotentialCorrectionStrengths,
)
from TinyLensGpu.ObservationModel.LensImage._potential_correction_common import (
    _dense_response_columns,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.ObservationModel.LensImage.potential_correction_lbfgs import (
    DEFAULT_GN_STATIONARITY_TOL,
)
from TinyLensGpu.PhysicalModel import (
    EPL,
    PhysicalModel,
    PixelizedSourceModel,
    Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import GaussianEllipse
from TinyLensGpu.example_support import (
    require_valid_reconstruction,
    resolve_source_interpolation,
)
from TinyLensGpu.example_support.mge import dense_mge_inputs, pixelized_mge_precision
from TinyLensGpu.utils import generate_radial_basis_knots
from TinyLensGpu.utils.lensing import MixtureCDFConfig
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds


STRENGTH_ORDER = ("lambda_s", "lambda_4", "lambda_0")
RESULT_ARRAYS = (
    "source_values",
    "source_x_axis",
    "source_y_axis",
    "potential_values",
    "deflection_x",
    "deflection_y",
    "convergence",
    "derivative_valid",
    "potential_window_coverage",
    "linear_model_image",
    "nonlinear_model_image",
    "linear_image_active",
    "nonlinear_image_active",
    "linear_residual",
    "nonlinear_residual",
    "linear_normalized_residual",
    "nonlinear_normalized_residual",
    "data_active",
    "noise_active",
)

# Vegetti et al. (2010), MNRAS 408, 1969 defaults for SDSS J0946+1006
DEFAULT_H0 = 73.0
DEFAULT_OMEGA_M = 0.25
DEFAULT_Z_LENS = 0.222
DEFAULT_Z_SOURCE = 0.609


# ------------------------------------------------------------------ #
# JSON / serialization helpers
# ------------------------------------------------------------------ #
def json_safe(value: Any) -> Any:
    """Convert numerical metadata to strict JSON, mapping nonfinite floats to null."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.ndarray, jax.Array)):
        return json_safe(np.asarray(value).tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_safe(record), indent=2, allow_nan=False) + "\n")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ #
# Cosmology and perturber physical diagnostics
# ------------------------------------------------------------------ #
def compute_lensing_scales(
    *,
    H0: float = DEFAULT_H0,
    omega_m: float = DEFAULT_OMEGA_M,
    z_lens: float = DEFAULT_Z_LENS,
    z_source: float = DEFAULT_Z_SOURCE,
) -> dict[str, float]:
    """Compute angular diameter distances, kpc/arcsec, and Sigma_crit."""
    if z_source <= z_lens:
        raise ValueError(
            f"Require z_source > z_lens, got z_lens={z_lens}, z_source={z_source}"
        )
    cosmology = FlatLambdaCDM(H0=H0 * u.km / u.s / u.Mpc, Om0=omega_m, Tcmb0=0 * u.K)
    d_l = cosmology.angular_diameter_distance(z_lens)
    d_s = cosmology.angular_diameter_distance(z_source)
    d_ls = cosmology.angular_diameter_distance_z1z2(z_lens, z_source)
    sigma_crit = (
        const.c**2 / (4.0 * np.pi * const.G) * d_s / (d_l * d_ls)
    ).to_value(u.Msun / u.kpc**2)
    kpc_per_arcsec = d_l.to_value(u.kpc) * u.arcsec.to(u.rad)
    return {
        "H0_km_s_Mpc": float(H0),
        "omega_m": float(omega_m),
        "omega_lambda": float(1.0 - omega_m),
        "z_lens": float(z_lens),
        "z_source": float(z_source),
        "D_l_Mpc": float(d_l.to_value(u.Mpc)),
        "D_s_Mpc": float(d_s.to_value(u.Mpc)),
        "D_ls_Mpc": float(d_ls.to_value(u.Mpc)),
        "kpc_per_arcsec": float(kpc_per_arcsec),
        "sigma_crit_msun_kpc2": float(sigma_crit),
    }


def _load_parametric_reference(out_dir: Path) -> dict[str, Any] | None:
    """Optionally load Stage 8 Perturber-Search position for visual/metric comparison."""
    comp_path = out_dir / "perturber_comparison.json"
    if not comp_path.is_file():
        return None
    try:
        payload = json.loads(comp_path.read_text())
        search = payload.get("perturber_search") or {}
        med = search.get("medians") or {}
        best = search.get("best_sample") or {}
        if "center_x_subhalo" not in med or "center_y_subhalo" not in med:
            return None
        return {
            "source_file": str(comp_path),
            "median_xy_arcsec": [
                float(med["center_x_subhalo"]),
                float(med["center_y_subhalo"]),
            ],
            "best_xy_arcsec": (
                [float(best["center_x_subhalo"]), float(best["center_y_subhalo"])]
                if "center_x_subhalo" in best and "center_y_subhalo" in best
                else None
            ),
            "median_b_sub_arcsec": (
                float(med["b_sub"]) if "b_sub" in med else None
            ),
            "delta_log_z": (
                float(payload["delta_log_z"])
                if payload.get("delta_log_z") is not None
                else None
            ),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def analyze_perturber_properties(
    *,
    convergence: np.ndarray,
    derivative_valid: np.ndarray,
    potential_x: np.ndarray,
    potential_y: np.ndarray,
    potential_spacing: float,
    macro_center_xy: tuple[float, float],
    lensing_scales: dict[str, float],
    apertures_arcsec: tuple[float, ...],
    apertures_kpc: tuple[float, ...],
    parametric_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract non-parametric perturber location and aperture masses from delta_kappa."""
    valid = np.asarray(derivative_valid, dtype=bool)
    kappa = np.asarray(convergence, dtype=np.float64)
    px = np.asarray(potential_x, dtype=np.float64)
    py = np.asarray(potential_y, dtype=np.float64)
    valid_idx = np.flatnonzero(valid & np.isfinite(kappa))
    if valid_idx.size == 0:
        raise RuntimeError("No finite valid core convergence nodes to analyze")

    k_valid = kappa[valid_idx]
    x_valid = px[valid_idx]
    y_valid = py[valid_idx]

    peak_local = int(np.argmax(k_valid))
    trough_local = int(np.argmin(k_valid))
    peak_x = float(x_valid[peak_local])
    peak_y = float(y_valid[peak_local])
    peak_kappa = float(k_valid[peak_local])

    # Positive-kappa centroid in a local 0.3" neighborhood of the discrete peak
    centroid_radius = max(0.3, 2.5 * float(potential_spacing))
    r_from_peak = np.hypot(x_valid - peak_x, y_valid - peak_y)
    local_pos = (r_from_peak <= centroid_radius) & (k_valid > 0.0)
    if np.any(local_pos):
        w = k_valid[local_pos]
        centroid_x = float(np.sum(w * x_valid[local_pos]) / np.sum(w))
        centroid_y = float(np.sum(w * y_valid[local_pos]) / np.sum(w))
    else:
        centroid_x, centroid_y = peak_x, peak_y

    kpc_per_arcsec = lensing_scales["kpc_per_arcsec"]
    sigma_crit = lensing_scales["sigma_crit_msun_kpc2"]
    cell_area_arcsec2 = float(potential_spacing) ** 2
    cell_area_kpc2 = cell_area_arcsec2 * (kpc_per_arcsec**2)

    cx_macro, cy_macro = float(macro_center_xy[0]), float(macro_center_xy[1])
    r_peak_host_arcsec = float(np.hypot(peak_x - cx_macro, peak_y - cy_macro))
    r_centroid_host_arcsec = float(np.hypot(centroid_x - cx_macro, centroid_y - cy_macro))

    def _aperture_summary(radius_arcsec: float, center_x: float, center_y: float) -> dict[str, Any]:
        dist = np.hypot(x_valid - center_x, y_valid - center_y)
        sel = dist <= float(radius_arcsec)
        vals = k_valid[sel]
        signed_sum = float(np.sum(vals))
        positive_sum = float(np.sum(np.maximum(vals, 0.0)))
        return {
            "radius_arcsec": float(radius_arcsec),
            "radius_kpc": float(radius_arcsec * kpc_per_arcsec),
            "n_valid_cells": int(np.count_nonzero(sel)),
            "effective_area_arcsec2": float(np.count_nonzero(sel) * cell_area_arcsec2),
            "mass_2d_signed_msun": float(sigma_crit * cell_area_kpc2 * signed_sum),
            "mass_2d_positive_msun": float(sigma_crit * cell_area_kpc2 * positive_sum),
            "mean_delta_kappa": float(np.mean(vals)) if vals.size else None,
        }

    apertures_by_arcsec = {
        f"{r:g}_arcsec": _aperture_summary(r, peak_x, peak_y)
        for r in apertures_arcsec
    }
    apertures_by_kpc = {
        f"{rk:g}_kpc": _aperture_summary(rk / kpc_per_arcsec, peak_x, peak_y)
        for rk in apertures_kpc
    }

    summary: dict[str, Any] = {
        "cosmology_and_scales": lensing_scales,
        "potential_spacing_arcsec": float(potential_spacing),
        "cell_area_kpc2": float(cell_area_kpc2),
        "n_valid_core_nodes": int(valid_idx.size),
        "delta_kappa_peak": peak_kappa,
        "delta_kappa_peak_xy_arcsec": [peak_x, peak_y],
        "delta_kappa_local_centroid_xy_arcsec": [centroid_x, centroid_y],
        "delta_kappa_local_centroid_radius_arcsec": float(centroid_radius),
        "delta_kappa_min": float(k_valid[trough_local]),
        "delta_kappa_min_xy_arcsec": [
            float(x_valid[trough_local]),
            float(y_valid[trough_local]),
        ],
        "delta_kappa_rms": float(np.sqrt(np.mean(k_valid**2))),
        "host_center_xy_arcsec": [cx_macro, cy_macro],
        "projected_offset_from_host_peak_arcsec": r_peak_host_arcsec,
        "projected_offset_from_host_peak_kpc": float(r_peak_host_arcsec * kpc_per_arcsec),
        "projected_offset_from_host_centroid_arcsec": r_centroid_host_arcsec,
        "projected_offset_from_host_centroid_kpc": float(
            r_centroid_host_arcsec * kpc_per_arcsec
        ),
        "aperture_mass_around_peak_arcsec": apertures_by_arcsec,
        "aperture_mass_around_peak_kpc": apertures_by_kpc,
        "interpretation_note": (
            "Non-parametric aperture masses integrate cell-averaged delta_kappa over "
            "valid core nodes on a fixed macro model. Regularization smoothing "
            "typically suppresses peak amplitude and broad/affine potential modes "
            "remain partially degenerate with the fixed macro lens; treat these as "
            "conditional reconstruction diagnostics rather than calibrated mass intervals."
        ),
    }

    if parametric_reference is not None:
        px_ref, py_ref = parametric_reference["median_xy_arcsec"]
        sep_peak = float(np.hypot(peak_x - px_ref, peak_y - py_ref))
        sep_centroid = float(np.hypot(centroid_x - px_ref, centroid_y - py_ref))
        summary["parametric_comparison"] = {
            **parametric_reference,
            "peak_separation_arcsec": sep_peak,
            "peak_separation_kpc": float(sep_peak * kpc_per_arcsec),
            "centroid_separation_arcsec": sep_centroid,
            "centroid_separation_kpc": float(sep_centroid * kpc_per_arcsec),
            "aperture_mass_at_parametric_position_arcsec": {
                f"{r:g}_arcsec": _aperture_summary(r, px_ref, py_ref)
                for r in apertures_arcsec
            },
        }

    return summary


# ------------------------------------------------------------------ #
# Refine-Mass replay & unconstrained cubic Hermite initialization
# ------------------------------------------------------------------ #
def _load_raw_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image = np.asarray(fits.getdata(data_dir / "image.fits"), dtype=np.float64)
    noise = np.asarray(fits.getdata(data_dir / "noise.fits"), dtype=np.float64)
    psf_raw = np.asarray(fits.getdata(data_dir / "psf.fits"), dtype=np.float64)
    psf_clipped = np.clip(psf_raw, 0.0, None)
    psf_norm = psf_clipped / float(np.sum(psf_clipped))
    contam = np.asarray(fits.getdata(data_dir / "contaminant_mask.fits"), dtype=bool)
    return image, noise, psf_norm, contam


def _make_circular_mask(image_shape: tuple[int, int], dpix: float, r_out: float) -> np.ndarray:
    ny, nx = image_shape
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return np.hypot(xx, yy) > float(r_out)


def _build_fixed_double_mge(
    lens_ml: dict[str, float],
    *,
    dpix: float,
    r_out: float,
    n_gaussians_lens: int,
) -> list[GaussianEllipse]:
    sigma_min_lens = max(0.25 * dpix, 0.02)
    sigma_list = generate_radial_basis_knots(
        dpix=dpix,
        n_sigmas=n_gaussians_lens,
        log_rmin=np.log10(sigma_min_lens),
        log_rmax=np.log10(r_out),
        mode="mge",
    )
    gaussians: list[GaussianEllipse] = []
    for gid in (1, 2):
        cx = ParamU(f"center_x_lens_{gid}", float(lens_ml[f"center_x_lens_{gid}"]))
        cy = ParamU(f"center_y_lens_{gid}", float(lens_ml[f"center_y_lens_{gid}"]))
        e1 = ParamU(f"e1_lens_{gid}", float(lens_ml[f"e1_lens_{gid}"]))
        e2 = ParamU(f"e2_lens_{gid}", float(lens_ml[f"e2_lens_{gid}"]))
        for p in (cx, cy, e1, e2):
            p.to_static()
        for i, sigma in enumerate(sigma_list):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_lens_{gid}_{i}", float(sigma)),
                center_x=cx,
                center_y=cy,
                e1=e1,
                e2=e2,
                flux=ParamU(f"flux_lens_{gid}_{i}", 1.0),
            )
            g.sigma.to_static(float(sigma))
            g.flux.to_static(1.0)
            gaussians.append(g)
    return gaussians


def _build_fixed_macro_model(medians: dict[str, float]) -> PhysicalModel:
    epl = EPL(
        theta_E=float(medians["theta_E"]),
        gamma=float(medians["gamma"]),
        e1=float(medians["e1_mass"]),
        e2=float(medians["e2_mass"]),
        center_x=float(medians["center_x_mass"]),
        center_y=float(medians["center_y_mass"]),
    )
    shear = Shear(
        gamma1=float(medians["gamma1"]),
        gamma2=float(medians["gamma2"]),
    )
    return PhysicalModel(lens_mass=[epl, shear], source_light=[], lens_light=[])


def replay_refine_mass(data_dir: Path, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay the completed Refine-Mass stage at its medians to extract handoff products."""
    refine_path = out_dir / "stage_refine_mass.pkl"
    lens_path = out_dir / "stage_lens_light.pkl"
    pix1_path = out_dir / "stage_pix_src_1.pkl"
    arc_mask_path = out_dir / "stage_arc_mask.fits"
    arc_meta_path = out_dir / "stage_arc_mask_meta.json"
    noise_path = out_dir / "stage_refine_mass_noise_map.fits"

    for required in (
        refine_path,
        lens_path,
        arc_mask_path,
        arc_meta_path,
        noise_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Missing Refine-Mass dependency: {required}")

    with refine_path.open("rb") as f:
        refine_payload = pickle.load(f)
    with lens_path.open("rb") as f:
        lens_payload = pickle.load(f)

    refine_extra = refine_payload["extra"]
    objective = refine_extra["objective"]
    obs_meta = objective["observation"]
    src_meta = objective["source"]
    fixed_strengths = objective["fixed_strengths"]
    upstream_meta = objective["upstream"]
    arc_meta = json.loads(arc_meta_path.read_text())

    dpix = float(obs_meta["dpix"])
    nsub = int(obs_meta["nsub"])
    r_out = float(arc_meta["r_out"])
    source_n = int(src_meta["n"])
    n_gaussians_lens = int(upstream_meta["n_gaussians_lens"])
    upstream_backend = str(upstream_meta.get("backend", "dense"))
    upstream_solver = str(objective["solver"]["type"])
    upstream_interp = resolve_source_interpolation(
        src_meta.get("interpolation", "bilinear")
    )

    image_raw, _noise_raw, psf_kernel, contam_mask = _load_raw_data(data_dir)
    noise_map = np.asarray(fits.getdata(noise_path), dtype=np.float64)
    arc_mask = np.asarray(fits.getdata(arc_mask_path), dtype=bool)
    fit_mask = _make_circular_mask(image_raw.shape, dpix, r_out) | contam_mask
    pt_mask = arc_mask | fit_mask

    if pix1_path.is_file():
        with pix1_path.open("rb") as f:
            pix1_payload = pickle.load(f)
        adapt_image = np.asarray(pix1_payload["extra"]["arc_model_source"], dtype=np.float64)
    else:
        arc_fits = out_dir / "stage_pix_src_1_arc.fits"
        if not arc_fits.is_file():
            raise FileNotFoundError(
                f"Missing Pix-Src-1 adapt image ({pix1_path} or {arc_fits})"
            )
        adapt_image = np.asarray(fits.getdata(arc_fits), dtype=np.float64)

    medians = {k: float(v) for k, v in refine_extra["medians"].items()}
    lens_ml = {k: float(v) for k, v in lens_payload["extra"]["max_likelihood_values"].items()}

    mixcdf_cfg_dict = dict(src_meta["mixture_cdf_config"])
    mixcdf_cfg = MixtureCDFConfig(**mixcdf_cfg_dict)

    replay_cfg = SimpleNamespace(
        backend=upstream_backend,
        nsrc=source_n,
        n_gaussians_lens=n_gaussians_lens,
    )

    with jax.experimental.enable_x64(False):
        with pixelized_mge_precision(replay_cfg, fit_mask):
            epl = EPL(
                theta_E=ParamU("theta_E", medians["theta_E"]),
                gamma=ParamU("gamma", medians["gamma"]),
                e1=ParamU("e1_mass", medians["e1_mass"]),
                e2=ParamU("e2_mass", medians["e2_mass"]),
                center_x=ParamU("center_x_mass", medians["center_x_mass"]),
                center_y=ParamU("center_y_mass", medians["center_y_mass"]),
            )
            shear = Shear(
                gamma1=ParamU("gamma1", medians["gamma1"]),
                gamma2=ParamU("gamma2", medians["gamma2"]),
            )
            for p in (
                epl.theta_E,
                epl.gamma,
                epl.e1,
                epl.e2,
                epl.center_x,
                epl.center_y,
                shear.gamma1,
                shear.gamma2,
            ):
                p.to_static()

            log_lam = ParamU("log_lambda_reg", float(fixed_strengths["log_lambda_reg"]))
            rho = ParamU("adaptive_reg_rho", float(fixed_strengths["adaptive_reg_rho"]))
            log_lam.to_static()
            rho.to_static()

            pix_src = PixelizedSourceModel(
                n=source_n,
                source_grid_type=str(src_meta["source_grid_type"]),
                mixture_cdf_config=mixcdf_cfg,
                log_lambda_reg=log_lam,
                adaptive_reg_rho=rho,
                regularization_type=str(src_meta["regularization_type"]),
                regularization_geometry=str(src_meta["regularization_geometry"]),
                adaptive_reg_weighting_scheme=str(
                    src_meta.get("adaptive_reg_weighting_scheme", "derivative")
                ),
                interpolation=upstream_interp,
            )
            lens_mge = _build_fixed_double_mge(
                lens_ml,
                dpix=dpix,
                r_out=r_out,
                n_gaussians_lens=n_gaussians_lens,
            )
            phys = PhysicalModel(
                lens_mass=[epl, shear], source_light=[pix_src], lens_light=lens_mge
            )

            img_in = image_raw.astype(np.float32)
            noise_in = noise_map.astype(np.float32)
            psf_in = psf_kernel.astype(np.float32)
            if upstream_backend == "dense":
                img_in, noise_in, psf_in = dense_mge_inputs(img_in, noise_in, psf_in)
                likelihood = PixelizedImageProbModel(
                    image_data=img_in,
                    noise_map=noise_in,
                    psf_kernel=psf_in,
                    dpix=dpix,
                    nsub=nsub,
                    phys_model=phys,
                    mask=fit_mask,
                    arc_mask=arc_mask,
                    adapt_image=adapt_image,
                    solver_type=upstream_solver,
                    evidence_mode="source_only",
                )
            else:
                likelihood = PixelizedImageProbModelOperator(
                    image_data=img_in,
                    noise_map=noise_in,
                    psf_kernel=psf_in,
                    dpix=dpix,
                    nsub=nsub,
                    phys_model=phys,
                    mask=fit_mask,
                    arc_mask=arc_mask,
                    adapt_image=adapt_image,
                    solver_type=upstream_solver,
                    evidence_mode="source_only",
                    block_size=int(objective.get("block_size") or 10),
                    evidence_logdet=str(objective.get("evidence_logdet") or "block"),
                    evidence_block_size=int(objective.get("evidence_block_size") or 10),
                )

            result, diag = likelihood.evaluate_with_diagnostics(include_components=True)
            require_valid_reconstruction(result, diag, context="replaying Refine-Mass")

            lens_light_model = np.asarray(diag.lens_light_image, dtype=np.float64)
            macro_source_image = np.asarray(diag.source_image, dtype=np.float64)
            refine_source_values = np.asarray(result.source_pixels, dtype=np.float64)
            source_scale = np.asarray(diag.regularization_scale, dtype=np.float64).ravel()
            source_bbox = result.source_bbox
            if not isinstance(source_bbox, MixtureCDFBounds):
                raise RuntimeError(
                    f"Expected MixtureCDFBounds from Refine-Mass, got {type(source_bbox).__name__}"
                )
            replay_chi2 = float(diag.chi2)
            lambda_source_ref = float(diag.lambda_reg)
            adaptive_reg_rho = float(diag.adaptive_reg_rho)

    saved_chi2 = refine_extra.get("chi2")
    chi2_diff = (
        abs(replay_chi2 - float(saved_chi2)) if saved_chi2 is not None else None
    )
    print(
        f"[replay] Refine-Mass medians replayed: chi2={replay_chi2:.4f} "
        f"(saved={saved_chi2}), arc_pixels={int((~pt_mask).sum())}, "
        f"lambda_source={lambda_source_ref:.6g}, rho={adaptive_reg_rho:.4f}",
        flush=True,
    )

    lens_subtracted_image = image_raw - lens_light_model
    metadata: dict[str, Any] = {
        "out_dir": str(out_dir),
        "data_dir": str(data_dir),
        "stage_refine_mass_sha256": _file_sha256(refine_path),
        "stage_lens_light_sha256": _file_sha256(lens_path),
        "stage_arc_mask_sha256": _file_sha256(arc_mask_path),
        "stage_refine_mass_noise_sha256": _file_sha256(noise_path),
        "dpix": dpix,
        "nsub": nsub,
        "r_out": r_out,
        "source_n": source_n,
        "source_grid_type": str(src_meta["source_grid_type"]),
        "mixture_cdf_config": mixcdf_cfg_dict,
        "upstream_source_interpolation": upstream_interp,
        "source_regularization": str(src_meta["regularization_type"]),
        "regularization_geometry": str(src_meta["regularization_geometry"]),
        "adaptive_reg_weighting_scheme": str(
            src_meta.get("adaptive_reg_weighting_scheme", "derivative")
        ),
        "lambda_source": lambda_source_ref,
        "adaptive_reg_rho": adaptive_reg_rho,
        "macro_parameters": medians,
        "upstream_backend": upstream_backend,
        "upstream_solver": upstream_solver,
        "refine_chi2_saved": float(saved_chi2) if saved_chi2 is not None else None,
        "refine_chi2_replay": replay_chi2,
        "refine_chi2_abs_diff": chi2_diff,
        "n_fit_mask_pixels": int((~fit_mask).sum()),
        "n_arc_mask_pixels": int((~pt_mask).sum()),
        "fit_region": "arc_mask",
        "parametric_reference": _load_parametric_reference(out_dir),
    }
    observation: dict[str, Any] = {
        "image_data": image_raw,
        "lens_subtracted_image": lens_subtracted_image,
        "lens_light_model": lens_light_model,
        "macro_model_image": macro_source_image,
        "noise_map": noise_map,
        "psf_kernel": psf_kernel,
        "fit_mask": fit_mask,
        "mask": pt_mask,
        "source_bbox": source_bbox,
        "source_scale": source_scale,
        "refine_source_values": refine_source_values,
    }
    return metadata, observation


class ZeroPotentialReference:
    """Exact unconstrained cubic Hermite linear inversion at delta_psi = 0."""

    def __init__(self, problem: LBFGSPotentialCorrection) -> None:
        self.problem = problem
        n_src = problem.n_source
        use_x64 = problem.dtype == jnp.float64
        with jax.experimental.enable_x64(use_x64), jax.default_matmul_precision("highest"):
            mapping = problem.renderer.source_mapping()

            def source_col(vec):
                return (
                    problem.renderer.source_forward(vec, mapping) / problem.noise_active
                )

            F_w_native = _dense_response_columns(source_col, n_src, problem.dtype)
            Q_s_native = _dense_response_columns(
                problem.source_regularizer.matvec_free, n_src, problem.dtype
            )
            jax.block_until_ready((F_w_native, Q_s_native))

        with jax.experimental.enable_x64(True), jax.default_matmul_precision("highest"):
            noise64 = jnp.asarray(problem.noise_active, dtype=jnp.float64)
            data64 = jnp.asarray(problem.data_active, dtype=jnp.float64)
            self.data_w = data64 / noise64
            self.noise_logdet = float(2.0 * jnp.sum(jnp.log(noise64)))
            self.n_data = int(data64.size)
            self.n_source = int(n_src)
            self.F_w = jnp.asarray(F_w_native, dtype=jnp.float64)
            self.G_s = self.F_w.T @ self.F_w
            self.rhs_s = self.F_w.T @ self.data_w
            self.Q_s = jnp.asarray(Q_s_native, dtype=jnp.float64)
            self.Q_s = 0.5 * (self.Q_s + self.Q_s.T)
            self.q_logdet = float(self._scaled_logdet(self.Q_s))
            jax.block_until_ready((self.F_w, self.G_s, self.rhs_s, self.Q_s))

    @staticmethod
    def _scaled_cholesky(matrix: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        scale = jnp.sqrt(jnp.diag(matrix))
        chol = jnp.linalg.cholesky(matrix / scale[:, None] / scale[None, :])
        logdet = 2.0 * (jnp.sum(jnp.log(jnp.diag(chol))) + jnp.sum(jnp.log(scale)))
        return scale, chol, logdet

    @classmethod
    def _scaled_logdet(cls, matrix: jax.Array) -> jax.Array:
        _, _, logdet = cls._scaled_cholesky(matrix)
        return logdet

    def solve(self, lambda_source: float) -> dict[str, Any]:
        """Solve (F_w^T F_w + lambda_s Q_s) s = F_w^T d_w and compute exact log evidence."""
        ls = float(lambda_source)
        with jax.experimental.enable_x64(True), jax.default_matmul_precision("highest"):
            H = self.G_s + ls * self.Q_s
            scale, chol, post_logdet = self._scaled_cholesky(H)
            if not bool(jnp.isfinite(post_logdet) & jnp.all(jnp.isfinite(chol))):
                raise FloatingPointError(
                    f"Zero-potential linear inversion failed at lambda_source={ls}"
                )
            source = jsp.linalg.cho_solve((chol, True), self.rhs_s / scale) / scale
            residual = self.F_w @ source - self.data_w
            chi2 = float(jnp.vdot(residual, residual))
            penalty = float(ls * jnp.vdot(source, self.Q_s @ source))
            objective = 0.5 * (chi2 + penalty)
            prior_logdet = float(self.n_source * np.log(ls) + self.q_logdet)
            post_logdet_f = float(post_logdet)
            log_evidence = float(
                -objective
                - 0.5
                * (
                    post_logdet_f
                    - prior_logdet
                    + self.noise_logdet
                    + self.n_data * np.log(2.0 * np.pi)
                )
            )
            return {
                "lambda_source": ls,
                "source_values": np.asarray(source, dtype=np.float64),
                "chi2": chi2,
                "nonlinear_residual_rms_noise": float(np.sqrt(chi2 / self.n_data)),
                "regularization_penalty": penalty,
                "objective": objective,
                "prior_logdet": prior_logdet,
                "posterior_logdet": post_logdet_f,
                "noise_logdet": self.noise_logdet,
                "log_evidence": log_evidence,
                "source_min": float(jnp.min(source)),
                "source_max": float(jnp.max(source)),
            }


def prepare_problem(
    data_dir: Path,
    out_dir: Path,
    potential_spacing: float,
    *,
    fit_dtype: str = "float64",
    dense_solver: str = "auto",
    solve_rtol: float | None = None,
    solve_atol: float = 0.0,
) -> tuple[
    LBFGSPotentialCorrection,
    ZeroPotentialReference,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Build LBFGSPotentialCorrection initialized from unconstrained cubic Hermite inversion."""
    metadata, observation = replay_refine_mass(data_dir, out_dir)
    use_x64 = fit_dtype == "float64"
    jnp_dtype = jnp.float64 if use_x64 else jnp.float32

    with jax.experimental.enable_x64(use_x64), jax.default_matmul_precision("highest"):
        simulation = SimulatorConfig(
            metadata["dpix"],
            observation["mask"].shape[0],
            jnp.asarray(observation["psf_kernel"], dtype=jnp_dtype),
            nsub=metadata["nsub"],
            mask=observation["mask"],
        )
        macro = _build_fixed_macro_model(metadata["macro_parameters"])
        renderer = PotentialCorrectionRenderer(
            macro,
            simulation,
            metadata["source_n"],
            observation["source_bbox"],
            potential_spacing=potential_spacing,
            dtype=fit_dtype,
            source_interpolation="cubic_hermite",
        )
        # Temporary zero-initial problem solely to build the exact source
        # regularizer and solve the unconstrained cubic Hermite linear inversion.
        placeholder = LBFGSPotentialCorrection(
            renderer,
            observation["lens_subtracted_image"],
            observation["noise_map"],
            np.zeros(renderer.n_source, dtype=np.float64),
            source_regularization=metadata["source_regularization"],
            regularization_geometry=metadata["regularization_geometry"],
            adaptive_reg_weighting_scheme=metadata["adaptive_reg_weighting_scheme"],
            source_scale=observation["source_scale"],
            solve_rtol=solve_rtol,
            solve_atol=solve_atol,
        )

    zero_ref = ZeroPotentialReference(placeholder)
    t0 = perf_counter()
    hermite_init = zero_ref.solve(metadata["lambda_source"])
    init_elapsed = perf_counter() - t0
    initial_source = hermite_init["source_values"]
    print(
        f"[init] Unconstrained cubic_hermite linear inversion solved in {init_elapsed:.2f}s: "
        f"chi2={hermite_init['chi2']:.2f} (rms={hermite_init['nonlinear_residual_rms_noise']:.3f}), "
        f"log_evidence={hermite_init['log_evidence']:.4f}, "
        f"source=[{hermite_init['source_min']:.4g}, {hermite_init['source_max']:.4g}]",
        flush=True,
    )

    init_summary = {
        k: v for k, v in hermite_init.items() if k != "source_values"
    }
    init_summary["elapsed_seconds"] = float(init_elapsed)
    observation["initial_source_values"] = initial_source

    with jax.experimental.enable_x64(use_x64), jax.default_matmul_precision("highest"):
        problem = LBFGSPotentialCorrection(
            renderer,
            observation["lens_subtracted_image"],
            observation["noise_map"],
            initial_source,
            dense_solver=dense_solver,
            source_regularization=metadata["source_regularization"],
            regularization_geometry=metadata["regularization_geometry"],
            adaptive_reg_weighting_scheme=metadata["adaptive_reg_weighting_scheme"],
            source_scale=observation["source_scale"],
            initialization_provenance={
                "source": "unconstrained_cubic_hermite_linear_inversion_on_lens_subtracted_arc",
                "upstream_stage": "refine_mass",
                "stage_refine_mass_sha256": metadata["stage_refine_mass_sha256"],
                "upstream_lambda_source": metadata["lambda_source"],
                "adaptive_reg_rho": metadata["adaptive_reg_rho"],
            },
            solve_rtol=solve_rtol,
            solve_atol=solve_atol,
        )

    print(
        f"[problem] n_data={problem.renderer.n_active}, n_source={problem.n_source}, "
        f"n_potential={problem.n_potential} (n_core={problem.renderer.potential_grid.n_core}), "
        f"dtype={fit_dtype}",
        flush=True,
    )
    return problem, zero_ref, metadata, observation, init_summary


# ------------------------------------------------------------------ #
# Data-driven hyperprior bounds & DE search
# ------------------------------------------------------------------ #
def compute_auto_potential_scales(
    problem: LBFGSPotentialCorrection, *, backend: str
) -> dict[str, float]:
    """Estimate natural scales for lambda_0 and lambda_4 from the reference potential Gram."""
    use_x64 = problem.dtype == jnp.float64
    with jax.experimental.enable_x64(use_x64), jax.default_matmul_precision("highest"):
        if backend == "dense":
            response, roughness = problem._dense_backend.reference_diagonals()
            response_diag = np.asarray(response, dtype=np.float64)
            roughness_diag = np.asarray(roughness, dtype=np.float64)
        else:
            # Matrix-free diagonal evaluation in bounded batches (no full dense matrix).
            lin = problem._linearize(
                problem.reference_values, problem.reference_interpolation
            )
            n_src = problem.n_source
            n_pot = problem.n_potential
            noise = problem.noise_active

            @jax.jit
            def pot_col_norm2(indices):
                def one(idx):
                    inc = jax.nn.one_hot(n_src + idx, problem.n_joint, dtype=problem.dtype)
                    resp = problem._jacobian_forward(inc, lin) / noise
                    return jnp.vdot(resp, resp)

                return jax.vmap(one)(indices)

            @jax.jit
            def rough_col_norm2(indices):
                def one(idx):
                    vec = jax.nn.one_hot(idx, n_pot, dtype=problem.dtype)
                    d4 = problem.potential_regularizer.forward(vec)
                    return jnp.vdot(d4, d4)

                return jax.vmap(one)(indices)

            resp_parts = [
                np.asarray(
                    pot_col_norm2(jnp.arange(s, min(s + 16, n_pot), dtype=jnp.int32)),
                    dtype=np.float64,
                )
                for s in range(0, n_pot, 16)
            ]
            rough_parts = [
                np.asarray(
                    rough_col_norm2(jnp.arange(s, min(s + 16, n_pot), dtype=jnp.int32)),
                    dtype=np.float64,
                )
                for s in range(0, n_pot, 16)
            ]
            response_diag = np.concatenate(resp_parts)
            roughness_diag = np.concatenate(rough_parts)

    informative = response_diag[np.isfinite(response_diag) & (response_diag > 0.0)]
    smoothed = roughness_diag[np.isfinite(roughness_diag) & (roughness_diag > 0.0)]
    if informative.size == 0 or smoothed.size == 0:
        raise RuntimeError(
            "Potential grid has no informative data response or fourth-difference windows"
        )
    scale0 = float(np.median(informative))
    scale4 = scale0 / float(np.median(smoothed))
    return {
        "scale0": scale0,
        "scale4": scale4,
        "log10_scale0": float(np.log10(scale0)),
        "log10_scale4": float(np.log10(scale4)),
        "n_informative_potential_nodes": int(informative.size),
        "n_smoothed_potential_nodes": int(smoothed.size),
    }


def resolve_log10_bounds(
    args: argparse.Namespace,
    metadata: dict[str, Any],
    problem: LBFGSPotentialCorrection,
) -> tuple[np.ndarray, dict[str, float] | None]:
    auto_scales = None
    if args.log10_lambda4 is None or args.log10_lambda0 is None:
        auto_scales = compute_auto_potential_scales(problem, backend=args.backend)

    ls_center = float(np.log10(metadata["lambda_source"]))
    ls_bounds = args.log10_lambda_s or (ls_center - 2.0, ls_center + 2.0)
    l4_bounds = args.log10_lambda4 or (
        auto_scales["log10_scale4"] - 3.0,
        auto_scales["log10_scale4"] + 6.0,
    )
    l0_bounds = args.log10_lambda0 or (
        auto_scales["log10_scale0"] - 3.0,
        auto_scales["log10_scale0"] + 3.0,
    )

    bounds = np.asarray((ls_bounds, l4_bounds, l0_bounds), dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        strengths = 10.0**bounds
    if not (
        np.all(np.isfinite(bounds))
        and np.all(bounds[:, 0] < bounds[:, 1])
        and np.all(np.isfinite(strengths) & (strengths > 0.0))
    ):
        raise ValueError(
            "Log10 bounds must be increasing and yield finite positive strengths"
        )
    return bounds, auto_scales


class CandidateFits:
    """Evaluate strength triples and retain the highest-evidence qualified fit."""

    def __init__(self, problem: LBFGSPotentialCorrection, fit_options: dict[str, Any], stream) -> None:
        self.problem = problem
        self.fit_options = fit_options
        self.stream = stream
        self.scores: dict[tuple[float, ...], float] = {}
        self.fit_seconds: list[float] = []
        self.best: dict[str, Any] | None = None
        self.best_result = None
        self.qualified_count = 0

    def evaluate(self, log_strengths, *, phase: str) -> float:
        key = tuple(map(float, log_strengths))
        if key in self.scores:
            return self.scores[key]
        strengths = PotentialCorrectionStrengths(*map(float, 10.0 ** np.asarray(key)))
        started = perf_counter()
        result = self.problem.fit(strengths, **self.fit_options)
        evidence = None if result.log_evidence is None else float(result.log_evidence)
        fit_seconds = perf_counter() - started
        self.fit_seconds.append(fit_seconds)
        qualified = bool(result.success and evidence is not None and np.isfinite(evidence))
        row = {
            "index": len(self.scores),
            "phase": phase,
            "log10_strengths": key,
            "strengths": asdict(strengths),
            "qualified": qualified,
            "failure_reason": result.failure_reason,
            "chi2": None if result.chi2 is None else float(result.chi2),
            "objective": None if result.objective is None else float(result.objective),
            "log_evidence": evidence,
            "optimizer_info": asdict(result.optimizer_info),
            "fit_seconds": fit_seconds,
            "dense_solver": result.configuration.get("dense_solver"),
            "determinant_method": result.determinant_method,
            "timings": result.configuration["timings"],
        }
        self.scores[key] = -evidence if qualified else np.inf
        self.stream.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
        self.qualified_count += int(qualified)
        if qualified and (self.best is None or evidence > self.best["log_evidence"]):
            self.best, self.best_result = row, result
            print(
                f"[{phase}] fit {row['index']:3d} NEW BEST log_evidence={evidence:.4f}, "
                f"chi2={row['chi2']:.2f}, "
                f"strengths=({strengths.lambda_source:.3g}, {strengths.lambda_potential:.3g}, "
                f"{strengths.lambda_amplitude:.3g}), "
                f"nit={result.optimizer_info.iterations}, "
                f"gn_stat={result.optimizer_info.gn_stationarity:.3g}, "
                f"fit={fit_seconds * 1000:.1f} ms",
                flush=True,
            )
        elif len(self.scores) % 10 == 0:
            print(
                f"[{phase}] {len(self.scores)} fits evaluated, "
                f"{self.qualified_count} qualified, "
                f"warm median={1000 * np.median(self.fit_seconds[1:]):.1f} ms",
                flush=True,
            )
        return self.scores[key]


def run_de_search(
    problem: LBFGSPotentialCorrection,
    bounds: np.ndarray,
    output: Path,
    *,
    de_options: dict[str, Any],
    fit_options: dict[str, Any],
):
    """Run SciPy differential evolution and retain the highest-evidence qualified fit."""
    with (output / "evaluations.jsonl").open("w", buffering=1) as stream:
        candidates = CandidateFits(problem, fit_options, stream)

        def evaluate(log_strengths):
            if not np.all(np.isfinite(log_strengths)):
                return np.inf
            return candidates.evaluate(log_strengths, phase="de")

        started = perf_counter()
        native = differential_evolution(evaluate, bounds.tolist(), **de_options)
        elapsed = perf_counter() - started

    print(f"[de] {native.message} (elapsed={elapsed:.1f}s)", flush=True)
    summary: dict[str, Any] = {
        "mode": "differential_evolution",
        "success": candidates.best is not None,
        "evaluations": len(candidates.scores),
        "qualified": candidates.qualified_count,
        "optimizer": {
            "success": bool(native.success),
            "message": str(native.message),
            "nfev": int(native.nfev),
            "nit": int(native.nit),
            "x": native.x,
            "negative_log_evidence": native.fun,
            "elapsed_seconds": elapsed,
        },
    }
    # Include failed candidates in the latency distribution. Repeated DE
    # requests for cached triples did not run a fit and have no timing.
    if len(candidates.fit_seconds) > 1:
        warm_ms = 1000 * np.asarray(candidates.fit_seconds[1:])
        summary["warm_fit_ms"] = {
            "count": len(warm_ms),
            "median": float(np.median(warm_ms)),
            "mean": float(np.mean(warm_ms)),
            "p90": float(np.percentile(warm_ms, 90)),
        }
        print(
            f"[de] {len(warm_ms)} warm fits including failures, "
            f"median={np.median(warm_ms):.1f} ms, mean={np.mean(warm_ms):.1f} ms, "
            f"p90={np.percentile(warm_ms, 90):.1f} ms",
            flush=True,
        )
    if candidates.best is None:
        summary["failure_reason"] = "no_qualified_fit"
    return candidates.best, candidates.best_result, summary


def run_fixed_fit(
    problem: LBFGSPotentialCorrection,
    strengths_tuple: tuple[float, float, float],
    output: Path,
    *,
    fit_options: dict[str, Any],
):
    """Run one L-BFGS fit at explicit fixed strengths."""
    log10_pt = tuple(float(np.log10(v)) for v in strengths_tuple)
    with (output / "evaluations.jsonl").open("w", buffering=1) as stream:
        candidates = CandidateFits(problem, fit_options, stream)
        started = perf_counter()
        candidates.evaluate(log10_pt, phase="fixed")
        elapsed = perf_counter() - started
    summary: dict[str, Any] = {
        "mode": "fixed_strengths",
        "success": candidates.best is not None,
        "evaluations": len(candidates.scores),
        "qualified": candidates.qualified_count,
        "elapsed_seconds": elapsed,
    }
    if candidates.best is None:
        summary["failure_reason"] = "fixed_fit_failed"
    return candidates.best, candidates.best_result, summary


# ------------------------------------------------------------------ #
# Export & diagnostic visualization
# ------------------------------------------------------------------ #
def save_reconstruction(
    destination: Path,
    result,
    selected: dict[str, Any],
    metadata: dict[str, Any],
    observation: dict[str, Any],
    zero_ref: ZeroPotentialReference,
    *,
    lensing_scales: dict[str, float],
    apertures_arcsec: tuple[float, ...],
    apertures_kpc: tuple[float, ...],
) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    fields: dict[str, Any] = {
        name: np.asarray(getattr(result, name))
        for name in RESULT_ARRAYS
        if getattr(result, name) is not None
    }
    grid = result.potential_grid
    fields.update(
        source_bbox=np.asarray(result.source_bbox, dtype=np.float64),
        source_initial=observation["initial_source_values"],
        source_refine_mass=observation["refine_source_values"],
        potential_x=np.asarray(grid.x),
        potential_y=np.asarray(grid.y),
        potential_node_indices=np.asarray(grid.node_indices),
        image_data=observation["image_data"],
        lens_subtracted_image=observation["lens_subtracted_image"],
        lens_light_model=observation["lens_light_model"],
        macro_model_image=observation["macro_model_image"],
        mask=observation["mask"],
        fit_mask=observation["fit_mask"],
        noise_map=observation["noise_map"],
        psf_kernel=observation["psf_kernel"],
        source_scale=observation["source_scale"],
    )

    reconstruction = destination / "reconstruction.npz"
    np.savez_compressed(reconstruction, **fields)

    # Zero-potential matched reference at the selected lambda_source
    selected_ls = float(result.strengths.lambda_source)
    zero_matched = zero_ref.solve(selected_ls)
    zero_summary = {k: v for k, v in zero_matched.items() if k != "source_values"}
    chi2_val = float(result.chi2)
    log_ev_val = float(result.log_evidence) if result.log_evidence is not None else None
    zero_comparison = {
        "zero_potential_at_selected_lambda_s": zero_summary,
        "delta_chi2": float(chi2_val - zero_summary["chi2"]),
        "delta_log_evidence": (
            float(log_ev_val - zero_summary["log_evidence"])
            if log_ev_val is not None
            else None
        ),
        "caveat": (
            "L-BFGS log_evidence uses a local Gauss-Newton Laplace approximation "
            "whereas delta_psi=0 is exact linear Gaussian; treat delta_log_evidence "
            "as a diagnostic comparison rather than a calibrated Bayes factor."
        ),
    }

    macro_params = metadata["macro_parameters"]
    perturber = analyze_perturber_properties(
        convergence=fields["convergence"],
        derivative_valid=fields["derivative_valid"],
        potential_x=fields["potential_x"],
        potential_y=fields["potential_y"],
        potential_spacing=float(grid.spacing),
        macro_center_xy=(
            float(macro_params["center_x_mass"]),
            float(macro_params["center_y_mass"]),
        ),
        lensing_scales=lensing_scales,
        apertures_arcsec=apertures_arcsec,
        apertures_kpc=apertures_kpc,
        parametric_reference=metadata.get("parametric_reference"),
    )

    result_record: dict[str, Any] = {
        **selected,
        "algorithm": result.algorithm,
        "backend": result.backend,
        "dtype": result.dtype,
        "chi2": chi2_val,
        "nonlinear_residual_rms_noise": float(
            np.sqrt(chi2_val / result.data_active.size)
        ),
        "regularization_penalty": float(result.regularization_penalty),
        "evidence_method": result.evidence_method,
        "evidence_is_exact": result.evidence_is_exact,
        "determinant_method": result.determinant_method,
        "prior_logdet": float(result.prior_logdet),
        "posterior_logdet": float(result.posterior_logdet),
        "noise_logdet": float(result.noise_logdet),
        "configuration": result.configuration,
        "initialization_provenance": result.initialization_provenance,
        "potential_origin_arcsec": grid.origin,
        "delta_kappa_peak": perturber["delta_kappa_peak"],
        "delta_kappa_peak_xy_arcsec": perturber["delta_kappa_peak_xy_arcsec"],
        "perturber_properties": perturber,
        "zero_potential_comparison": zero_comparison,
        "reconstruction_sha256": _file_sha256(reconstruction),
    }
    write_json(destination / "result.json", result_record)
    return result_record


def _axis_edges(centers: np.ndarray) -> np.ndarray:
    """Compute monotonic cell edges for pcolormesh from 1D node centers."""
    c = np.asarray(centers, dtype=np.float64)
    if c.size < 2:
        raise ValueError("Need at least two axis points to compute edges")
    mids = 0.5 * (c[:-1] + c[1:])
    left = c[0] - 0.5 * (c[1] - c[0])
    right = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate(([left], mids, [right]))


def plot_saved_diagnostics(output: Path) -> None:
    """Render the six reconstruction panels from a completed output directory."""
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    destination = output / "maximum_evidence"
    result = json.loads((destination / "result.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())

    with np.load(destination / "reconstruction.npz", allow_pickle=False) as saved:
        mask = saved["mask"]
        observed = np.where(mask, np.nan, saved["lens_subtracted_image"])
        model = np.where(mask, np.nan, saved["nonlinear_model_image"])
        residual = np.where(mask, np.nan, saved["nonlinear_normalized_residual"])
        sx = saved["source_x_axis"]
        sy = saved["source_y_axis"]
        source = saved["source_values"].reshape(sy.size, sx.size)
        nodes = saved["potential_node_indices"]
        ix, iy = (nodes - nodes.min(axis=0)).T
        shape = (int(iy.max()) + 1, int(ix.max()) + 1)
        potential = np.full(shape, np.nan)
        convergence = np.full(shape, np.nan)
        potential[iy, ix] = saved["potential_values"]
        valid = saved["derivative_valid"]
        convergence[iy[valid], ix[valid]] = saved["convergence"][valid]
        px, py = saved["potential_x"], saved["potential_y"]

    dpix = float(manifest["fixed_macro"]["dpix"])
    height, width = mask.shape
    image_extent = np.array([-width, width, -height, height]) * dpix / 2.0
    sx_edges = _axis_edges(sx)
    sy_edges = _axis_edges(sy)
    source_extent = np.array([sx_edges[0], sx_edges[-1], sy_edges[0], sy_edges[-1]])
    half_spacing = float(result["configuration"]["potential_spacing"]) / 2.0
    potential_extent = np.array(
        [
            px.min() - half_spacing,
            px.max() + half_spacing,
            py.min() - half_spacing,
            py.max() + half_spacing,
        ]
    )

    row, col = np.nonzero(~mask)
    selected_x = (col - (width - 1) / 2.0) * dpix
    selected_y = (row - (height - 1) / 2.0) * dpix
    view_radius = (
        max(
            float(np.max(np.abs(selected_x))) + dpix / 2.0,
            float(np.max(np.abs(selected_y))) + dpix / 2.0,
            float(np.max(np.abs(potential_extent))),
        )
        + dpix
    )
    image_view = ((-view_radius, view_radius), (-view_radius, view_radius))
    source_intervals = source_extent.reshape(2, 2)
    source_radius = float(np.ptp(source_intervals, axis=1).max()) / 2.0
    source_view = tuple(
        (float(center - source_radius), float(center + source_radius))
        for center in source_intervals.mean(axis=1)
    )

    brightness = np.r_[observed[~mask], model[~mask]]
    brightness_limits = (float(brightness.min()), float(brightness.max()))
    residual_limit = max(3.0, float(np.nanmax(np.abs(residual))))
    potential_limit = max(float(np.nanmax(np.abs(potential))), np.finfo(float).eps)
    convergence_limit = max(float(np.nanmax(np.abs(convergence))), np.finfo(float).eps)

    blank = "#e8eaee"
    flux_map = mpl.colormaps["magma"].with_extremes(bad=blank)
    signed_map = mpl.colormaps["RdBu_r"].with_extremes(bad=blank)

    panels = (
        (
            "Lens-light-subtracted data",
            "imshow",
            observed,
            image_extent,
            image_view,
            flux_map,
            brightness_limits,
            "Brightness",
        ),
        (
            "Nonlinear model image",
            "imshow",
            model,
            image_extent,
            image_view,
            flux_map,
            brightness_limits,
            "Brightness",
        ),
        (
            "Normalized residual",
            "imshow",
            residual,
            image_extent,
            image_view,
            signed_map,
            (-residual_limit, residual_limit),
            "(Data − model) / σ",
        ),
        (
            "Reconstructed source (MixCDF)",
            "pcolormesh",
            source,
            (sx_edges, sy_edges),
            source_view,
            flux_map,
            (float(source.min()), float(source.max())),
            "Source brightness",
        ),
        (
            "Potential correction",
            "imshow",
            potential,
            potential_extent,
            image_view,
            signed_map,
            (-potential_limit, potential_limit),
            "δψ (arcsec²)",
        ),
        (
            "Convergence correction",
            "imshow",
            convergence,
            potential_extent,
            image_view,
            signed_map,
            (-convergence_limit, convergence_limit),
            "δκ",
        ),
    )

    perturber = result.get("perturber_properties") or {}
    peak_xy = perturber.get("delta_kappa_peak_xy_arcsec")
    param_comp = perturber.get("parametric_comparison") or {}
    param_xy = param_comp.get("median_xy_arcsec")

    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        figure = Figure(figsize=(7.6, 6.85), dpi=300)
        FigureCanvasAgg(figure)
        grid = figure.add_gridspec(
            4,
            3,
            height_ratios=(1, 0.06, 1, 0.06),
            left=0.095,
            right=0.965,
            bottom=0.11,
            top=0.915,
            wspace=0.28,
            hspace=0.42,
        )
        for index, (title, kind, values, geom, view, cmap, limits, units) in enumerate(
            panels
        ):
            r_idx, c_idx = divmod(index, 3)
            axis = figure.add_subplot(grid[2 * r_idx, c_idx])
            color_axis = figure.add_subplot(grid[2 * r_idx + 1, c_idx])
            axis.set_facecolor(blank)
            if kind == "pcolormesh":
                xe, ye = geom
                artist = axis.pcolormesh(
                    xe,
                    ye,
                    values,
                    cmap=cmap,
                    vmin=limits[0],
                    vmax=limits[1],
                    shading="flat",
                    rasterized=True,
                )
            else:
                artist = axis.imshow(
                    values,
                    extent=geom,
                    origin="lower",
                    interpolation="nearest",
                    cmap=cmap,
                    vmin=limits[0],
                    vmax=limits[1],
                )
            axis.set(xlim=view[0], ylim=view[1], aspect="equal")
            axis.set_title(title, fontsize=8.5, pad=5)
            axis.text(
                -0.12,
                1.03,
                "abcdef"[index],
                transform=axis.transAxes,
                fontsize=9,
                fontweight="bold",
                va="bottom",
            )
            axis.set_xlabel("x (arcsec)", labelpad=2)
            if c_idx == 0:
                axis.set_ylabel("y (arcsec)", labelpad=2)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.tick_params(length=2.5, pad=2)

            if index == 5:
                if peak_xy is not None:
                    axis.plot(
                        peak_xy[0],
                        peak_xy[1],
                        marker="+",
                        markersize=7,
                        markeredgewidth=1.2,
                        color="#111111",
                        label="δκ peak",
                    )
                if param_xy is not None:
                    axis.plot(
                        param_xy[0],
                        param_xy[1],
                        marker="o",
                        markersize=6.5,
                        fillstyle="none",
                        markeredgewidth=1.2,
                        color="#008800",
                        label="Parametric PJ",
                    )
                if peak_xy is not None or param_xy is not None:
                    axis.legend(
                        loc="lower right",
                        fontsize=6.5,
                        frameon=True,
                        facecolor="white",
                        framealpha=0.8,
                        borderpad=0.3,
                        handlelength=1.2,
                    )

            bar = figure.colorbar(
                artist,
                cax=color_axis,
                orientation="horizontal",
                ticks=MaxNLocator(nbins=3),
            )
            bar.set_label(units, labelpad=1)
            color_axis.tick_params(length=2, pad=2)

        backend = result.get("backend", "dense")
        dtype = result.get("dtype", "float64")
        # Earlier archives predate optimizer metadata and always used L-BFGS-B.
        optimizer = result.get("configuration", {}).get("optimizer")
        method = "L-BFGS" if optimizer == "jax_lbfgs" else "L-BFGS-B"
        figure.suptitle(
            f"J0946+1006 {method} Potential Correction ({backend}, {dtype})",
            fontsize=11.0,
            y=0.98,
        )
        chi2 = result.get("chi2")
        log_ev = result.get("log_evidence")
        zcomp = result.get("zero_potential_comparison") or {}
        d_chi2 = zcomp.get("delta_chi2")
        d_ev = zcomp.get("delta_log_evidence")
        footer = (
            f"{int((~mask).sum()):,} arc pixels | "
            f"δψ: {len(nodes):,} nodes, δκ: {int(valid.sum()):,} core nodes | "
            f"χ²={chi2:.1f} (Δχ²={d_chi2:+.1f}), lnE={log_ev:.1f} (ΔlnE={d_ev:+.1f})"
            if all(v is not None for v in (chi2, log_ev, d_chi2, d_ev))
            else f"{int((~mask).sum()):,} arc pixels | "
            f"δψ: {len(nodes):,} nodes, δκ: {int(valid.sum()):,} core nodes"
        )
        figure.text(0.095, 0.024, footer, fontsize=7.5)
        figure.canvas.draw()
        for ext in ("png", "pdf", "svg"):
            figure.savefig(destination / f"diagnostics.{ext}", dpi=300 if ext == "png" else 600)
        figure.clear()
    print(f"[diagnostics] {destination / 'diagnostics.png'}", flush=True)


def print_perturber_summary(result_record: dict[str, Any]) -> None:
    p = result_record["perturber_properties"]
    z = result_record["zero_potential_comparison"]
    s = result_record["strengths"]
    print("\n" + "=" * 72)
    print(" J0946+1006 Non-Parametric L-BFGS Potential Correction Summary")
    print("=" * 72)
    print(
        f"Backend / dtype : {result_record['backend']} / {result_record['dtype']}"
    )
    print(
        f"Strengths       : lambda_s={s['lambda_source']:.4g}, "
        f"lambda_4={s['lambda_potential']:.4g}, lambda_0={s['lambda_amplitude']:.4g}"
    )
    print(
        f"Fit quality     : chi2={result_record['chi2']:.2f} "
        f"(rms={result_record['nonlinear_residual_rms_noise']:.4f}), "
        f"log_evidence={result_record['log_evidence']:.4f}"
    )
    print(
        f"vs delta_psi=0  : delta_chi2={z['delta_chi2']:+.2f}, "
        f"delta_log_evidence={z['delta_log_evidence']:+.4f}"
    )
    print(
        f"delta_kappa peak: {p['delta_kappa_peak']:+.4f} at "
        f"({p['delta_kappa_peak_xy_arcsec'][0]:+.3f}\", "
        f"{p['delta_kappa_peak_xy_arcsec'][1]:+.3f}\")  "
        f"[R_host={p['projected_offset_from_host_peak_arcsec']:.3f}\" = "
        f"{p['projected_offset_from_host_peak_kpc']:.2f} kpc]"
    )
    print(
        f"Local centroid  : "
        f"({p['delta_kappa_local_centroid_xy_arcsec'][0]:+.3f}\", "
        f"{p['delta_kappa_local_centroid_xy_arcsec'][1]:+.3f}\")  "
        f"[R_host={p['projected_offset_from_host_centroid_arcsec']:.3f}\" = "
        f"{p['projected_offset_from_host_centroid_kpc']:.2f} kpc]"
    )
    print("-" * 72)
    print("Aperture-integrated 2D excess mass around delta_kappa peak:")
    for label, entry in p["aperture_mass_around_peak_arcsec"].items():
        print(
            f"  R <= {entry['radius_arcsec']:.2f}\" ({entry['radius_kpc']:.2f} kpc, "
            f"{entry['n_valid_cells']:2d} cells): "
            f"M_2D(signed)={entry['mass_2d_signed_msun']/1e9:+.3f} x10^9 Msun, "
            f"M_2D(pos)={entry['mass_2d_positive_msun']/1e9:.3f} x10^9 Msun"
        )
    for label, entry in p["aperture_mass_around_peak_kpc"].items():
        print(
            f"  R <= {entry['radius_kpc']:.2f} kpc ({entry['radius_arcsec']:.3f}\", "
            f"{entry['n_valid_cells']:2d} cells): "
            f"M_2D(signed)={entry['mass_2d_signed_msun']/1e9:+.3f} x10^9 Msun, "
            f"M_2D(pos)={entry['mass_2d_positive_msun']/1e9:.3f} x10^9 Msun"
        )
    if "parametric_comparison" in p:
        pc = p["parametric_comparison"]
        print("-" * 72)
        print(
            f"Parametric ref  : ({pc['median_xy_arcsec'][0]:+.3f}\", "
            f"{pc['median_xy_arcsec'][1]:+.3f}\") | "
            f"sep(peak)={pc['peak_separation_arcsec']:.3f}\" "
            f"({pc['peak_separation_kpc']:.2f} kpc), "
            f"sep(centroid)={pc['centroid_separation_arcsec']:.3f}\" "
            f"({pc['centroid_separation_kpc']:.2f} kpc)"
        )
    print("=" * 72)


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #
def _nonnegative_float(value: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError("Value must be finite and nonnegative")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=HERE / "data",
        help="Directory containing J0946 FITS inputs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "output_slam_dense",
        help="Completed slam_pipe.py output directory containing stage_refine_mass.pkl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "output_pt",
        help="Directory for potential-correction outputs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory if present",
    )
    parser.add_argument(
        "--potential-spacing",
        type=float,
        default=0.1,
        help="Potential grid spacing in arcsec (default: 2 * dpix = 0.1)",
    )
    parser.add_argument(
        "--backend",
        choices=("dense", "operator"),
        default="dense",
        help="L-BFGS numerical backend",
    )
    parser.add_argument(
        "--dense-solver",
        choices=("auto", "jax", "scipy"),
        default="auto",
        help=(
            "Auto selects the JAX parameter-space Cholesky method on GPUs when "
            "n_data >= n_joint. It uses device L-BFGS for float64 and SciPy "
            "L-BFGS-B for float32. Use scipy for the original data-space method."
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=("float64", "float32"),
        default="float64",
        help="Image and objective precision. JAX dense factors always use float64.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=64,
        help="Principal block size for --backend operator",
    )
    parser.add_argument(
        "--pcg-max-iter",
        type=int,
        default=400,
        help="PCG iteration budget for --backend operator endpoint stationarity solve",
    )
    parser.add_argument(
        "--pcg-rtol",
        type=float,
        default=None,
        help="PCG relative tolerance for --backend operator (None uses library default)",
    )
    parser.add_argument(
        "--pcg-atol",
        type=float,
        default=0.0,
        help="PCG absolute tolerance for --backend operator",
    )
    parser.add_argument(
        "--solve-rtol",
        type=float,
        default=None,
        help="Endpoint linear residual relative tolerance (None uses library default)",
    )
    parser.add_argument(
        "--solve-atol",
        type=_nonnegative_float,
        default=0.0,
        help="Endpoint linear residual absolute tolerance",
    )
    parser.add_argument(
        "--fixed-strengths",
        type=float,
        nargs=3,
        metavar=("LAMBDA_S", "LAMBDA4", "LAMBDA0"),
        default=None,
        help="Skip DE and run a single fit at fixed (lambda_s, lambda_4, lambda_0)",
    )
    parser.add_argument("--log10-lambda-s", type=float, nargs=2, default=None)
    parser.add_argument("--log10-lambda4", type=float, nargs=2, default=None)
    parser.add_argument("--log10-lambda0", type=float, nargs=2, default=None)
    parser.add_argument(
        "--de-popsize",
        type=int,
        default=8,
        help="DE population multiplier (3 members per unit, minimum 2)",
    )
    parser.add_argument(
        "--de-maxiter",
        type=int,
        default=10,
        help="Maximum DE generations after the initial population",
    )
    parser.add_argument("--seed", type=int, default=947, help="DE random seed")
    parser.add_argument(
        "--polish",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run SciPy local polishing after differential evolution",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=3000,
        help="L-BFGS iterations per candidate",
    )
    parser.add_argument(
        "--gn-stationarity-tol",
        type=_nonnegative_float,
        default=DEFAULT_GN_STATIONARITY_TOL,
        help="Maximum endpoint GN stationarity statistic",
    )
    parser.add_argument("--H0", type=float, default=DEFAULT_H0)
    parser.add_argument("--omega-m", type=float, default=DEFAULT_OMEGA_M)
    parser.add_argument("--z-lens", type=float, default=DEFAULT_Z_LENS)
    parser.add_argument("--z-source", type=float, default=DEFAULT_Z_SOURCE)
    parser.add_argument(
        "--apertures-arcsec",
        type=float,
        nargs="+",
        default=[0.2, 0.3, 0.5],
        help="Aperture radii in arcsec for 2D excess mass integration",
    )
    parser.add_argument(
        "--apertures-kpc",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 1.5],
        help="Aperture radii in kpc for 2D excess mass integration",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate diagnostics from an existing completed output directory",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    output = args.output.resolve()

    if args.plot_only:
        plot_saved_diagnostics(output)
        return

    if args.max_iter < 1:
        parser.error("Use --max-iter >= 1")
    if args.potential_spacing <= 0 or not np.isfinite(args.potential_spacing):
        parser.error("Use positive finite --potential-spacing")
    if args.fixed_strengths is None:
        if args.de_popsize < 2 or args.de_maxiter < 0:
            parser.error("Use --de-popsize >= 2 and --de-maxiter >= 0")
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be an unsigned 32-bit integer")
    else:
        if any(not np.isfinite(v) or v <= 0.0 for v in args.fixed_strengths):
            parser.error("--fixed-strengths must be three finite positive numbers")

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    if output == out_dir:
        parser.error("--output must be separate from --out-dir")
    if output.exists():
        if not args.overwrite:
            parser.error(
                f"Output directory already exists: {output} (pass --overwrite or choose a new --output)"
            )
        shutil.rmtree(output)

    lensing_scales = compute_lensing_scales(
        H0=args.H0,
        omega_m=args.omega_m,
        z_lens=args.z_lens,
        z_source=args.z_source,
    )

    fit_options: dict[str, Any] = {
        "backend": args.backend,
        "max_iter": args.max_iter,
        "gn_stationarity_tol": args.gn_stationarity_tol,
    }
    if args.backend == "operator":
        fit_options.update(
            block_size=args.block_size,
            pcg_max_iter=args.pcg_max_iter,
            pcg_rtol=args.pcg_rtol,
            pcg_atol=args.pcg_atol,
        )

    use_x64 = args.dtype == "float64"
    problem, zero_ref, metadata, observation, init_summary = prepare_problem(
        data_dir,
        out_dir,
        args.potential_spacing,
        fit_dtype=args.dtype,
        dense_solver=args.dense_solver,
        solve_rtol=args.solve_rtol,
        solve_atol=args.solve_atol,
    )

    if args.backend == "dense":
        print(f"[problem] dense_solver={problem.dense_solver}", flush=True)

    bounds = None
    auto_scales = None
    search_config: dict[str, Any]
    if args.fixed_strengths is None:
        try:
            bounds, auto_scales = resolve_log10_bounds(args, metadata, problem)
        except ValueError as exc:
            parser.error(str(exc))
        de_budget = (args.de_maxiter + 1) * args.de_popsize * len(STRENGTH_ORDER)
        search_config = {
            "search_algorithm": "differential_evolution",
            "de_options": {
                "strategy": "best1bin",
                "init": "latinhypercube",
                "maxiter": args.de_maxiter,
                "popsize": args.de_popsize,
                "seed": args.seed,
                "tol": 0.0,
                "atol": 0.0,
                "workers": 1,
                "polish": args.polish,
            },
            "max_de_candidate_fits": de_budget,
            "max_candidate_fits": None if args.polish else de_budget,
            "log10_bounds": bounds,
            "auto_potential_scales": auto_scales,
        }
        print(
            "[bounds] log10 bounds: "
            f"lambda_s={bounds[0].tolist()}, "
            f"lambda_4={bounds[1].tolist()}, "
            f"lambda_0={bounds[2].tolist()}",
            flush=True,
        )
    else:
        search_config = {
            "search_algorithm": "fixed_strengths",
            "fixed_strengths": dict(zip(STRENGTH_ORDER, args.fixed_strengths)),
        }

    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "manifest.json",
        {
            "data_dir": data_dir,
            "out_dir": out_dir,
            "fixed_macro": metadata,
            "hermite_initial_inversion": init_summary,
            "initialization_provenance": problem.initialization_provenance,
            "potential_spacing_arcsec": args.potential_spacing,
            "fit_dtype": args.dtype,
            "backend": args.backend,
            "dense_solver": problem.dense_solver if args.backend == "dense" else None,
            "strength_order": STRENGTH_ORDER,
            **search_config,
            "fit_options": fit_options,
            "lensing_scales": lensing_scales,
            "selection": (
                "Fixed-strength single L-BFGS fit"
                if args.fixed_strengths is not None
                else f"Highest qualified {args.backend} local GN evidence among visited DE candidates"
            ),
            "versions": {
                "jax": jax.__version__,
                "scipy": scipy.__version__,
                "numpy": np.__version__,
            },
            "device": jax.devices()[0].device_kind,
        },
    )

    with jax.experimental.enable_x64(use_x64), jax.default_matmul_precision("highest"):
        if args.fixed_strengths is None:
            best, result, summary = run_de_search(
                problem,
                bounds,
                output,
                de_options=search_config["de_options"],
                fit_options=fit_options,
            )
        else:
            best, result, summary = run_fixed_fit(
                problem,
                tuple(float(v) for v in args.fixed_strengths),
                output,
                fit_options=fit_options,
            )

    if result is not None and best is not None:
        destination = output / "maximum_evidence"
        result_record = save_reconstruction(
            destination,
            result,
            best,
            metadata,
            observation,
            zero_ref,
            lensing_scales=lensing_scales,
            apertures_arcsec=tuple(float(v) for v in args.apertures_arcsec),
            apertures_kpc=tuple(float(v) for v in args.apertures_kpc),
        )
        summary["selected"] = best
        if bounds is not None:
            point = np.asarray(best["log10_strengths"])
            summary["distance_to_global_bounds_dex"] = dict(
                zip(
                    STRENGTH_ORDER,
                    np.minimum(point - bounds[:, 0], bounds[:, 1] - point),
                )
            )
        summary["result"] = "maximum_evidence/result.json"
        write_json(output / "completion.json", summary)
        plot_saved_diagnostics(output)
        print_perturber_summary(result_record)
    else:
        write_json(output / "completion.json", summary)
        raise SystemExit(
            "No qualified L-BFGS candidate succeeded. See evaluations.jsonl."
        )


if __name__ == "__main__":
    main()
