"""Synthetic stress-test gallery comparing ``build_lensed_arc_mask`` against baselines.

Generates two figures inside ``--out-dir`` (default: this script's directory):
1. ``stress_gallery.png``: 8 challenging synthetic regimes comparing
   ``Circular Annulus``, ``arc_mask_from (SNR>3)``, and
   ``build_lensed_arc_mask``.
2. ``source_bbox_comparison.png``: Source-plane ``source_bbox`` compression of
   ``build_lensed_arc_mask`` vs ``Circular Annulus`` across 4 key cases.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig
from TinyLensGpu.ObservationModel import PointSourceProbModel
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, SIE, SersicEllipse, Shear
from TinyLensGpu.utils import build_lensed_arc_mask
from TinyLensGpu.utils.misc import arc_mask_from


def _coord_grids(shape: tuple[int, int], dpix: float, center_xy: tuple[float, float] = (0.0, 0.0)):
    ny, nx = shape
    cx, cy = float(center_xy[0]), float(center_xy[1])
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix - cy
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix - cx
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return xx, yy, np.hypot(xx, yy)


def _euclid_psf(npix: int = 21, dpix: float = 0.1, fwhm: float = 0.17) -> np.ndarray:
    _, _, rr = _coord_grids((npix, npix), dpix)
    sigma = fwhm / 2.354820045
    psf = np.exp(-0.5 * (rr / sigma) ** 2)
    return np.asarray(psf / np.sum(psf), dtype=np.float64)


def _standard_lens(cx: float = 0.0, cy: float = 0.0, scale: float = 1.0) -> list[dict[str, float]]:
    return [
        {"R_sersic": 1.35, "n_sersic": 1.0, "e1": 0.12, "e2": -0.06, "center_x": cx, "center_y": cy, "Ie": 1.0 * scale},
        {"R_sersic": 0.42, "n_sersic": 4.0, "e1": 0.08, "e2": -0.09, "center_x": cx, "center_y": cy, "Ie": 3.8 * scale},
    ]


def _solve_true_epl_positions(mass_params: dict[str, float], src_xy: tuple[float, float]) -> np.ndarray:
    """Solve exact multiple-image positions under the true EPL + Shear model."""
    epl = EPL(
        theta_E=float(mass_params["theta_E"]),
        gamma=float(mass_params.get("gamma", 2.0)),
        e1=float(mass_params["e1_mass"]),
        e2=float(mass_params["e2_mass"]),
        center_x=float(mass_params["center_x_mass"]),
        center_y=float(mass_params["center_y_mass"]),
    )
    shear = Shear(gamma1=float(mass_params["gamma1"]), gamma2=float(mass_params["gamma2"]))
    phys = PhysicalModel(lens_mass=[epl, shear], source_light=[], lens_light=[])
    solver = PointSourceProbModel(
        phys_model=phys,
        observed_positions=[[0.0, 0.0]],
        position_sigma=[0.01],
        source_x=float(src_xy[0]),
        source_y=float(src_xy[1]),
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
    pos, _ = solver.solve_image_positions()
    pos_arr = np.asarray(pos, dtype=np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 2:
        return np.zeros((0, 2), dtype=np.float64)
    return pos_arr


def _epl_deflection(x: np.ndarray, y: np.ndarray, mass_params: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    epl = EPL(
        theta_E=float(mass_params["theta_E"]),
        gamma=float(mass_params.get("gamma", 2.0)),
        e1=float(mass_params["e1_mass"]),
        e2=float(mass_params["e2_mass"]),
        center_x=float(mass_params["center_x_mass"]),
        center_y=float(mass_params["center_y_mass"]),
    )
    shear = Shear(gamma1=float(mass_params["gamma1"]), gamma2=float(mass_params["gamma2"]))
    phys = PhysicalModel(lens_mass=[epl, shear], source_light=[], lens_light=[])
    bx, by = phys.deflection(x=jnp.asarray(x), y=jnp.asarray(y))
    return np.asarray(bx, dtype=np.float64), np.asarray(by, dtype=np.float64)


def _fit_consistent_stage_a_sie(
    xx: np.ndarray,
    yy: np.ndarray,
    true_src: np.ndarray,
    noise_map: np.ndarray,
    mass_true: dict[str, float],
    src_center_true: tuple[float, float],
) -> dict[str, float]:
    """Fit an image-position-consistent Stage-A SIE + Shear approximation to the true EPL arcs."""
    tsnr = true_src / np.maximum(noise_map, 1e-30)
    arc = tsnr >= 1.8
    if int(np.count_nonzero(arc)) < 12:
        flat_top = np.argsort(tsnr.ravel())[-40:]
        arc = np.zeros_like(arc, dtype=bool)
        arc.ravel()[flat_top] = True
    xa, ya = xx[arc], yy[arc]
    wa = np.sqrt(np.clip(tsnr[arc], 0.5, 15.0))
    wa = wa / np.sum(wa)
    bx_ref, by_ref = _epl_deflection(xa, ya, mass_true)

    p0 = np.array([
        mass_true["theta_E"], mass_true["e1_mass"], mass_true["e2_mass"],
        mass_true["center_x_mass"], mass_true["center_y_mass"],
        mass_true["gamma1"], mass_true["gamma2"],
    ], dtype=np.float64)
    lo = np.array([0.2, -0.75, -0.75, p0[3] - 0.15, p0[4] - 0.15, -0.35, -0.35])
    hi = np.array([4.0, 0.75, 0.75, p0[3] + 0.15, p0[4] + 0.15, 0.35, 0.35])

    sie_tpl = SIE(theta_E=1.0, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    shear_tpl = Shear(gamma1=0.0, gamma2=0.0)
    xa_j = jnp.asarray(xa)
    ya_j = jnp.asarray(ya)

    @jax.jit
    def _trace_sie_shear(params: jax.Array) -> tuple[jax.Array, jax.Array]:
        ax1, ay1 = sie_tpl.deriv(
            xa_j, ya_j,
            theta_E=params[0], e1=params[1], e2=params[2],
            center_x=params[3], center_y=params[4],
        )
        ax2, ay2 = shear_tpl.deriv(xa_j, ya_j, gamma1=params[5], gamma2=params[6])
        return xa_j - ax1 - ax2, ya_j - ay1 - ay2

    def _resid(p: np.ndarray) -> np.ndarray:
        bx_s, by_s = _trace_sie_shear(jnp.asarray(p))
        reg = 0.04 * (p - p0)
        return np.concatenate([
            wa * (np.asarray(bx_s, dtype=np.float64) - bx_ref),
            wa * (np.asarray(by_s, dtype=np.float64) - by_ref),
            reg,
        ])

    opt = least_squares(_resid, p0, bounds=(lo, hi), max_nfev=80)
    p = opt.x
    return {
        "theta_E": float(p[0]),
        "e1_mass": float(p[1]),
        "e2_mass": float(p[2]),
        "center_x_mass": float(p[3]),
        "center_y_mass": float(p[4]),
        "gamma1": float(p[5]),
        "gamma2": float(p[6]),
        "center_x_src": float(src_center_true[0]),
        "center_y_src": float(src_center_true[1]),
    }


def build_stress_specs() -> list[dict[str, Any]]:
    """Return specifications for the 8 synthetic stress-test cases."""
    return [
        {
            "case_id": "offcenter_double_faint_ci",
            "title": "Off-center Double (faint CI ~2.3s)",
            "true_mass_params": dict(theta_E=1.15, gamma=2.18, e1_mass=0.08, e2_mass=0.05, center_x_mass=0.04, center_y_mass=-0.03, gamma1=0.02, gamma2=-0.01),
            "lens_specs": _standard_lens(0.04, -0.03),
            "source_specs": [dict(R_sersic=0.06, n_sersic=1.2, e1=0.05, e2=-0.05, center_x=0.55, center_y=0.35, Ie=0.55)],
            "has_faint_ci": True,
        },
        {
            "case_id": "high_ellipticity_ring",
            "title": "High-Ellipticity Ring (q~0.55)",
            "true_mass_params": dict(theta_E=1.18, gamma=2.02, e1_mass=0.25, e2_mass=-0.15, center_x_mass=-0.02, center_y_mass=0.03, gamma1=0.05, gamma2=-0.03),
            "lens_specs": _standard_lens(-0.02, 0.03),
            "source_specs": [dict(R_sersic=0.20, n_sersic=1.0, e1=-0.10, e2=0.08, center_x=0.00, center_y=0.01, Ie=0.70)],
        },
        {
            "case_id": "partial_arc_100deg",
            "title": "Partial Arc (~100 deg) + Faint CI",
            "true_mass_params": dict(theta_E=1.22, gamma=2.22, e1_mass=0.26, e2_mass=0.12, center_x_mass=0.01, center_y_mass=0.02, gamma1=0.06, gamma2=0.03),
            "lens_specs": _standard_lens(0.01, 0.02),
            "source_specs": [dict(R_sersic=0.075, n_sersic=1.1, e1=0.08, e2=-0.04, center_x=0.39, center_y=0.22, Ie=0.45)],
            "has_faint_ci": True,
        },
        {
            "case_id": "cusp_triplet",
            "title": "Merged Cusp Triplet + Faint CI",
            "true_mass_params": dict(theta_E=1.18, gamma=2.26, e1_mass=0.28, e2_mass=0.05, center_x_mass=0.00, center_y_mass=0.00, gamma1=0.07, gamma2=0.01),
            "lens_specs": _standard_lens(0.00, 0.00),
            "source_specs": [dict(R_sersic=0.065, n_sersic=1.0, e1=-0.05, e2=-0.05, center_x=0.33, center_y=0.04, Ie=0.55)],
            "has_faint_ci": True,
        },
        {
            "case_id": "extended_clumpy_source",
            "title": "Extended Two-Clump Source Wings",
            "true_mass_params": dict(theta_E=1.16, gamma=1.98, e1_mass=0.11, e2_mass=-0.07, center_x_mass=-0.03, center_y_mass=-0.02, gamma1=0.02, gamma2=0.03),
            "lens_specs": _standard_lens(-0.03, -0.02),
            "source_specs": [
                dict(R_sersic=0.10, n_sersic=0.9, e1=0.05, e2=-0.05, center_x=0.05, center_y=-0.04, Ie=1.20),
                dict(R_sersic=0.34, n_sersic=1.0, e1=-0.12, e2=0.10, center_x=0.16, center_y=0.05, Ie=0.22),
            ],
        },
        {
            "case_id": "core_and_contaminant_stress",
            "title": "Core Residual + Outer/Masked Contam",
            "true_mass_params": dict(theta_E=1.04, gamma=2.05, e1_mass=0.13, e2_mass=-0.05, center_x_mass=0.00, center_y_mass=0.00, gamma1=0.03, gamma2=-0.01),
            "lens_specs": _standard_lens(0.00, 0.00, scale=1.2),
            "source_specs": [dict(R_sersic=0.15, n_sersic=1.0, e1=0.05, e2=0.08, center_x=0.04, center_y=-0.05, Ie=0.82)],
            "strong_core_residual": True,
            "unmasked_contaminant": dict(R_sersic=0.22, n_sersic=1.0, e1=0.1, e2=-0.1, center_x=1.45, center_y=0.88, Ie=0.35),
            "masked_contaminant": dict(cx=-0.95, cy=0.55, radius=0.32, sigma=0.15, amp=2.2),
        },
        {
            "case_id": "stage_a_misfit",
            "title": "Biased Stage-A Safeguard Check",
            "true_mass_params": dict(theta_E=1.00, gamma=2.05, e1_mass=-0.10, e2_mass=0.05, center_x_mass=0.00, center_y_mass=0.00, gamma1=0.02, gamma2=-0.02),
            "lens_specs": _standard_lens(0.00, 0.00),
            "source_specs": [dict(R_sersic=0.16, n_sersic=1.1, e1=0.06, e2=-0.04, center_x=0.07, center_y=0.04, Ie=0.85)],
            "stage_a_bias": dict(theta_E_rel=0.30, e1=0.22, e2=-0.20, cx=0.18, cy=-0.15, src_x=0.08, src_y=-0.06),
        },
        {
            "case_id": "low_snr_ring",
            "title": "Low-S/N Ring (mostly 1-2.5 sigma)",
            "true_mass_params": dict(theta_E=1.14, gamma=2.00, e1_mass=0.09, e2_mass=0.08, center_x_mass=0.01, center_y_mass=-0.02, gamma1=-0.02, gamma2=0.02),
            "lens_specs": _standard_lens(0.01, -0.02),
            "source_specs": [dict(R_sersic=0.22, n_sersic=1.0, e1=-0.06, e2=0.06, center_x=0.02, center_y=0.02, Ie=0.105)],
        },
    ]


def simulate_case(spec: dict[str, Any], seed: int) -> dict[str, Any]:
    """Generate one synthetic stress-test case with true EPL positions."""
    rng = np.random.default_rng(seed)
    npix, dpix, nsub = 100, 0.1, 4
    psf = _euclid_psf(21, dpix, 0.17)
    xx, yy, _ = _coord_grids((npix, npix), dpix)

    mass_true = dict(spec["true_mass_params"])
    src_specs = spec["source_specs"]
    lens_specs = spec["lens_specs"]
    src_center_true = (float(src_specs[0]["center_x"]), float(src_specs[0]["center_y"]))
    lens_center_true = (float(lens_specs[0]["center_x"]), float(lens_specs[0]["center_y"]))

    epl = EPL(
        theta_E=mass_true["theta_E"], gamma=mass_true["gamma"],
        e1=mass_true["e1_mass"], e2=mass_true["e2_mass"],
        center_x=mass_true["center_x_mass"], center_y=mass_true["center_y_mass"],
    )
    shear = Shear(gamma1=mass_true["gamma1"], gamma2=mass_true["gamma2"])
    phys = PhysicalModel(
        lens_mass=[epl, shear],
        source_light=[SersicEllipse(**s) for s in src_specs],
        lens_light=[SersicEllipse(**l) for l in lens_specs],
    )
    sim = LensSimulator(phys, SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf, nsub=nsub))
    true_src, true_lens = sim.simulate(use_linear=False, ret_each_plane=True)
    true_src = np.asarray(true_src, dtype=np.float64)
    true_lens = np.asarray(true_lens, dtype=np.float64)

    extra_sky = np.zeros((npix, npix), dtype=np.float64)
    if spec.get("unmasked_contaminant") is not None:
        comp = SersicEllipse(**spec["unmasked_contaminant"])
        raw_uc = np.asarray(comp.light(x=jnp.asarray(xx), y=jnp.asarray(yy)), dtype=np.float64)
        extra_sky += fftconvolve(raw_uc, psf, mode="same")

    dx_c, dy_c = xx - lens_center_true[0], yy - lens_center_true[1]
    rr_c = np.hypot(dx_c, dy_c)
    if spec.get("strong_core_residual"):
        core_res = (
            0.09 * np.max(true_lens) * np.exp(-0.5 * (rr_c / 0.15) ** 2)
            + 0.03 * np.max(true_lens) * (dx_c / np.maximum(rr_c, 0.05)) * np.exp(-0.5 * ((rr_c - 0.28) / 0.08) ** 2)
        )
    else:
        core_res = 0.018 * np.max(true_lens) * np.exp(-0.5 * (rr_c / 0.09) ** 2)

    external_mask: np.ndarray | None = None
    masked_contam = np.zeros((npix, npix), dtype=np.float64)
    if spec.get("masked_contaminant") is not None:
        mc = spec["masked_contaminant"]
        dist_mc = np.hypot(xx - mc["cx"], yy - mc["cy"])
        external_mask = dist_mc <= float(mc["radius"])
        masked_contam = float(mc["amp"]) * np.exp(-0.5 * (dist_mc / float(mc["sigma"])) ** 2)

    clean_total = true_lens + true_src + extra_sky + core_res + masked_contam
    noise_map = np.sqrt(0.045 ** 2 + np.maximum(clean_total, 0.0) / 320.0)
    image_data = clean_total + rng.normal(0.0, noise_map)

    lens_a_specs = [
        {**ls, "Ie": ls["Ie"] * (1.0 + rng.normal(0.0, 0.008)),
         "center_x": ls["center_x"] + rng.normal(0.0, 0.005),
         "center_y": ls["center_y"] + rng.normal(0.0, 0.005)}
        for ls in lens_specs
    ]
    phys_a_lens = PhysicalModel(lens_mass=[epl, shear], source_light=[], lens_light=[SersicEllipse(**l) for l in lens_a_specs])
    sim_l = LensSimulator(phys_a_lens, SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf, nsub=nsub))
    lens_light_model = np.asarray(sim_l.simulate(use_linear=False), dtype=np.float64)
    lens_sub = image_data - lens_light_model

    if spec.get("stage_a_bias") is not None:
        b = spec["stage_a_bias"]
        stage_a_medians = {
            "theta_E": float(mass_true["theta_E"] * (1.0 + b["theta_E_rel"])),
            "e1_mass": float(np.clip(mass_true["e1_mass"] + b["e1"], -0.7, 0.7)),
            "e2_mass": float(np.clip(mass_true["e2_mass"] + b["e2"], -0.7, 0.7)),
            "center_x_mass": float(mass_true["center_x_mass"] + b["cx"]),
            "center_y_mass": float(mass_true["center_y_mass"] + b["cy"]),
            "gamma1": float(mass_true["gamma1"]),
            "gamma2": float(mass_true["gamma2"]),
            "center_x_src": float(src_center_true[0] + b["src_x"]),
            "center_y_src": float(src_center_true[1] + b["src_y"]),
        }
    else:
        stage_a_medians = _fit_consistent_stage_a_sie(xx, yy, true_src, noise_map, mass_true, src_center_true)

    post_sigmas = {
        "theta_E": 0.025, "e1_mass": 0.030, "e2_mass": 0.030,
        "center_x_mass": 0.015, "center_y_mass": 0.015,
        "gamma1": 0.020, "gamma2": 0.020,
        "center_x_src": 0.015, "center_y_src": 0.015,
    }
    stage_a_samples = {}
    for k, v in stage_a_medians.items():
        arr = v + rng.normal(0.0, post_sigmas[k], size=48)
        if k == "theta_E":
            arr = np.clip(arr, 0.15, 4.0)
        elif k in ("e1_mass", "e2_mass"):
            arr = np.clip(arr, -0.75, 0.75)
        stage_a_samples[k] = arr

    sie_a = SIE(
        theta_E=stage_a_medians["theta_E"], e1=stage_a_medians["e1_mass"], e2=stage_a_medians["e2_mass"],
        center_x=stage_a_medians["center_x_mass"], center_y=stage_a_medians["center_y_mass"],
    )
    sh_a = Shear(gamma1=stage_a_medians["gamma1"], gamma2=stage_a_medians["gamma2"])
    src_a_comp = SersicEllipse(
        R_sersic=float(src_specs[0]["R_sersic"] * 1.05), n_sersic=float(src_specs[0]["n_sersic"]),
        e1=float(src_specs[0]["e1"]), e2=float(src_specs[0]["e2"]),
        center_x=stage_a_medians["center_x_src"], center_y=stage_a_medians["center_y_src"],
        Ie=float(src_specs[0]["Ie"]),
    )
    sim_a = LensSimulator(PhysicalModel(lens_mass=[sie_a, sh_a], source_light=[src_a_comp], lens_light=[]),
                          SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf, nsub=nsub))
    stage_a_source_model = np.asarray(sim_a.simulate(use_linear=False), dtype=np.float64)

    r_in = float(np.clip(0.35 * stage_a_medians["theta_E"], 0.15, 0.30))
    r_out = 2.0
    lens_center = lens_center_true
    _, _, rr_l = _coord_grids((npix, npix), dpix, center_xy=lens_center)
    fit_mask = (rr_l < r_in) | (rr_l > r_out)
    if external_mask is not None:
        fit_mask |= external_mask

    true_positions = _solve_true_epl_positions(mass_true, src_center_true)
    true_snr = true_src / noise_map
    faint_ci_mask = None
    if spec.get("has_faint_ci") and len(true_positions) >= 2:
        peak_snrs = [
            float(np.max(true_snr[np.hypot(xx - px, yy - py) <= 0.35]))
            for px, py in true_positions
        ]
        ci_idx = int(np.argmin(peak_snrs))
        cx_ci, cy_ci = float(true_positions[ci_idx, 0]), float(true_positions[ci_idx, 1])
        faint_ci_mask = (np.hypot(xx - cx_ci, yy - cy_ci) <= 0.45) & (true_snr > 0.35) & (~fit_mask)

    return {
        "case_id": spec["case_id"],
        "title": spec["title"],
        "lens_sub": lens_sub,
        "noise_map": noise_map,
        "psf": psf,
        "dpix": dpix,
        "fit_mask": fit_mask,
        "external_mask": external_mask,
        "r_in": r_in,
        "r_out": r_out,
        "lens_center": lens_center,
        "true_src": true_src,
        "true_mass_params": mass_true,
        "true_positions": true_positions,
        "source_specs": src_specs,
        "src_center_true": src_center_true,
        "stage_a_medians": stage_a_medians,
        "stage_a_samples": stage_a_samples,
        "stage_a_source_model": stage_a_source_model,
        "faint_ci_mask": faint_ci_mask,
    }


def _circular_annulus_baseline(case: dict[str, Any]) -> np.ndarray:
    valid = ~case["fit_mask"]
    snr = case["lens_sub"] / np.maximum(case["noise_map"], 1e-30)
    sig = (snr > 3.0) & valid
    lbl, _ = label(sig, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lbl.ravel())
    arc = (lbl > 0) & (sizes[lbl] >= 5)
    if not np.any(arc):
        return case["fit_mask"].copy()
    arc = binary_dilation(arc, iterations=1) & valid
    _, _, rr = _coord_grids(snr.shape, case["dpix"], center_xy=case["lens_center"])
    r_in_s = max(0.0, float(np.min(rr[arc])) - 2.0 * case["dpix"])
    r_out_s = float(np.max(rr[arc])) + 2.0 * case["dpix"]
    return ((rr < r_in_s) | (rr > r_out_s)) | case["fit_mask"]


def _snr_arc_mask_baseline(case: dict[str, Any]) -> tuple[np.ndarray, bool]:
    snr = case["lens_sub"] / np.maximum(case["noise_map"], 1e-30)
    raw = np.asarray(arc_mask_from(snr, threshold=3.0, ignor_size=25, ext_size=5, close_size=3), dtype=bool)
    keep = (~raw) & (~case["fit_mask"])
    if int(np.count_nonzero(keep)) < 2:
        return case["fit_mask"].copy(), True
    return ~keep, False


def _source_bbox_from_mask(mask: np.ndarray, case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    xx, yy, _ = _coord_grids(mask.shape, case["dpix"])
    keep = ~mask
    mp = case["stage_a_medians"]
    phys = PhysicalModel(
        lens_mass=[
            SIE(
                theta_E=float(mp["theta_E"]),
                e1=float(mp["e1_mass"]),
                e2=float(mp["e2_mass"]),
                center_x=float(mp["center_x_mass"]),
                center_y=float(mp["center_y_mass"]),
            ),
            Shear(gamma1=float(mp["gamma1"]), gamma2=float(mp["gamma2"])),
        ],
        source_light=[],
        lens_light=[],
    )
    bx_j, by_j = phys.deflection(x=jnp.asarray(xx[keep]), y=jnp.asarray(yy[keep]))
    bx = np.asarray(bx_j, dtype=np.float64)
    by = np.asarray(by_j, dtype=np.float64)
    xmin, xmax = float(np.min(bx)), float(np.max(bx))
    ymin, ymax = float(np.min(by)), float(np.max(by))
    side = max(xmax - xmin, ymax - ymin)
    xc, yc = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    return bx, by, (xc - 0.5 * side, xc + 0.5 * side, yc - 0.5 * side, yc + 0.5 * side)


def _eval_metrics(mask: np.ndarray, annulus_mask: np.ndarray, case: dict[str, Any]) -> dict[str, Any]:
    valid = ~case["fit_mask"]
    assert mask.dtype == bool and np.all((~mask) <= valid)
    n_kept = int(np.count_nonzero(~mask))
    n_ann = max(1, int(np.count_nonzero(~annulus_mask)))
    _, _, (xmin, xmax, ymin, ymax) = _source_bbox_from_mask(mask, case)
    _, _, (ann_xmin, ann_xmax, ann_ymin, ann_ymax) = _source_bbox_from_mask(annulus_mask, case)
    bbox_area = max((xmax - xmin) * (ymax - ymin), 1e-12)
    ann_bbox_area = max((ann_xmax - ann_xmin) * (ann_ymax - ann_ymin), 1e-12)

    ts = case["true_src"]
    tot_flux = float(np.sum(ts[valid]))
    rec = float(np.sum(ts[~mask]) / max(tot_flux, 1e-12))
    ci_rec = float("nan")
    if case["faint_ci_mask"] is not None:
        ci_m = case["faint_ci_mask"]
        ci_rec = float(np.sum(ts[ci_m & (~mask)]) / max(float(np.sum(ts[ci_m])), 1e-12))
    return {
        "n_kept": n_kept,
        "area_ratio": n_kept / float(n_ann),
        "bbox_ratio": bbox_area / ann_bbox_area,
        "bbox_side": xmax - xmin,
        "true_rec": rec,
        "ci_rec": ci_rec,
    }


def run_gallery(out_dir: Path, case_filter: list[str] | None = None) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Run synthetic stress cases and save ``stress_gallery.png`` and ``source_bbox_comparison.png``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_stress_specs()
    if case_filter:
        wanted = set(case_filter)
        specs = [s for s in specs if s["case_id"] in wanted]
        if not specs:
            raise ValueError(f"No matching cases for filter {case_filter}")

    cases = [simulate_case(spec, seed=5100 + i) for i, spec in enumerate(specs)]
    records: list[dict[str, Any]] = []

    n_rows = len(cases)
    fig, axes = plt.subplots(n_rows, 4, figsize=(13.5, 2.9 * n_rows), squeeze=False)
    col_titles = ["True S/N (+True EPL Pos)", "Circular Annulus", "arc_mask_from (SNR>3)", "build_lensed_arc_mask"]

    for r_idx, case in enumerate(cases):
        m_ann = _circular_annulus_baseline(case)
        m_snr, snr_fb = _snr_arc_mask_baseline(case)
        m_auto, auto_info = build_lensed_arc_mask(
            case["lens_sub"], case["noise_map"], case["psf"],
            fit_mask=case["fit_mask"], dpix=case["dpix"], lens_center=case["lens_center"],
            mass_params=case["stage_a_medians"], posterior_samples=case["stage_a_samples"],
            source_model=case["stage_a_source_model"], r_in=case["r_in"], r_out=case["r_out"],
            return_info=True,
        )
        auto_mode = auto_info["diagnostics"]["mode"]
        metrics = {
            "annulus": _eval_metrics(m_ann, m_ann, case),
            "arc_mask_from": _eval_metrics(m_snr, m_ann, case),
            "auto_mask": _eval_metrics(m_auto, m_ann, case),
        }
        records.append({"case_id": case["case_id"], "auto_mode": auto_mode, "snr_fallback": snr_fb, **metrics})

        ny, nx = case["lens_sub"].shape
        ext = [-nx * case["dpix"] / 2.0, nx * case["dpix"] / 2.0, -ny * case["dpix"] / 2.0, ny * case["dpix"] / 2.0]
        valid = ~case["fit_mask"]
        snr = case["lens_sub"] / case["noise_map"]
        tsnr = case["true_src"] / case["noise_map"]
        cx, cy = case["lens_center"]

        ax0 = axes[r_idx, 0]
        ax0.imshow(tsnr, origin="lower", extent=ext, cmap="magma", vmin=0.0, vmax=max(5.0, float(np.percentile(tsnr, 99.5))))
        if len(case["true_positions"]) > 0:
            ax0.plot(case["true_positions"][:, 0], case["true_positions"][:, 1], "wx", ms=5.0, mew=1.2)
        ax0.set_ylabel(case["title"], fontsize=8.5, fontweight="bold")

        for c_idx, (label_key, mask_arr, extra_tag) in enumerate(
            [("annulus", m_ann, ""), ("arc_mask_from", m_snr, " [fallback]" if snr_fb else ""), ("auto_mask", m_auto, f" [{auto_mode.split('_')[0]}]")],
            start=1,
        ):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.where(valid, snr, np.nan), origin="lower", extent=ext, cmap="RdBu_r", vmin=-3.5, vmax=max(5.0, float(np.nanpercentile(snr[valid], 99.5))))
            kept = (~mask_arr).astype(float)
            if np.any(kept > 0.5):
                ax.contour(kept, levels=[0.5], origin="lower", extent=ext, colors="cyan", linewidths=1.35)
            ax.imshow(np.where(mask_arr & valid, 0.4, np.nan), origin="lower", extent=ext, cmap="gray", vmin=0.0, vmax=1.0, alpha=0.35)
            if len(case["true_positions"]) > 0:
                ax.plot(case["true_positions"][:, 0], case["true_positions"][:, 1], "kx", ms=4.5, mew=1.0)
            mt = metrics[label_key]
            txt = f"A={mt['area_ratio']:.2f}x B={mt['bbox_ratio']:.2f}x{extra_tag}\nRec={mt['true_rec']:.3f}"
            if np.isfinite(mt["ci_rec"]):
                txt += f" CI={mt['ci_rec']:.2f}"
            ax.text(0.03, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, lw=0.4))

        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.add_patch(Circle((cx, cy), case["r_in"], fill=False, edgecolor="red", lw=0.85))
            ax.add_patch(Circle((cx, cy), case["r_out"], fill=False, edgecolor="white", ls="--", lw=0.7))
            if case["external_mask"] is not None:
                ax.contour(case["external_mask"].astype(float), levels=[0.5], origin="lower", extent=ext, colors="orange", linewidths=0.8)
            ax.set_xlim(-2.2, 2.2)
            ax.set_ylim(-2.2, 2.2)
            ax.tick_params(labelsize=7)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold")

    fig.suptitle("Auto Mask Synthetic Stress Gallery (cyan = kept mask, white/black x = true EPL positions)", fontsize=11.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    gallery_path = out_dir / "stress_gallery.png"
    plt.savefig(gallery_path, dpi=135, bbox_inches="tight")
    plt.close(fig)

    # Source-plane bbox comparison across up to 4 representative cases
    preferred = ["offcenter_double_faint_ci", "high_ellipticity_ring", "cusp_triplet", "core_and_contaminant_stress"]
    by_id = {c["case_id"]: (c, r) for c, r in zip(cases, records)}
    chosen = [by_id[k] for k in preferred if k in by_id] or list(zip(cases, records))[:4]

    fig2, axes2 = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 4.0), squeeze=False)
    for idx, (case, rec) in enumerate(chosen):
        ax = axes2[0, idx]
        m_ann = _circular_annulus_baseline(case)
        m_auto = build_lensed_arc_mask(
            case["lens_sub"], case["noise_map"], case["psf"],
            fit_mask=case["fit_mask"], dpix=case["dpix"], lens_center=case["lens_center"],
            mass_params=case["stage_a_medians"], posterior_samples=case["stage_a_samples"],
            source_model=case["stage_a_source_model"], r_in=case["r_in"], r_out=case["r_out"],
        )
        bx_ann, by_ann, ann_box = _source_bbox_from_mask(m_ann, case)
        bx_auto, by_auto, auto_box = _source_bbox_from_mask(m_auto, case)

        # True source-plane image on combined bbox
        all_min = min(ann_box[0], ann_box[2], auto_box[0], auto_box[2]) - 0.1
        all_max = max(ann_box[1], ann_box[3], auto_box[1], auto_box[3]) + 0.1
        gx = np.linspace(all_min, all_max, 80)
        gxx, gyy = np.meshgrid(gx, gx, indexing="xy")
        src_plane = np.zeros_like(gxx)
        for sp in case["source_specs"]:
            src_plane += np.asarray(SersicEllipse(**sp).light(x=jnp.asarray(gxx), y=jnp.asarray(gyy)), dtype=np.float64)

        ax.imshow(src_plane, origin="lower", extent=[all_min, all_max, all_min, all_max], cmap="magma")
        ax.scatter(bx_ann[::3], by_ann[::3], s=3, color="#cccccc", alpha=0.25, label="Annulus rays")
        ax.scatter(bx_auto[::2], by_auto[::2], s=4, color="cyan", alpha=0.45, label="Auto-mask rays")
        ax.add_patch(Rectangle((ann_box[0], ann_box[2]), ann_box[1] - ann_box[0], ann_box[3] - ann_box[2],
                               fill=False, edgecolor="white", ls="--", lw=1.3, label=f"Annulus box ({ann_box[1]-ann_box[0]:.2f}\")"))
        ax.add_patch(Rectangle((auto_box[0], auto_box[2]), auto_box[1] - auto_box[0], auto_box[3] - auto_box[2],
                               fill=False, edgecolor="cyan", ls="-", lw=1.8, label=f"Auto-mask box ({auto_box[1]-auto_box[0]:.2f}\")"))
        ax.set_title(f"{case['title']}\nBBox Area={rec['auto_mask']['bbox_ratio']:.2f}x Annulus", fontsize=8.8, fontweight="bold")
        ax.set_xlabel(r"$\beta_x$ (arcsec)")
        if idx == 0:
            ax.set_ylabel(r"$\beta_y$ (arcsec)")
        ax.legend(loc="lower right", fontsize=6.8, framealpha=0.82)

    fig2.suptitle("Source-Plane BBox Compression: Circular Annulus vs build_lensed_arc_mask", fontsize=11.0, fontweight="bold")
    plt.tight_layout()
    bbox_path = out_dir / "source_bbox_comparison.png"
    plt.savefig(bbox_path, dpi=135, bbox_inches="tight")
    plt.close(fig2)

    print("\n=== Synthetic Stress Gallery Summary ===")
    for rec in records:
        print(
            f"  {rec['case_id']:28s} | mode={rec['auto_mode']:25s} | "
            f"A={rec['auto_mask']['area_ratio']:.2f}x BBox={rec['auto_mask']['bbox_ratio']:.2f}x "
            f"Rec={rec['auto_mask']['true_rec']:.3f} (Annulus={rec['annulus']['true_rec']:.3f}) "
            f"CI={rec['auto_mask']['ci_rec']:.2f}"
        )
    return gallery_path, bbox_path, records


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic stress-test gallery for build_lensed_arc_mask.")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory for gallery PNGs.")
    p.add_argument("--cases", nargs="*", default=None, help="Optional subset of case_ids to run.")
    args = p.parse_args()
    jax.config.update("jax_default_matmul_precision", "float32")
    run_gallery(args.out_dir, args.cases)


if __name__ == "__main__":
    main()
