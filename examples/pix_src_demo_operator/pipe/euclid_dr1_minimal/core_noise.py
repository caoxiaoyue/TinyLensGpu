"""Geometry masks, core noise-map rescaling (Scheme 3), and QA diagnostics.

Implements the brightness-proportional MLE systematic-error model for the
lens core (``r < r_core``) plus an outlier safety cap, ensuring that subtle
central lens-light/PSF residuals cannot bias shallow EPL slopes (``gamma < 2``)
in Stage-F while preserving the full ``[0, r_out]`` circle to anchor joint
Double-Sersic linear intensities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.optimize import minimize_scalar


def coordinate_grids(
    image_shape: tuple[int, int],
    dpix: float,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xx, yy, rr)`` in arcsec relative to ``center_xy``."""
    ny, nx = image_shape
    cx, cy = float(center_xy[0]), float(center_xy[1])
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix - cy
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix - cx
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.hypot(xx, yy)
    return xx, yy, rr


def make_circular_mask(
    image_shape: tuple[int, int],
    dpix: float,
    radius_arcsec: float,
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    external_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask where ``True`` marks pixels excluded from the fit."""
    _, _, rr = coordinate_grids(image_shape, dpix, center_xy=center_xy)
    mask = rr > float(radius_arcsec)
    if external_mask is not None:
        mask = mask | np.asarray(external_mask, dtype=bool)
    return mask


def make_annular_mask(
    image_shape: tuple[int, int],
    dpix: float,
    r_in_arcsec: float,
    r_out_arcsec: float,
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    external_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask keeping only ``r_in <= r <= r_out`` (``True`` = excluded)."""
    _, _, rr = coordinate_grids(image_shape, dpix, center_xy=center_xy)
    mask = (rr < float(r_in_arcsec)) | (rr > float(r_out_arcsec))
    if external_mask is not None:
        mask = mask | np.asarray(external_mask, dtype=bool)
    return mask


def adaptive_inner_radius(
    theta_e_arcsec: float,
    *,
    r_in_max: float = 0.30,
    r_in_min: float = 0.15,
    theta_e_fraction: float = 0.35,
) -> float:
    """Choose a safe core radius that avoids cutting small-theta_E counter-images."""
    return float(np.clip(theta_e_fraction * float(theta_e_arcsec), r_in_min, r_in_max))


def arc_seed_radii(residual, noise_map, fit_mask, dpix, center_xy):
    """Find a padded radial envelope of significant connected arc residuals."""
    significant = (residual / noise_map > 3.0) & ~fit_mask
    labels, _ = label(significant, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    arc = (labels > 0) & (sizes[labels] >= 5)
    if not np.any(arc):
        raise ValueError(
            "No source arc seed above S/N 3 with at least five connected pixels. "
            "Inspect the lens subtraction or set --seed-r-in and --seed-r-out."
        )
    arc = binary_dilation(arc, iterations=1) & ~fit_mask
    _, _, radius = coordinate_grids(residual.shape, dpix, center_xy)
    return max(0.0, float(radius[arc].min()) - 2 * dpix), float(radius[arc].max()) + 2 * dpix


def build_core_rescaled_noise_map(
    image_data: np.ndarray,
    noise_map: np.ndarray,
    model_lens: np.ndarray,
    model_source: np.ndarray,
    center_xy: tuple[float, float],
    dpix: float,
    r_core: float,
    *,
    exclude_mask: np.ndarray | None = None,
    chi2_trigger: float = 1.5,
    max_sigma_trigger: float = 3.5,
    f_sys_max: float = 0.20,
    k_cap: float = 1.5,
    taper_start_frac: float = 0.7,
    qa_warn_f_sys: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rescale core noise via brightness-proportional MLE + outlier safety cap.

    Only pixels strictly inside ``r < r_core`` (and not excluded by
    ``exclude_mask``) can be modified; pixels at ``r >= r_core`` are preserved
    bit-for-bit identical to ``noise_map``.
    """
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
            "triggered": False,
            "f_sys": 0.0,
            "r_core": float(r_core),
            "n_core": 0,
            "n_outlier_capped": 0,
            "chi2_core_before": 0.0,
            "chi2_core_after": 0.0,
            "max_z_before": 0.0,
            "max_z_after": 0.0,
            "qa_core_warning": False,
        }

    z0 = np.abs(res[core]) / noise_map[core]
    chi2_before = float(np.mean(z0 ** 2))
    max_z_before = float(np.max(z0))

    # 1. Silent gating: leave clean cores completely untouched.
    if chi2_before <= chi2_trigger and max_z_before <= max_sigma_trigger:
        return noise_map.copy(), {
            "triggered": False,
            "f_sys": 0.0,
            "r_core": float(r_core),
            "n_core": int(core.sum()),
            "n_outlier_capped": 0,
            "chi2_core_before": chi2_before,
            "chi2_core_after": chi2_before,
            "max_z_before": max_z_before,
            "max_z_after": max_z_before,
            "qa_core_warning": False,
        }

    # 2. Smooth cosine radial taper w(r): 1 inside taper_start_frac*r_core -> 0 at r_core.
    r_flat = float(taper_start_frac) * float(r_core)
    t = np.clip((rr - r_flat) / max(float(r_core) - r_flat, 1.0e-6), 0.0, 1.0)
    w = 0.5 * (1.0 + np.cos(np.pi * t))
    w = np.where(core, w, 0.0)

    lens_pos = np.maximum(model_lens, 0.0)
    r_c = res[core]
    s0_c = noise_map[core]
    lw_c = (w * lens_pos)[core]

    # 3. 1D MLE for brightness-proportional systematic fraction f_sys.
    if np.any(lw_c > 0.0):
        def neg_log_like(f: float) -> float:
            var = s0_c ** 2 + (f * lw_c) ** 2
            return 0.5 * float(np.sum((r_c ** 2) / var + np.log(var)))

        opt = minimize_scalar(neg_log_like, bounds=(0.0, float(f_sys_max)), method="bounded")
        f_sys = float(opt.x)
    else:
        f_sys = 0.0

    noise_new = np.sqrt(noise_map ** 2 + (f_sys * w * lens_pos) ** 2)

    # 4. Outlier safety cap for off-center dust lanes / bad core pixels.
    outlier = core & (np.abs(res) > float(k_cap) * noise_new)
    noise_new = np.where(outlier, np.abs(res) / float(k_cap), noise_new)

    z_after = np.abs(res[core]) / noise_new[core]
    chi2_after = float(np.mean(z_after ** 2))
    max_z_after = float(np.max(z_after))

    info = {
        "triggered": True,
        "f_sys": f_sys,
        "r_core": float(r_core),
        "n_core": int(core.sum()),
        "n_outlier_capped": int(outlier.sum()),
        "chi2_core_before": chi2_before,
        "chi2_core_after": chi2_after,
        "max_z_before": max_z_before,
        "max_z_after": max_z_after,
        "qa_core_warning": bool(f_sys >= qa_warn_f_sys),
    }
    return noise_new, info
