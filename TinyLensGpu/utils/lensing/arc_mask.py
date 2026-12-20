"""Physics-guided and safeguarded lensed-arc mask builder.

This module implements :func:`build_lensed_arc_mask`, a pure NumPy/SciPy
automated masking tool for pixelized strong-lens source reconstruction.
It combines:

1. Variance-weighted dual-scale PSF matched filtering with dual-threshold
   hysteresis and integrated-cluster SNR filtering.
2. Stage-A posterior-ensemble source-plane clustering and pre-image selection
   using vectorized SIE + external shear (+ optional LOS SIS) ray-tracing.
3. Four-fold physics self-consistency checks with automatic fallback to a
   coverage-regularized off-center elliptical annulus when Stage-A mass models
   are absent or inconsistent with the observed arc light.

All masks follow the TinyLensGpu convention where ``True`` marks **excluded**
pixels and ``False`` marks **kept** pixels, strictly satisfying
``(~mask) <= (~fit_mask)``.
"""

from __future__ import annotations

from collections.abc import Mapping
import time
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, label as _label
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

__all__ = ["build_lensed_arc_mask", "build_position_guided_annular_mask"]

_SCATTER_RATIO_HARD_LIMIT = 0.42
_SCATTER_RATIO_COND_LIMIT = 0.30
_SCATTER_THETA_E_FLOOR = 0.85


# ---------------------------------------------------------------------------
# General helpers & input validation
# ---------------------------------------------------------------------------
def _label_components(image: np.ndarray, structure: np.ndarray) -> tuple[np.ndarray, int]:
    # Without an output buffer scipy returns (labels, count), not just count.
    result = _label(image, structure=structure)
    if not isinstance(result, tuple):
        raise RuntimeError('Expected a label array and component count')
    return result


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-serializable values."""
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _coordinate_grids(
    image_shape: tuple[int, int],
    dpix: float,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xx, yy, rr)`` in arcsec relative to ``center_xy``."""
    ny, nx = int(image_shape[0]), int(image_shape[1])
    cx, cy = float(center_xy[0]), float(center_xy[1])
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * float(dpix) - cy
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * float(dpix) - cx
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return xx, yy, np.hypot(xx, yy)


def _validate_inputs(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    psf_kernel: np.ndarray,
    fit_mask: np.ndarray | None,
    dpix: float,
    lens_center: tuple[float, float],
    max_draws: int,
    p_thresh: float,
    source_quantile: float,
    psf_dilate_sigma: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float],
]:
    """Validate shapes, types, and scalar hyperparameters."""
    sub = np.asarray(lens_sub, dtype=np.float64)
    noise = np.asarray(noise_map, dtype=np.float64)
    psf = np.asarray(psf_kernel, dtype=np.float64)

    if sub.ndim != 2 or sub.shape[0] < 2 or sub.shape[1] < 2:
        raise ValueError(f"lens_sub must be a 2D array with shape >= (2, 2); got {sub.shape}.")
    if noise.shape != sub.shape:
        raise ValueError(f"noise_map shape {noise.shape} must match lens_sub shape {sub.shape}.")
    if psf.ndim != 2 or psf.size == 0:
        raise ValueError(f"psf_kernel must be a non-empty 2D array; got shape {psf.shape}.")

    if fit_mask is None:
        fmask = np.zeros(sub.shape, dtype=bool)
    else:
        fmask = np.asarray(fit_mask, dtype=bool)
        if fmask.shape != sub.shape:
            raise ValueError(f"fit_mask shape {fmask.shape} must match lens_sub shape {sub.shape}.")

    if not np.isfinite(dpix) or float(dpix) <= 0.0:
        raise ValueError(f"dpix must be finite and positive; got {dpix!r}.")
    if len(lens_center) != 2:
        raise ValueError(f"lens_center must be a 2-element (x, y) sequence; got {lens_center!r}.")
    lc = (float(lens_center[0]), float(lens_center[1]))
    if not (np.isfinite(lc[0]) and np.isfinite(lc[1])):
        raise ValueError(f"lens_center entries must be finite; got {lens_center!r}.")

    if int(max_draws) < 1:
        raise ValueError(f"max_draws must be >= 1; got {max_draws!r}.")
    if not np.isfinite(p_thresh) or not (0.0 < float(p_thresh) <= 1.0):
        raise ValueError(f"p_thresh must lie in (0, 1]; got {p_thresh!r}.")
    if not np.isfinite(source_quantile) or not (0.5 <= float(source_quantile) <= 1.0):
        raise ValueError(f"source_quantile must lie in [0.5, 1.0]; got {source_quantile!r}.")
    if not np.isfinite(psf_dilate_sigma) or float(psf_dilate_sigma) <= 0.0:
        raise ValueError(f"psf_dilate_sigma must be finite and positive; got {psf_dilate_sigma!r}.")

    return sub, noise, psf, fmask, lc


def _infer_annulus_bounds(
    shape: tuple[int, int],
    dpix: float,
    lens_center: tuple[float, float],
    fit_mask: np.ndarray,
    r_in: float | None,
    r_out: float | None,
) -> tuple[float, float]:
    """Infer radial annulus bounds relative to ``lens_center`` when omitted."""
    valid = ~fit_mask
    _, _, rr = _coordinate_grids(shape, dpix, center_xy=lens_center)
    if r_in is None:
        r_in_val = float(np.min(rr[valid])) if np.any(valid) else 0.0
    else:
        r_in_val = float(r_in)
    if r_out is None:
        r_out_val = float(np.max(rr[valid])) if np.any(valid) else 0.5 * min(shape) * float(dpix)
    else:
        r_out_val = float(r_out)
    if not (np.isfinite(r_in_val) and np.isfinite(r_out_val)) or r_in_val < 0.0 or r_out_val <= r_in_val:
        raise ValueError(f"Invalid radial bounds: r_in={r_in_val}, r_out={r_out_val}.")
    return r_in_val, r_out_val


def _finalize_mask(
    keep_mask: np.ndarray,
    fit_mask: np.ndarray,
    *,
    score_map: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Clip ``keep_mask`` to ``~fit_mask`` and guarantee >= 2 kept pixels when possible."""
    fmask = np.asarray(fit_mask, dtype=bool)
    valid = ~fmask
    kept = np.asarray(keep_mask, dtype=bool) & valid
    used_min_fallback = False

    n_valid = int(np.count_nonzero(valid))
    if int(np.count_nonzero(kept)) < 2 and n_valid >= 2:
        k = min(9, n_valid)
        ys, xs = np.where(valid)
        score = score_map if score_map is not None else np.zeros(fmask.shape, dtype=np.float64)
        vals = np.where(np.isfinite(score[ys, xs]), score[ys, xs], -1e30)
        top_idx = np.argpartition(vals, -k)[-k:]
        kept = np.zeros(fmask.shape, dtype=bool)
        kept[ys[top_idx], xs[top_idx]] = True
        kept &= valid
        used_min_fallback = True
    elif int(np.count_nonzero(kept)) < 2 and n_valid > 0:
        kept = valid.copy()
        used_min_fallback = True

    mask = (~kept) | fmask
    return np.asarray(mask, dtype=bool), used_min_fallback


# ---------------------------------------------------------------------------
# Stage-A parameter handling & vectorized SIE + Shear + LOS SIS ray-tracing
# ---------------------------------------------------------------------------
def _validate_mass_dict(
    raw: Mapping[str, Any] | None,
    lens_center: tuple[float, float],
    r_out: float,
    los_config: Mapping[str, Any] | None = None,
) -> dict[str, float] | None:
    """Validate and normalize one SIE + Shear (+ optional LOS SIS) parameter dict."""
    if not isinstance(raw, Mapping) or "theta_E" not in raw:
        return None
    try:
        theta_e = float(raw["theta_E"])
        e1 = float(raw.get("e1_mass", raw.get("e1", 0.0)))
        e2 = float(raw.get("e2_mass", raw.get("e2", 0.0)))
        cx = float(raw.get("center_x_mass", raw.get("center_x", lens_center[0])))
        cy = float(raw.get("center_y_mass", raw.get("center_y", lens_center[1])))
        g1 = float(raw.get("gamma1", 0.0))
        g2 = float(raw.get("gamma2", 0.0))
    except (TypeError, ValueError):
        return None

    if not all(np.isfinite((theta_e, e1, e2, cx, cy, g1, g2))):
        return None
    if not (0.05 <= theta_e <= 15.0):
        return None
    if np.hypot(e1, e2) >= 0.99 or np.hypot(g1, g2) >= 0.80:
        return None
    if np.hypot(cx, cy) > max(5.0, 2.5 * float(r_out)):
        return None

    out: dict[str, float] = {
        "theta_E": theta_e,
        "e1_mass": e1,
        "e2_mass": e2,
        "center_x_mass": cx,
        "center_y_mass": cy,
        "gamma1": g1,
        "gamma2": g2,
    }

    if "center_x_src" in raw and "center_y_src" in raw:
        try:
            sx, sy = float(raw["center_x_src"]), float(raw["center_y_src"])
            if np.isfinite(sx) and np.isfinite(sy):
                out["center_x_src"] = sx
                out["center_y_src"] = sy
        except (TypeError, ValueError):
            pass

    theta_e_los = raw.get("theta_E_los")
    if theta_e_los is not None:
        try:
            te_l = float(theta_e_los)
            default_los = (los_config or {}).get("center", (0.0, 0.0))
            cx_l = float(raw.get("center_x_los", default_los[0]))
            cy_l = float(raw.get("center_y_los", default_los[1]))
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(te_l) and np.isfinite(cx_l) and np.isfinite(cy_l)):
            return None
        if not (0.0 <= te_l <= 5.0):
            return None
        out["theta_E_los"] = te_l
        out["center_x_los"] = cx_l
        out["center_y_los"] = cy_l

    return out


def _as_1d_float_array(arr: Any, expected_len: int | None = None) -> np.ndarray | None:
    """Return a non-empty 1D numeric float64 array (matching length if given), else ``None``."""
    try:
        a = np.asarray(arr)
    except (TypeError, ValueError):
        return None
    if a.ndim != 1 or a.size == 0:
        return None
    if expected_len is not None and a.size != expected_len:
        return None
    if np.issubdtype(a.dtype, np.bool_) or not np.issubdtype(a.dtype, np.number):
        return None
    return np.asarray(a, dtype=np.float64)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median of finite positive-weight entries in a 1D vector."""
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(ok):
        return float("nan")
    v_ok = values[ok]
    w_ok = weights[ok]
    order = np.argsort(v_ok)
    s = v_ok[order]
    cdf = np.cumsum(w_ok[order])
    cdf = cdf / cdf[-1]
    return float(np.interp(0.5, cdf, s))


def _stratified_weighted_indices(
    weights: np.ndarray,
    max_draws: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return normalized weights and stratified CDF resampling indices, or ``None`` if empty."""
    w = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return None
    w = w / w_sum

    k = min(int(max_draws), w.size)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = (np.arange(k, dtype=np.float64) + 0.5) / float(k)
    idxs = np.clip(np.searchsorted(cdf, u, side="right"), 0, w.size - 1)
    return w, idxs


def _coerce_posterior_mapping(
    posterior_samples: Any,
    max_draws: int,
) -> tuple[dict[str, np.ndarray] | None, dict[str, float] | None]:
    """Normalize dict (weighted or unweighted) or duck-typed StagePosterior into ``(sample_dict, median_dict)``."""
    if posterior_samples is None:
        return None, None
    if isinstance(posterior_samples, Mapping):
        raw = {str(k): v for k, v in posterior_samples.items()}
        if "weights" not in raw:
            if "theta_E" not in raw:
                return None, None
            theta_arr = _as_1d_float_array(raw["theta_E"])
            if theta_arr is None:
                return None, None
            n_total = theta_arr.size
            sample_dict: dict[str, np.ndarray] = {}
            med_dict: dict[str, float] = {}
            for key, arr in raw.items():
                vals = _as_1d_float_array(arr, expected_len=n_total)
                if vals is None:
                    continue
                sample_dict[key] = vals
                finite = vals[np.isfinite(vals)]
                med_dict[key] = float(np.median(finite)) if finite.size > 0 else float("nan")
            return sample_dict, med_dict
        weights = _as_1d_float_array(raw["weights"])
        if weights is None:
            raise ValueError("posterior_samples['weights'] must be a non-empty 1D numeric array.")
        resampled = _stratified_weighted_indices(weights, max_draws)
        if resampled is None:
            return None, None
        w, idxs = resampled
        sample_dict = {}
        med_dict = {}
        for key, arr in raw.items():
            if key == "weights":
                continue
            vals = _as_1d_float_array(arr, expected_len=w.size)
            if vals is not None:
                sample_dict[key] = vals[idxs].copy()
                med_dict[key] = _weighted_median(vals, w)
        if not sample_dict:
            raise ValueError(
                "Weighted posterior_samples mapping has no 1D parameter arrays matching weights length."
            )
        return sample_dict, med_dict

    required_attrs = ("samples", "weights", "param_names")
    if all(hasattr(posterior_samples, attr) for attr in required_attrs):
        samples = np.asarray(posterior_samples.samples, dtype=np.float64)
        weights = np.asarray(posterior_samples.weights, dtype=np.float64)
        names = [str(n) for n in posterior_samples.param_names]
        if samples.ndim != 2 or weights.ndim != 1 or samples.shape[0] != weights.size:
            raise ValueError("StagePosterior-like samples/weights have inconsistent shapes.")
        if samples.shape[1] != len(names) or samples.shape[0] == 0:
            raise ValueError("StagePosterior-like param_names length does not match samples columns.")
        resampled = _stratified_weighted_indices(weights, max_draws)
        if resampled is None:
            return None, None
        w, idxs = resampled
        sample_dict = {name: samples[idxs, col].copy() for col, name in enumerate(names)}
        med_dict = {name: _weighted_median(samples[:, col], w) for col, name in enumerate(names)}
        return sample_dict, med_dict

    raise TypeError(
        "posterior_samples must be a Mapping, a StagePosterior-like object "
        "(with samples/weights/param_names), or None."
    )


def _extract_posterior_draws(
    mass_params: Mapping[str, float] | None,
    posterior_samples: Any,
    lens_center: tuple[float, float],
    r_out: float,
    los_config: Mapping[str, Any] | None,
    max_draws: int,
) -> tuple[dict[str, float] | None, list[dict[str, float]]]:
    """Extract validated median mass dict and up to ``max_draws`` posterior draws."""
    samples, inferred_med = _coerce_posterior_mapping(posterior_samples, max_draws)
    med = _validate_mass_dict(
        mass_params if mass_params is not None else inferred_med,
        lens_center,
        r_out,
        los_config,
    )

    if not isinstance(samples, Mapping) or "theta_E" not in samples:
        return med, ([med] if med is not None else [])

    theta_arr = np.asarray(samples["theta_E"], dtype=np.float64)
    if theta_arr.ndim != 1 or theta_arr.size == 0:
        return med, ([med] if med is not None else [])

    n_total = theta_arr.size
    k = min(int(max_draws), n_total)
    indices = np.unique(np.round(np.linspace(0, n_total - 1, k)).astype(int))
    fallback = med or {}
    fallback_keys = (
        "e1_mass",
        "e2_mass",
        "center_x_mass",
        "center_y_mass",
        "gamma1",
        "gamma2",
        "theta_E_los",
        "center_x_los",
        "center_y_los",
    )

    draws: list[dict[str, float]] = []
    for idx in indices:
        raw_draw: dict[str, Any] = {}
        for key, arr in samples.items():
            a = _as_1d_float_array(arr, expected_len=n_total)
            if a is not None:
                raw_draw[key] = float(a[idx])
        for fb_key in fallback_keys:
            if fb_key not in raw_draw and fb_key in fallback:
                raw_draw[fb_key] = fallback[fb_key]
        valid_draw = _validate_mass_dict(raw_draw, lens_center, r_out, los_config)
        if valid_draw is not None:
            draws.append(valid_draw)

    if not draws and med is not None:
        draws = [med]
    return med, draws


def _ray_trace_batch(
    x: np.ndarray,
    y: np.ndarray,
    mass_draws: list[dict[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized float64 SIE + Shear (+ optional LOS SIS) deflection mapping."""
    x_1d = np.ravel(np.asarray(x, dtype=np.float64))[None, :]
    y_1d = np.ravel(np.asarray(y, dtype=np.float64))[None, :]

    theta_e = np.array([d["theta_E"] for d in mass_draws], dtype=np.float64)[:, None]
    e1 = np.array([d["e1_mass"] for d in mass_draws], dtype=np.float64)[:, None]
    e2 = np.array([d["e2_mass"] for d in mass_draws], dtype=np.float64)[:, None]
    cx = np.array([d["center_x_mass"] for d in mass_draws], dtype=np.float64)[:, None]
    cy = np.array([d["center_y_mass"] for d in mass_draws], dtype=np.float64)[:, None]
    g1 = np.array([d["gamma1"] for d in mass_draws], dtype=np.float64)[:, None]
    g2 = np.array([d["gamma2"] for d in mass_draws], dtype=np.float64)[:, None]

    c2 = e1 ** 2 + e2 ** 2
    phi = 0.5 * np.arctan2(np.where(c2 == 0.0, 0.0, e2), np.where(c2 == 0.0, 1.0, e1))
    c = np.minimum(np.sqrt(np.maximum(c2, np.finfo(np.float64).tiny)), 0.9999)
    q = (1.0 - c) / (1.0 + c)

    pa = phi - np.pi / 2.0
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    dx = x_1d - cx
    dy = y_1d - cy
    x_rot = dx * cos_pa + dy * sin_pa
    y_rot = -dx * sin_pa + dy * cos_pa

    r_rot = np.hypot(x_rot, y_rot)
    ang_rot = np.arctan2(y_rot, x_rot)
    r_safe = np.where(r_rot < 1e-5, 1e-5, r_rot)
    x_new = r_safe * np.cos(ang_rot)
    y_new = r_safe * np.sin(ang_rot)

    # Near-circular series expansion matches TinyLensGpu SIE behavior.
    eps_sqrt = float(np.sqrt(np.finfo(np.float64).eps))
    use_series = (1.0 - q) <= eps_sqrt

    ang_c = np.arctan2(dy, dx)
    u = np.cos(ang_c)
    v = np.sin(ang_c)
    ax_series = theta_e * (u + e1 * (-u + 2.0 * u ** 3 / 3.0) - e2 * (2.0 * v ** 3 / 3.0))
    ay_series = theta_e * (v + e1 * (v - 2.0 * v ** 3 / 3.0) - e2 * (2.0 * u ** 3 / 3.0))

    q_ell = np.where(use_series, 1.0 - eps_sqrt, q)
    qfact = np.sqrt(1.0 / q_ell - q_ell)
    psi = np.clip(np.sqrt(1.0 / q_ell ** 2 - 1.0) * x_new / r_safe, -1e10, 1e10)
    phi_arg = np.clip(np.sqrt(1.0 - q_ell ** 2) * y_new / r_safe, -1.0 + 1e-8, 1.0 - 1e-8)
    ax_local = np.arcsinh(psi) / qfact * theta_e
    ay_local = np.arcsin(phi_arg) / qfact * theta_e
    ax_ell = ax_local * cos_pa - ay_local * sin_pa
    ay_ell = ax_local * sin_pa + ay_local * cos_pa

    ax = np.where(use_series, ax_series, ax_ell) + g1 * x_1d + g2 * y_1d
    ay = np.where(use_series, ay_series, ay_ell) + g2 * x_1d - g1 * y_1d

    te_los = np.array([d.get("theta_E_los", 0.0) for d in mass_draws], dtype=np.float64)[:, None]
    if np.any(te_los != 0.0):
        cx_l = np.array([d.get("center_x_los", 0.0) for d in mass_draws], dtype=np.float64)[:, None]
        cy_l = np.array([d.get("center_y_los", 0.0) for d in mass_draws], dtype=np.float64)[:, None]
        dxl, dyl = x_1d - cx_l, y_1d - cy_l
        rl_safe = np.maximum(np.hypot(dxl, dyl), 1e-5)
        ax = ax + dxl * (te_los / rl_safe)
        ay = ay + dyl * (te_los / rl_safe)

    return x_1d - ax, y_1d - ay


def _caustic_center(mass_params: dict[str, float]) -> tuple[float, float]:
    """Approximate center of the tangential caustic in the source plane."""
    cx, cy = mass_params["center_x_mass"], mass_params["center_y_mass"]
    g1, g2 = mass_params["gamma1"], mass_params["gamma2"]
    bx_c = cx - (g1 * cx + g2 * cy)
    by_c = cy - (g2 * cx - g1 * cy)
    te_los = mass_params.get("theta_E_los", 0.0)
    if te_los != 0.0:
        dxl = cx - mass_params.get("center_x_los", 0.0)
        dyl = cy - mass_params.get("center_y_los", 0.0)
        rl = max(np.hypot(dxl, dyl), 1e-5)
        bx_c -= te_los * dxl / rl
        by_c -= te_los * dyl / rl
    return float(bx_c), float(by_c)


# ---------------------------------------------------------------------------
# Multi-scale PSF matched filter & hysteresis arc detection
# ---------------------------------------------------------------------------
def _estimate_psf_sigma_pix(psf: np.ndarray) -> float:
    p = np.maximum(np.asarray(psf, dtype=np.float64), 0.0)
    s = float(np.sum(p))
    if s <= 0.0:
        return 0.8
    p = p / s
    ny, nx = p.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x0 = float(np.sum(xx * p))
    y0 = float(np.sum(yy * p))
    var = float(np.sum(((xx - x0) ** 2 + (yy - y0) ** 2) * p))
    return float(np.clip(np.sqrt(0.5 * max(var, 0.0)), 0.4, 5.0))


def _gaussian_kernel_2d(sigma_pix: float) -> np.ndarray:
    half = max(2, int(np.ceil(3.0 * sigma_pix)))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    k = np.exp(-0.5 * (xx ** 2 + yy ** 2) / max(sigma_pix, 1e-3) ** 2)
    return k / np.sum(k)


def _compute_multiscale_mf(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    psf_kernel: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Compute variance-weighted 2-scale PSF matched filter maps ``(z_ms, z_psf, sigma_psf, valid)``."""
    valid = (~fit_mask) & np.isfinite(lens_sub) & np.isfinite(noise_map) & (noise_map > 0.0)
    noise_safe = np.maximum(noise_map, 1e-30)
    psf = np.where(np.isfinite(psf_kernel) & (psf_kernel > 0.0), psf_kernel, 0.0)
    psf_sum = float(np.sum(psf))
    psf = psf / psf_sum if psf_sum > 0.0 else np.ones((3, 3), dtype=np.float64) / 9.0

    sigma_psf_pix = _estimate_psf_sigma_pix(psf)
    inv_var = np.where(valid, 1.0 / (noise_safe ** 2), 0.0)
    weighted_res = np.where(valid, lens_sub, 0.0) * inv_var
    kernels = [
        psf,
        fftconvolve(psf, _gaussian_kernel_2d(max(0.8, 1.2 * sigma_psf_pix)), mode="full"),
    ]

    z_maps = []
    for k in kernels:
        ksum = float(np.sum(k))
        kn = k / ksum if ksum > 0.0 else k
        k_corr = kn[::-1, ::-1]
        num = fftconvolve(weighted_res, k_corr, mode="same")
        den_var = fftconvolve(inv_var, k_corr ** 2, mode="same")
        den = np.sqrt(np.maximum(den_var, 0.0))
        z_maps.append(np.where(valid & (den > 1e-30), num / np.maximum(den, 1e-30), 0.0))

    return np.maximum.reduce(z_maps), z_maps[0], sigma_psf_pix, valid


def _detect_mf_arcs(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    valid: np.ndarray,
    z_ms: np.ndarray,
    *,
    z_high: float = 3.5,
    z_low: float = 2.2,
    z_int_min: float = 4.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Hysteresis + integrated-cluster-SNR detection with low-S/N fallback."""
    noise_safe = np.maximum(noise_map, 1e-30)
    inv_var = np.where(valid, 1.0 / (noise_safe ** 2), 0.0)
    w_res = np.where(valid, lens_sub, 0.0) * inv_var
    struct = np.ones((3, 3), dtype=int)

    def _run_level(zh: float, zl: float, zi: float, min_pix: int) -> np.ndarray:
        cand = (z_ms >= zl) & valid
        if not np.any(cand):
            return np.zeros_like(valid, dtype=bool)
        lbl, n_cc = _label_components(cand, struct)
        keep = np.zeros_like(valid, dtype=bool)
        for cid in range(1, n_cc + 1):
            comp = lbl == cid
            if int(np.count_nonzero(comp)) < min_pix or float(np.max(z_ms[comp])) < zh:
                continue
            den_v = float(np.sum(inv_var[comp]))
            if den_v > 0.0 and (float(np.sum(w_res[comp])) / np.sqrt(den_v)) >= zi:
                keep |= comp
        return keep

    det = _run_level(z_high, z_low, z_int_min, min_pix=2)
    tier = "primary"
    if not np.any(det):
        det = _run_level(2.6, 1.8, 3.0, min_pix=2)
        tier = "relaxed"
    if not np.any(det) and np.any(valid):
        z_valid = np.where(valid, z_ms, -np.inf)
        if float(np.max(z_valid)) >= 1.5:
            py, px = np.unravel_index(int(np.argmax(z_valid)), z_valid.shape)
            det[py, px] = True
            det = (z_ms >= 1.0) & np.asarray(binary_dilation(det, structure=struct), dtype=bool) & valid
            tier = "peak"
        else:
            tier = "empty"
    return det, {"tier": tier, "n_det_pixels": int(np.count_nonzero(det))}


def _core_detection_mask(det: np.ndarray, z_psf: np.ndarray) -> np.ndarray:
    """Select sharp 1x-PSF peaks within detected arcs for tight source clustering."""
    if not np.any(det):
        return det
    n_min = min(3, int(np.count_nonzero(det)))
    for thr in (2.8, 2.2):
        core = det & (z_psf >= thr)
        if int(np.count_nonzero(core)) >= n_min:
            return core
    return det


def _disk_footprint(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r + 0.35) ** 2


def _psf_dilate(keep_mask: np.ndarray, sigma_psf_pix: float, psf_dilate_sigma: float, valid: np.ndarray) -> np.ndarray:
    if not np.any(keep_mask):
        return np.zeros_like(valid, dtype=bool)
    radius = max(1, int(np.round(float(psf_dilate_sigma) * float(sigma_psf_pix))))
    return binary_dilation(keep_mask, structure=_disk_footprint(radius)) & valid


# ---------------------------------------------------------------------------
# Source-plane clustering & ensemble pre-image selection
# ---------------------------------------------------------------------------
def _fit_source_cluster_disk(
    bx_det: np.ndarray,
    by_det: np.ndarray,
    x_det: np.ndarray,
    y_det: np.ndarray,
    z_det: np.ndarray,
    mass_params: dict[str, float],
    dpix: float,
    source_quantile: float,
) -> tuple[float, float, float, float]:
    """Identify primary lensed source cluster in beta-space and fit enclosing disk."""
    n_pts = bx_det.size
    theta_e = mass_params["theta_E"]
    cx_m, cy_m = mass_params["center_x_mass"], mass_params["center_y_mass"]
    bx_caustic, by_caustic = _caustic_center(mass_params)

    phi_det = np.arctan2(y_det - cy_m, x_det - cx_m)
    sec = np.floor((phi_det + np.pi) / (2.0 * np.pi) * 16.0).astype(int) % 16
    sec_counts = np.bincount(sec, minlength=16)
    w_pix = np.clip(z_det, 0.5, 12.0) / np.sqrt(np.maximum(sec_counts[sec], 1.0))

    d_caustic = np.hypot(bx_det - bx_caustic, by_det - by_caustic)
    prior_caustic = np.exp(-0.5 * (np.maximum(d_caustic - 0.55 * theta_e, 0.0) / (0.22 * theta_e)) ** 2)

    prior_src = np.ones(n_pts, dtype=np.float64)
    if "center_x_src" in mass_params and "center_y_src" in mass_params:
        sx, sy = mass_params["center_x_src"], mass_params["center_y_src"]
        if np.hypot(sx - bx_caustic, sy - by_caustic) <= 0.85 * theta_e:
            d_s = np.hypot(bx_det - sx, by_det - sy)
            prior_src = 0.7 + 0.3 * np.exp(-0.5 * (d_s / max(0.35 * theta_e, 0.25)) ** 2)

    w_mode = w_pix * prior_caustic * prior_src
    sub_idx = np.round(np.linspace(0, n_pts - 1, 192)).astype(int) if n_pts > 192 else np.arange(n_pts, dtype=int)
    bx_sub, by_sub, wm_sub = bx_det[sub_idx], by_det[sub_idx], w_mode[sub_idx]

    h_kde = max(0.08, 0.08 * theta_e)
    d2_sub = (bx_sub[:, None] - bx_sub[None, :]) ** 2 + (by_sub[:, None] - by_sub[None, :]) ** 2
    mode_idx = int(np.argmax(np.exp(-0.5 * d2_sub / (h_kde ** 2)) @ wm_sub))
    bx_mode, by_mode = float(bx_sub[mode_idx]), float(by_sub[mode_idx])

    d_link = max(0.18, 0.16 * theta_e)
    r_max_cluster = max(0.45, 0.48 * theta_e)
    d_mode_sub = np.hypot(bx_sub - bx_mode, by_sub - by_mode)
    cl_sub = d_mode_sub <= max(0.14, 0.12 * theta_e)
    if not np.any(cl_sub):
        cl_sub[mode_idx] = True

    adj_sub = (d2_sub <= d_link ** 2) & (d_mode_sub[None, :] <= r_max_cluster)
    while True:
        expanded = cl_sub | np.any(adj_sub[cl_sub], axis=0)
        if np.array_equal(expanded, cl_sub):
            break
        cl_sub = expanded

    d_mode_all = np.hypot(bx_det - bx_mode, by_det - by_mode)
    d2_to_cl = (bx_det[:, None] - bx_sub[cl_sub][None, :]) ** 2 + (by_det[:, None] - by_sub[cl_sub][None, :]) ** 2
    cluster = (np.min(d2_to_cl, axis=1) <= d_link ** 2) & (d_mode_all <= r_max_cluster)
    if not np.any(cluster):
        cluster = d_mode_all <= max(0.20, 0.18 * theta_e)
    if not np.any(cluster):
        cluster[int(np.argmin(d_mode_all))] = True

    w_cl = np.maximum(w_pix[cluster], 1e-6)
    w_cl = w_cl / np.sum(w_cl)
    bx_c = float(np.sum(w_cl * bx_det[cluster]))
    by_c = float(np.sum(w_cl * by_det[cluster]))

    dists = np.hypot(bx_det[cluster] - bx_c, by_det[cluster] - by_c)
    r_rms = float(np.sqrt(np.sum(w_cl * (dists ** 2))))
    r_q = float(np.quantile(dists, source_quantile)) if dists.size > 1 else float(dists[0])
    delta_beta = max(0.04, 0.4 * float(dpix), 0.03 * theta_e)
    r_beta = min(max(r_q + delta_beta, max(0.08, 0.6 * float(dpix))), max(0.45, 0.65 * theta_e))
    return bx_c, by_c, float(r_beta), r_rms


def _source_disk_for_draw(
    bx_det: np.ndarray,
    by_det: np.ndarray,
    x_det: np.ndarray,
    y_det: np.ndarray,
    z_det: np.ndarray,
    mass_draw: dict[str, float],
    dpix: float,
    source_quantile: float,
) -> tuple[float, float, float, float | None]:
    """Compute enclosing source disk ``(bx_c, by_c, r_beta, r_rms)`` for one mass draw."""
    if bx_det.size > 0:
        bx_c, by_c, r_beta, r_rms = _fit_source_cluster_disk(
            bx_det, by_det, x_det, y_det, z_det, mass_draw, dpix, source_quantile
        )
        return bx_c, by_c, r_beta, r_rms
    if "center_x_src" in mass_draw and "center_y_src" in mass_draw:
        return mass_draw["center_x_src"], mass_draw["center_y_src"], max(0.20, 1.5 * float(dpix)), None
    bx_c, by_c = _caustic_center(mass_draw)
    return bx_c, by_c, max(0.25, 0.25 * mass_draw["theta_E"]), None


def _compute_ensemble_preimage(
    xv: np.ndarray,
    yv: np.ndarray,
    valid: np.ndarray,
    z_ms: np.ndarray,
    det_core: np.ndarray,
    draws: list[dict[str, float]],
    dpix: float,
    p_thresh: float,
    source_quantile: float,
) -> tuple[np.ndarray, float]:
    """Compute posterior inclusion mask across ``K`` mass draws and median ``r_rms``."""
    bx_all, by_all = _ray_trace_batch(xv, yv, draws)
    det_v = det_core[valid]
    has_det = bool(np.any(det_v))
    z_det = z_ms[valid][det_v] if has_det else np.empty(0, dtype=np.float64)
    x_det = xv[det_v] if has_det else np.empty(0, dtype=np.float64)
    y_det = yv[det_v] if has_det else np.empty(0, dtype=np.float64)

    inside_counts = np.zeros(xv.size, dtype=np.float64)
    r_rms_list: list[float] = []
    for i, draw in enumerate(draws):
        bx_i, by_i = bx_all[i], by_all[i]
        bx_det = bx_i[det_v] if has_det else np.empty(0, dtype=np.float64)
        by_det = by_i[det_v] if has_det else np.empty(0, dtype=np.float64)
        bx_c, by_c, r_beta, r_rms = _source_disk_for_draw(
            bx_det, by_det, x_det, y_det, z_det, draw, dpix, source_quantile
        )
        if r_rms is not None:
            r_rms_list.append(r_rms)
        inside_counts += (np.hypot(bx_i - bx_c, by_i - by_c) <= r_beta).astype(np.float64)

    preimage = np.zeros_like(valid, dtype=bool)
    preimage[valid] = (inside_counts / max(len(draws), 1)) >= float(p_thresh)
    r_rms_med = float(np.median(r_rms_list)) if r_rms_list else 0.0
    return preimage, r_rms_med


# ---------------------------------------------------------------------------
# Physics self-consistency check & elliptical annulus fallback
# ---------------------------------------------------------------------------
def _check_physics_self_consistency(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    valid: np.ndarray,
    p2_keep: np.ndarray,
    z_ms: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    r_in: float,
    mass_med: dict[str, float],
    r_rms_med: float,
    source_model: np.ndarray | None,
) -> tuple[bool, dict[str, Any]]:
    """Verify Stage-A mass model is consistent with observed multi-image arcs."""
    pos_res = np.maximum(lens_sub, 0.0)
    theta_e = mass_med["theta_E"]
    rr_m = np.hypot(xx - mass_med["center_x_mass"], yy - mass_med["center_y_mass"])
    phi_m = np.arctan2(yy - mass_med["center_y_mass"], xx - mass_med["center_x_mass"])

    bright_mf = (z_ms >= 4.0) & valid
    missed_bright = bright_mf & (~p2_keep)
    tot_b = float(np.sum(pos_res[bright_mf])) if np.any(bright_mf) else 0.0
    missed_frac = (float(np.sum(pos_res[missed_bright])) / tot_b) if tot_b > 0.0 else 0.0
    r_p2_med = float(np.median(rr_m[p2_keep])) if np.any(p2_keep) else theta_e

    missed_multi = False
    missed_band = False
    n_missed_ring = 0
    az_span_deg = 0.0
    if int(np.count_nonzero(missed_bright)) >= 4:
        lbl_m, n_ccm = _label_components(missed_bright, np.ones((3, 3)))
        phis: list[float] = []
        in_ring_flux = 0.0
        for cid in range(1, n_ccm + 1):
            comp = lbl_m == cid
            rc = float(np.median(rr_m[comp]))
            is_core_edge = rc < (r_in + 0.18) and (r_p2_med > r_in + 0.40)
            if not is_core_edge and int(np.count_nonzero(comp)) >= 3:
                n_missed_ring += 1
                phis.extend(phi_m[comp].tolist())
                if 0.60 * r_p2_med <= rc <= 1.45 * r_p2_med:
                    in_ring_flux += float(np.sum(pos_res[comp]))
        if len(phis) >= 4:
            angs = np.sort(np.mod(np.asarray(phis), 2.0 * np.pi))
            gaps = np.diff(np.concatenate([angs, [angs[0] + 2.0 * np.pi]]))
            az_span_deg = float(np.rad2deg(2.0 * np.pi - np.max(gaps)))
            missed_multi = (n_missed_ring >= 2 and missed_frac > 0.15) or (az_span_deg > 60.0 and missed_frac > 0.15)
        if tot_b > 0.0 and (in_ring_flux / tot_b) > 0.25:
            missed_band = True

    scatter_ratio = r_rms_med / max(theta_e, _SCATTER_THETA_E_FLOOR)
    model_corr = float("nan")
    model_mismatch = False
    if source_model is not None and np.any(bright_mf):
        src_mod = np.asarray(source_model, dtype=np.float64)
        if src_mod.shape == lens_sub.shape and np.all(np.isfinite(src_mod)):
            if np.any(p2_keep) and np.std(src_mod[p2_keep]) > 1e-12 and np.std(lens_sub[p2_keep]) > 1e-12:
                model_corr = float(np.corrcoef(src_mod[p2_keep], lens_sub[p2_keep])[0, 1])
                if model_corr < 0.35 and (missed_frac > 0.15 or scatter_ratio > _SCATTER_RATIO_COND_LIMIT) and float(np.max(z_ms[p2_keep])) >= 4.0:
                    model_mismatch = True
            noise_s = np.maximum(noise_map, 1e-30)
            unexplained = ((lens_sub - src_mod) / noise_s >= 4.0) & valid & (~p2_keep)
            if int(np.count_nonzero(unexplained)) >= 6:
                lu, nu = _label_components(unexplained, np.ones((3, 3)))
                u_ring = sum(
                    1
                    for cid in range(1, nu + 1)
                    if int(np.count_nonzero(lu == cid)) >= 3 and float(np.median(rr_m[lu == cid])) >= r_in + 0.15
                )
                if u_ring >= 2 and missed_frac > 0.22:
                    model_mismatch = True

    scatter_fail = (scatter_ratio > _SCATTER_RATIO_HARD_LIMIT) or (
        scatter_ratio > _SCATTER_RATIO_COND_LIMIT and (missed_frac > 0.15 or (np.isfinite(model_corr) and model_corr < 0.60))
    )
    consistent = not (scatter_fail or missed_multi or missed_band or model_mismatch)
    diag = {
        "consistent": bool(consistent),
        "scatter_ratio": float(scatter_ratio),
        "scatter_fail": bool(scatter_fail),
        "missed_bright_frac": float(missed_frac),
        "n_missed_ring_comps": int(n_missed_ring),
        "missed_az_span_deg": float(az_span_deg),
        "missed_multi_sector": bool(missed_multi),
        "missed_ring_band": bool(missed_band),
        "model_corr_p2": model_corr if np.isfinite(model_corr) else None,
        "model_mismatch_fail": bool(model_mismatch),
    }
    return consistent, diag


def _elliptical_radius(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    e1: float,
    e2: float,
) -> np.ndarray:
    dx, dy = x - cx, y - cy
    norm = np.sqrt(max(1.0 - min(e1 ** 2 + e2 ** 2, 0.96), 1e-8))
    return np.hypot(((1.0 - e1) * dx - e2 * dy) / norm, ((1.0 + e1) * dy - e2 * dx) / norm)


def _fallback_elliptical_annulus(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    valid: np.ndarray,
    z_ms: np.ndarray,
    dpix: float,
    lens_center: tuple[float, float],
    r_in: float,
    r_out: float,
    sigma_psf: float,
    psf_dilate_sigma: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Coverage-regularized off-center elliptical annulus fallback."""
    xx, yy, _ = _coordinate_grids(lens_sub.shape, dpix)
    cx0, cy0 = lens_center
    det, det_info = _detect_mf_arcs(lens_sub, noise_map, valid, z_ms)
    if int(np.count_nonzero(det)) < 5:
        rr = np.hypot(xx - cx0, yy - cy0)
        r_mid = 0.5 * (r_in + r_out)
        half_w = max(0.35, 2.0 * dpix)
        keep = valid & (rr >= max(r_in, r_mid - half_w)) & (rr <= min(r_out, r_mid + half_w))
        return keep, {"fallback_mode": "empty_data_mid_annulus", "det_info": det_info}

    lbl, n_cc = _label_components(det, np.ones((3, 3)))
    rr0 = np.hypot(xx - cx0, yy - cy0)
    if n_cc >= 2:
        stats = [
            (cid, float(np.median(rr0[lbl == cid])), float(np.count_nonzero(lbl == cid)))
            for cid in range(1, n_cc + 1)
        ]
        if any(rm > r_in + 0.35 for _, rm, _ in stats):
            det_clean = np.zeros_like(det)
            r_est = float(np.median(rr0[det & (rr0 > r_in + 0.25)]))
            for cid, rm, sz in stats:
                is_core_hug = (rm < r_in + 0.20) and (r_est > r_in + 0.45)
                is_far_outer = (rm > max(1.6 * r_est, r_est + 0.7)) and (sz < 0.4 * int(np.count_nonzero(det)))
                if not is_core_hug and not is_far_outer:
                    det_clean |= lbl == cid
            if int(np.count_nonzero(det_clean)) >= 3:
                det = det_clean

    xd, yd = xx[det], yy[det]
    zd = np.clip(z_ms[det], 0.5, 12.0)
    phi_d = np.arctan2(yd - cy0, xd - cx0)
    sec = np.floor((phi_d + np.pi) / (2.0 * np.pi) * 24.0).astype(int) % 24
    w = zd / np.maximum(np.bincount(sec, minlength=24)[sec], 1.0)
    w = w / np.sum(w)

    r1 = float(np.abs(np.sum(w * np.exp(1j * phi_d))))
    r2 = float(np.abs(np.sum(w * np.exp(2j * phi_d))))
    cov_s = float(np.clip(1.0 - 0.5 * r1 - 0.5 * r2, 0.05, 1.0))
    lam_c, lam_e = (0.04 / cov_s) ** 0.5, (0.12 / cov_s) ** 0.5

    r_hi = float(r_out)
    r_lo = min(0.15, 0.5 * r_hi)
    r_floor = min(0.3, 0.5 * (r_lo + r_hi))
    r_raw = float(np.sum(w * np.hypot(xd - cx0, yd - cy0)))
    r_init = float(np.clip(max(r_raw, r_floor), r_lo, r_hi))
    opt = least_squares(
        lambda p: np.concatenate([
            np.sqrt(w) * (_elliptical_radius(xd, yd, p[0], p[1], p[2], p[3]) - p[4]),
            [lam_c * (p[0] - cx0), lam_c * (p[1] - cy0), lam_e * p[2], lam_e * p[3]],
        ]),
        x0=np.array([cx0, cy0, 0.0, 0.0, r_init], dtype=np.float64),
        bounds=([cx0 - 0.5, cy0 - 0.5, -0.55, -0.55, r_lo], [cx0 + 0.5, cy0 + 0.5, 0.55, 0.55, r_hi]),
        loss="soft_l1",
        f_scale=0.15,
        max_nfev=80,
    )
    cxf, cyf, e1f, e2f = (float(opt.x[0]), float(opt.x[1]), float(opt.x[2]), float(opt.x[3]))
    emag = float(np.hypot(e1f, e2f))
    if emag > 0.55:
        e1f *= 0.55 / emag
        e2f *= 0.55 / emag

    re_det = _elliptical_radius(xd, yd, cxf, cyf, e1f, e2f)
    pad = max(0.18, 2.0 * dpix, 2.2 * sigma_psf * dpix)
    re_grid = _elliptical_radius(xx, yy, cxf, cyf, e1f, e2f)
    keep = valid & (re_grid >= max(0.0, float(np.quantile(re_det, 0.02)) - pad)) & (re_grid <= float(np.quantile(re_det, 0.98)) + pad)
    keep |= _psf_dilate(det, sigma_psf, psf_dilate_sigma, valid)

    return keep, {
        "fallback_mode": "elliptical_annulus",
        "cx": cxf,
        "cy": cyf,
        "e1": e1f,
        "e2": e2f,
        "cov_score": cov_s,
        "det_info": det_info,
    }


def _format_result(
    mask: np.ndarray,
    params: dict[str, Any],
    diag: dict[str, Any],
    t0: float,
    return_info: bool,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Package mask and optional JSON-safe diagnostics/timing."""
    if not return_info:
        return mask
    return mask, {
        "params": _to_json_safe(params),
        "diagnostics": _to_json_safe(diag),
        "runtime_ms": float((time.perf_counter() - t0) * 1000.0),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_position_guided_annular_mask(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    image_positions: np.ndarray,
    *,
    fit_mask: np.ndarray | None = None,
    dpix: float = 0.1,
    lens_center: tuple[float, float] = (0.0, 0.0),
    snr_threshold: float = 3.0,
    position_tolerance: float = 0.2,
    radial_padding: float = 0.1,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Enclose position-matched, eight-connected S/N detections in a circular annulus.

    Positions are (N, 2) image-plane (x, y) offsets from the cutout center,
    not from the lens. All lengths are in arcsec. A component matches if any
    of its pixel centers is within ``position_tolerance`` of any position.
    Round the joint radial range outwards to multiples of ``dpix``, then
    pad both sides. Keep all fitted pixels in the ring, including faint gaps.
    True means excluded. Raise ValueError if no component matches; partial
    matches are reported by zero-based position index in the diagnostics.
    """
    t0 = time.perf_counter()
    sub = np.asarray(lens_sub, dtype=float)
    noise = np.asarray(noise_map, dtype=float)
    points = np.asarray(image_positions, dtype=float)
    center = np.asarray(lens_center, dtype=float)
    if sub.ndim != 2 or noise.shape != sub.shape:
        raise ValueError('lens_sub and noise_map must be matching 2D arrays')
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('image_positions must contain finite (x, y) pairs')
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('lens_center must be a finite (x, y) pair')
    if not np.isfinite([dpix, snr_threshold, position_tolerance, radial_padding]).all():
        raise ValueError('Annular mask settings must be finite')
    if dpix <= 0 or snr_threshold <= 0 or min(position_tolerance, radial_padding) < 0:
        raise ValueError('Require positive dpix and snr_threshold, nonnegative tolerance and padding')
    valid = np.ones(sub.shape, dtype=bool) if fit_mask is None else ~np.asarray(fit_mask, dtype=bool)
    if valid.shape != sub.shape:
        raise ValueError('fit_mask must match lens_sub')
    if not (np.isfinite(sub[valid]).all() and np.isfinite(noise[valid]).all() and (noise[valid] > 0).all()):
        raise ValueError('Fitted pixels require finite residuals and positive finite noise')

    detected = np.zeros_like(valid)
    detected[valid] = sub[valid] / noise[valid] > snr_threshold
    labels, n_components = _label_components(detected, np.ones((3, 3), dtype=bool))
    xx, yy, _ = _coordinate_grids(sub.shape, dpix)
    x, y, ids = xx[detected], yy[detected], labels[detected]
    matched = np.zeros(n_components + 1, dtype=bool)
    unmatched = []
    eps = dpix * 1e-10  # Include boundary pixels despite floating-point roundoff.
    for i, (px, py) in enumerate(points):
        near = np.hypot(x - px, y - py) <= position_tolerance + eps
        if not near.any():
            unmatched.append(i)
        matched[ids[near]] = True
    if not matched.any():
        raise ValueError('No S/N component matches the supplied image positions')

    radius = np.hypot(xx - center[0], yy - center[1])
    radii = radius[matched[labels]]
    r_min, r_max = radii.min(), radii.max()
    r_in = max(0.0, np.floor((r_min + eps) / dpix) * dpix - radial_padding)
    r_out = np.ceil((r_max - eps) / dpix) * dpix + radial_padding
    keep = valid & (radius >= r_in - eps) & (radius <= r_out + eps)
    params = dict(dpix=dpix, lens_center=center, image_positions=points,
                  snr_threshold=snr_threshold, position_tolerance=position_tolerance,
                  radial_padding=radial_padding)
    diag = dict(mode='position_guided_annular', n_components=n_components,
                n_matched_components=matched.sum(), unmatched_positions=unmatched,
                n_detected=detected.sum(), n_matched_pixels=radii.size,
                r_min=r_min, r_max=r_max, r_in=r_in, r_out=r_out, n_kept=keep.sum())
    return _format_result(~keep, params, diag, t0, return_info)


def build_lensed_arc_mask(
    lens_sub: np.ndarray,
    noise_map: np.ndarray,
    psf_kernel: np.ndarray,
    *,
    fit_mask: np.ndarray | None = None,
    dpix: float = 0.1,
    lens_center: tuple[float, float] = (0.0, 0.0),
    mass_params: Mapping[str, float] | None = None,
    posterior_samples: Mapping[str, Any] | Any | None = None,
    source_model: np.ndarray | None = None,
    los_config: Mapping[str, Any] | None = None,
    r_in: float | None = None,
    r_out: float | None = None,
    max_draws: int = 48,
    p_thresh: float = 0.20,
    source_quantile: float = 0.90,
    psf_dilate_sigma: float = 1.6,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Build a safeguarded, physics-guided boolean mask around lensed arcs.

    The returned boolean mask follows TinyLensGpu conventions where ``True``
    marks **excluded** pixels and ``False`` marks **kept** pixels, strictly
    guaranteeing ``(~mask) <= (~fit_mask)``. Pass it as ``arc_mask`` in
    :class:`TinyLensGpu.ObservationModel.LensImage.PixelizedImageProbModelOperator`.

    Parameters
    ----------
    lens_sub : np.ndarray
        2D lens-light-subtracted residual image.
    noise_map : np.ndarray
        2D per-pixel 1-sigma RMS noise map matching ``lens_sub``.
    psf_kernel : np.ndarray
        2D PSF kernel (negative values are clipped and kernel is normalized).
    fit_mask : np.ndarray, optional
        2D boolean domain mask (``True`` = excluded, ``False`` = valid fit
        domain). If omitted, all pixels are treated as valid.
    dpix : float, optional
        Pixel scale in arcsec/pixel (default: 0.1).
    lens_center : tuple of float, optional
        Approximate lens center ``(cx, cy)`` in centered image-plane arcsec.
    mass_params : Mapping[str, float], optional
        Point-estimate SIE + external shear (+ optional LOS SIS) parameters
        (e.g. Stage-A medians). If omitted and ``posterior_samples`` provides no
        usable model, falls back to an image-only regularized elliptical annulus.
    posterior_samples : Mapping or StagePosterior-like, optional
        Posterior mass draws (dict of 1D arrays or object exposing ``samples``,
        ``weights``, and ``param_names``) used to propagate lens-model
        uncertainties into the pre-image mask. Mapping inputs without a
        ``"weights"`` array are treated as **unweighted** draws; mappings with
        a 1D ``"weights"`` array and ``StagePosterior``-like objects use
        stratified weight-CDF resampling.
    source_model : np.ndarray, optional
        2D Stage-A predicted lensed source image used for faint-wing support
        completion and model-consistency checking.
    los_config : Mapping[str, Any], optional
        Optional line-of-sight galaxy configuration (used for fallback LOS center).
    r_in, r_out : float, optional
        Inner core exclusion radius and outer fit radius in arcsec; inferred
        from ``fit_mask`` relative to ``lens_center`` when omitted.
    max_draws : int, optional
        Maximum posterior mass draws to propagate (default: 48).
    p_thresh : float, optional
        Posterior inclusion probability threshold in ``(0, 1]`` (default: 0.20).
        Lower values yield slightly wider, more conservative masks.
    source_quantile : float, optional
        Radial quantile in ``[0.5, 1.0]`` of the clustered source-plane
        detections used to size the enclosing source disk (default: 0.90).
    psf_dilate_sigma : float, optional
        Image-plane PSF dilation radius multiplier in units of PSF Gaussian
        sigma (default: 1.6).
    return_info : bool, optional
        If ``True``, return ``(mask, info)`` with JSON-safe ``params``,
        ``diagnostics``, and ``runtime_ms``.

    Returns
    -------
    mask : np.ndarray or tuple
        Boolean mask array (``True`` = excluded, ``False`` = kept), or
        ``(mask, info)`` when ``return_info=True``.
    """
    t0 = time.perf_counter()
    sub, noise, psf, fmask, lc = _validate_inputs(
        lens_sub,
        noise_map,
        psf_kernel,
        fit_mask,
        dpix,
        lens_center,
        max_draws,
        p_thresh,
        source_quantile,
        psf_dilate_sigma,
    )
    r_in_val, r_out_val = _infer_annulus_bounds(sub.shape, dpix, lc, fmask, r_in, r_out)
    z_ms, z_psf, sigma_psf, valid = _compute_multiscale_mf(sub, noise, psf, fmask)

    med_val, draws = _extract_posterior_draws(
        mass_params, posterior_samples, lc, r_out_val, los_config, max_draws
    )
    if not draws:
        keep, fb_info = _fallback_elliptical_annulus(
            sub, noise, valid, z_ms, dpix, lc, r_in_val, r_out_val, sigma_psf, psf_dilate_sigma
        )
        mask, min_fb = _finalize_mask(keep, fmask, score_map=z_ms)
        params = {
            "max_draws": int(max_draws),
            "p_thresh": float(p_thresh),
            "source_quantile": float(source_quantile),
            "psf_dilate_sigma": float(psf_dilate_sigma),
            "fallback_mode": "no_stage_a",
        }
        diag = {
            "mode": "fallback_no_stage_a",
            "self_consistent": False,
            "fallback_info": fb_info,
            "n_kept": int(np.count_nonzero(~mask)),
            "min_kept_fallback": min_fb,
        }
        return _format_result(mask, params, diag, t0, return_info)

    mass_med = med_val if med_val is not None else draws[0]
    det, det_info = _detect_mf_arcs(sub, noise, valid, z_ms)
    det_core = _core_detection_mask(det, z_psf)

    xx, yy, _ = _coordinate_grids(sub.shape, dpix)
    xv, yv = xx[valid], yy[valid]
    preimage, r_rms_med = _compute_ensemble_preimage(
        xv, yv, valid, z_ms, det_core, draws, dpix, p_thresh, source_quantile
    )
    p2_keep = _psf_dilate(preimage, sigma_psf, psf_dilate_sigma, valid)

    consistent, sc_diag = _check_physics_self_consistency(
        sub, noise, valid, p2_keep, z_ms, xx, yy, r_in_val, mass_med, r_rms_med, source_model
    )

    fb_info = {}
    if consistent and int(np.count_nonzero(p2_keep)) >= 2:
        mf_add = np.zeros_like(valid, dtype=bool)
        det_v = det_core[valid]
        if np.any(det_v):
            bx_v, by_v = _ray_trace_batch(xv, yv, [mass_med])
            bx_med, by_med = bx_v[0], by_v[0]
            bx_c, by_c, r_beta_med, _ = _fit_source_cluster_disk(
                bx_med[det_v], by_med[det_v], xv[det_v], yv[det_v], z_ms[valid][det_v],
                mass_med, dpix, source_quantile,
            )
            theta_e = mass_med["theta_E"]
            r_rel = min(max(1.35 * r_beta_med, r_beta_med + 0.10, 0.25 * theta_e), max(0.50, 0.58 * theta_e))
            plausible = np.zeros_like(valid, dtype=bool)
            plausible[valid] = np.hypot(bx_med - bx_c, by_med - by_c) <= r_rel
            mf_add = _psf_dilate(det_core & plausible, sigma_psf, psf_dilate_sigma, valid)

        flux_add = np.zeros_like(valid, dtype=bool)
        if source_model is not None:
            src_mod = np.asarray(source_model, dtype=np.float64)
            if src_mod.shape == sub.shape and np.all(np.isfinite(src_mod)):
                near_p2 = binary_dilation(p2_keep, structure=np.ones((5, 5))) & valid
                flux_add = (src_mod / np.maximum(noise, 1e-30) >= 0.75) & near_p2

        keep = p2_keep | mf_add | flux_add
        mode = "physics_ensemble_hybrid"
    else:
        keep, fb_info = _fallback_elliptical_annulus(
            sub, noise, valid, z_ms, dpix, lc, r_in_val, r_out_val, sigma_psf, psf_dilate_sigma
        )
        mode = "fallback_elliptical_annulus"

    mask, min_fb = _finalize_mask(keep, fmask, score_map=z_ms)
    params = {
        "max_draws": int(max_draws),
        "p_thresh": float(p_thresh),
        "source_quantile": float(source_quantile),
        "psf_dilate_sigma": float(psf_dilate_sigma),
        "scatter_ratio_hard_limit": _SCATTER_RATIO_HARD_LIMIT,
        "scatter_ratio_cond_limit": _SCATTER_RATIO_COND_LIMIT,
        "scatter_theta_e_floor": _SCATTER_THETA_E_FLOOR,
        "sigma_psf_pix": sigma_psf,
    }
    diag = {
        "mode": mode,
        "n_draws": len(draws),
        "self_consistent": bool(consistent),
        "consistency_diag": sc_diag,
        "det_info": det_info,
        "fallback_info": fb_info,
        "n_kept": int(np.count_nonzero(~mask)),
        "min_kept_fallback": min_fb,
    }
    return _format_result(mask, params, diag, t0, return_info)
