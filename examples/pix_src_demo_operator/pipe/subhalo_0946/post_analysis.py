"""Post-analysis script to derive the SLACS J0946+1006 perturber mass.

Converts the joint posterior samples from ``stage_perturber_search.pkl`` into
physical Pseudo-Jaffe subhalo properties following Vegetti et al. (2010),
MNRAS 408, 1969 (flat LambdaCDM with H0=73 km/s/Mpc, Omega_m=0.25,
Omega_Lambda=0.75; z_l=0.222, z_s=0.609).

Profile consistency with ``TinyLensGpu.PhysicalModel.PseudoJaffeSubhalo``:

    kappa(R) = (b_sub / 2) * (1 / R - 1 / sqrt(R^2 + r_t^2))
    r_t      = sqrt(b_sub * theta_E_host)

Note on tidal-radius convention: ``PseudoJaffeSubhalo`` uses the host Einstein
radius parameter ``theta_E_host`` directly rather than converting to the
main-lens density normalization used in Vegetti et al. (2010) for a
non-isothermal power-law host.

With critical surface mass density ``Sigma_crit`` [Msun / kpc^2] and physical
lengths ``b_phys = D_l * b_sub``, ``r_t_phys = D_l * r_t`` [kpc]:

    M_tot       = pi * Sigma_crit * b_phys * r_t_phys
    M_2D(< R)   = M_tot * 2 R / (R + r_t_phys + sqrt(R^2 + r_t_phys^2))
    M_3D(< r)   = 2 * Sigma_crit * b_phys * r_t_phys * arctan(r / r_t_phys)

In particular, M_2D(< r_t) = (2 - sqrt(2)) * M_tot and M_3D(< r_t) = 0.5 * M_tot.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM

from TinyLensGpu.utils.misc import weighted_quantile


ROOT = Path(__file__).resolve().parent

# Vegetti et al. (2010), MNRAS 408, 1969 defaults for SDSS J0946+1006
DEFAULT_H0 = 73.0  # km / s / Mpc
DEFAULT_OMEGA_M = 0.25
DEFAULT_Z_LENS = 0.222
DEFAULT_Z_SOURCE = 0.609
DEFAULT_APERTURE_3D_KPC = 0.3
DEFAULT_APERTURE_2D_KPC = 0.3

# Literature reference values from Vegetti et al. (2010) for comparison only
VEGETTI2010_REF = {
    "citation": "Vegetti et al. (2010), MNRAS 408, 1969",
    "M_sub_msun": 3.51e9,
    "M_sub_err_msun": 0.15e9,
    "r_tidal_kpc": 1.1,
    "ml_aperture_3d_kpc": 0.3,
}


def compute_lensing_scales(
    *,
    H0: float = DEFAULT_H0,
    omega_m: float = DEFAULT_OMEGA_M,
    z_lens: float = DEFAULT_Z_LENS,
    z_source: float = DEFAULT_Z_SOURCE,
) -> dict[str, float]:
    """Compute angular diameter distances, kpc/arcsec, and Sigma_crit."""
    if z_source <= z_lens:
        raise ValueError(f"Require z_source > z_lens, got z_lens={z_lens}, z_source={z_source}")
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


def pseudo_jaffe_total_mass(
    b_sub_arcsec: np.ndarray | float,
    theta_e_arcsec: np.ndarray | float,
    *,
    sigma_crit_msun_kpc2: float,
    kpc_per_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(r_t_arcsec, r_t_kpc, m_tot_msun)`` for PseudoJaffeSubhalo."""
    b_sub = np.asarray(b_sub_arcsec, dtype=np.float64)
    theta_e = np.asarray(theta_e_arcsec, dtype=np.float64)
    if np.any(b_sub < 0.0) or np.any(theta_e <= 0.0):
        raise ValueError("Pseudo-Jaffe mass requires b_sub >= 0 and theta_E > 0.")
    r_t_arcsec = np.sqrt(b_sub * theta_e)
    r_t_kpc = r_t_arcsec * kpc_per_arcsec
    m_tot = np.pi * sigma_crit_msun_kpc2 * (kpc_per_arcsec**2) * b_sub * r_t_arcsec
    return r_t_arcsec, r_t_kpc, m_tot


def pseudo_jaffe_mass_2d(m_tot_msun: np.ndarray | float, r_t_kpc: np.ndarray | float, radius_kpc: np.ndarray | float) -> np.ndarray:
    """Cancellation-free 2D projected mass enclosed within ``radius_kpc``."""
    m_tot = np.asarray(m_tot_msun, dtype=np.float64)
    r_t = np.asarray(r_t_kpc, dtype=np.float64)
    r = np.asarray(radius_kpc, dtype=np.float64)
    if np.any(r < 0.0):
        raise ValueError("Aperture radius must be non-negative.")
    denom = r + r_t + np.hypot(r, r_t)
    frac = np.where(denom > 0.0, (2.0 * r) / denom, 0.0)
    return m_tot * frac


def pseudo_jaffe_mass_3d(m_tot_msun: np.ndarray | float, r_t_kpc: np.ndarray | float, radius_kpc: np.ndarray | float) -> np.ndarray:
    """3D spherical mass enclosed within ``radius_kpc``."""
    m_tot = np.asarray(m_tot_msun, dtype=np.float64)
    r_t = np.asarray(r_t_kpc, dtype=np.float64)
    r = np.asarray(radius_kpc, dtype=np.float64)
    if np.any(r < 0.0):
        raise ValueError("Aperture radius must be non-negative.")
    ratio = np.where(r_t > 0.0, r / np.where(r_t > 0.0, r_t, 1.0), np.inf)
    return (2.0 / np.pi) * m_tot * np.arctan(ratio)


def _summarize(values: np.ndarray, weights: np.ndarray, best_value: float | None = None) -> dict[str, float | None]:
    q16, q50, q84 = weighted_quantile(values, weights, [0.16, 0.5, 0.84])
    mean = float(np.average(values, weights=weights))
    var = float(np.average((values - mean) ** 2, weights=weights))
    return {
        "q16": float(q16),
        "q50": float(q50),
        "q84": float(q84),
        "err_minus": float(q50 - q16),
        "err_plus": float(q84 - q50),
        "mean": mean,
        "std": float(np.sqrt(max(var, 0.0))),
        "best_sample": float(best_value) if best_value is not None else None,
    }


def load_search_posterior(stage_path: Path) -> dict[str, Any]:
    if not stage_path.is_file():
        raise FileNotFoundError(f"Missing Perturber-Search checkpoint: {stage_path}")
    with stage_path.open("rb") as f:
        payload = pickle.load(f)
    for key in ("samples", "weights", "param_names"):
        if key not in payload:
            raise KeyError(f"Checkpoint {stage_path} is missing required key {key!r}")
    return payload


def _derive_arrays(
    params: dict[str, np.ndarray | float],
    scales: dict[str, float],
    *,
    aperture_3d_kpc: float,
    aperture_2d_kpc: float,
) -> dict[str, np.ndarray]:
    kpc_per_arcsec = scales["kpc_per_arcsec"]
    sigma_crit = scales["sigma_crit_msun_kpc2"]

    b_sub = np.asarray(params["b_sub"], dtype=np.float64)
    theta_e = np.asarray(params["theta_E"], dtype=np.float64)
    r_t_arcsec, r_t_kpc, m_tot = pseudo_jaffe_total_mass(
        b_sub, theta_e, sigma_crit_msun_kpc2=sigma_crit, kpc_per_arcsec=kpc_per_arcsec,
    )
    m_2d_rt = pseudo_jaffe_mass_2d(m_tot, r_t_kpc, r_t_kpc)
    m_2d_ap = pseudo_jaffe_mass_2d(m_tot, r_t_kpc, aperture_2d_kpc)
    m_3d_rt = pseudo_jaffe_mass_3d(m_tot, r_t_kpc, r_t_kpc)
    m_3d_ap = pseudo_jaffe_mass_3d(m_tot, r_t_kpc, aperture_3d_kpc)

    out = {
        "b_sub_arcsec": b_sub,
        "theta_E_arcsec": theta_e,
        "r_t_arcsec": r_t_arcsec,
        "r_t_kpc": r_t_kpc,
        "M_tot_msun": m_tot,
        "M_2D_rt_msun": m_2d_rt,
        "M_2D_ap_msun": m_2d_ap,
        "M_3D_rt_msun": m_3d_rt,
        "M_3D_ap_msun": m_3d_ap,
    }
    needed = ("center_x_subhalo", "center_y_subhalo", "center_x_mass", "center_y_mass")
    if all(k in params for k in needed):
        dx = np.asarray(params["center_x_subhalo"], dtype=np.float64) - np.asarray(params["center_x_mass"], dtype=np.float64)
        dy = np.asarray(params["center_y_subhalo"], dtype=np.float64) - np.asarray(params["center_y_mass"], dtype=np.float64)
        r_sub_arcsec = np.hypot(dx, dy)
        out["R_sub_arcsec"] = r_sub_arcsec
        out["R_sub_kpc"] = r_sub_arcsec * kpc_per_arcsec
    return out


def analyze_posterior(
    payload: dict[str, Any],
    *,
    stage_path: Path,
    H0: float = DEFAULT_H0,
    omega_m: float = DEFAULT_OMEGA_M,
    z_lens: float = DEFAULT_Z_LENS,
    z_source: float = DEFAULT_Z_SOURCE,
    aperture_3d_kpc: float = DEFAULT_APERTURE_3D_KPC,
    aperture_2d_kpc: float = DEFAULT_APERTURE_2D_KPC,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray]:
    samples = np.asarray(payload["samples"], dtype=np.float64)
    weights = np.asarray(payload["weights"], dtype=np.float64)
    names = list(payload["param_names"])
    if weights.sum() <= 0.0 or not np.all(np.isfinite(weights)):
        raise ValueError("Posterior weights must be finite and have positive sum.")
    weights = weights / weights.sum()

    sample_params = {name: samples[:, i] for i, name in enumerate(names)}
    scales = compute_lensing_scales(H0=H0, omega_m=omega_m, z_lens=z_lens, z_source=z_source)
    derived = _derive_arrays(
        sample_params, scales,
        aperture_3d_kpc=aperture_3d_kpc, aperture_2d_kpc=aperture_2d_kpc,
    )

    best_raw = payload.get("extra", {}).get("best_sample")
    best_derived: dict[str, np.ndarray] = {}
    if isinstance(best_raw, dict) and "b_sub" in best_raw and "theta_E" in best_raw:
        best_derived = _derive_arrays(
            best_raw, scales,
            aperture_3d_kpc=aperture_3d_kpc, aperture_2d_kpc=aperture_2d_kpc,
        )

    def summ(key: str) -> dict[str, float | None]:
        best_val = float(best_derived[key]) if key in best_derived else None
        return _summarize(derived[key], weights, best_value=best_val)

    report: dict[str, Any] = {
        "stage_file": str(stage_path),
        "cosmology_and_scales": scales,
        "apertures": {
            "aperture_3d_kpc": float(aperture_3d_kpc),
            "aperture_2d_kpc": float(aperture_2d_kpc),
        },
        "tidal_relation": "r_t = sqrt(b_sub * theta_E_host)",
        "mass_definitions": {
            "M_tot": "pi * Sigma_crit * (D_l * b_sub) * (D_l * r_t)",
            "M_2D(<R)": "M_tot * 2*R / (R + r_t + sqrt(R^2 + r_t^2))",
            "M_3D(<r)": "(2 / pi) * M_tot * arctan(r / r_t)",
            "note": (
                "Matches TinyLensGpu PseudoJaffeSubhalo directly. Vegetti et al. (2010) "
                "normalizes r_t using the host power-law density normalization rather than "
                "theta_E_host directly."
            ),
        },
        "results": {
            "b_sub_arcsec": summ("b_sub_arcsec"),
            "theta_E_arcsec": summ("theta_E_arcsec"),
            "r_t_arcsec": summ("r_t_arcsec"),
            "r_t_kpc": summ("r_t_kpc"),
            "M_tot_msun": summ("M_tot_msun"),
            "M_2D_lt_rt_msun": summ("M_2D_rt_msun"),
            f"M_2D_lt_{aperture_2d_kpc:g}kpc_msun": summ("M_2D_ap_msun"),
            "M_3D_lt_rt_msun": summ("M_3D_rt_msun"),
            f"M_3D_lt_{aperture_3d_kpc:g}kpc_msun": summ("M_3D_ap_msun"),
        },
        "literature_reference": VEGETTI2010_REF,
    }
    if "R_sub_arcsec" in derived:
        report["results"]["R_sub_arcsec"] = summ("R_sub_arcsec")
        report["results"]["R_sub_kpc"] = summ("R_sub_kpc")

    extra = payload.get("extra", {})
    if "log_z" in extra:
        report["perturber_search_log_z"] = float(extra["log_z"])
    if "chi2" in extra:
        report["perturber_search_chi2"] = float(extra["chi2"])
    return report, derived, weights


def print_report(report: dict[str, Any]) -> None:
    s = report["cosmology_and_scales"]
    r = report["results"]
    ap3 = report["apertures"]["aperture_3d_kpc"]
    ap2 = report["apertures"]["aperture_2d_kpc"]

    print("=" * 72)
    print(" SLACS J0946+1006 Pseudo-Jaffe Subhalo Mass Post-Analysis")
    print("=" * 72)
    print(f"Checkpoint : {report['stage_file']}")
    print(
        f"Cosmology  : FlatLambdaCDM(H0={s['H0_km_s_Mpc']:.1f}, Om0={s['omega_m']:.3f}, "
        f"OL={s['omega_lambda']:.3f}), z_l={s['z_lens']:.3f}, z_s={s['z_source']:.3f}"
    )
    print(
        f"Distances  : D_l={s['D_l_Mpc']:.2f} Mpc, D_s={s['D_s_Mpc']:.2f} Mpc, "
        f"D_ls={s['D_ls_Mpc']:.2f} Mpc"
    )
    print(
        f"Scales     : {s['kpc_per_arcsec']:.4f} kpc/arcsec, "
        f"Sigma_crit={s['sigma_crit_msun_kpc2']:.4e} Msun/kpc^2"
    )
    print("-" * 72)

    def fmt(label: str, entry: dict[str, float | None], unit: str, scale: float = 1.0) -> None:
        q50 = entry["q50"] / scale
        em = entry["err_minus"] / scale
        ep = entry["err_plus"] / scale
        best = entry["best_sample"]
        best_str = f"  [best={best / scale:.4f}]" if best is not None else ""
        print(f"  {label:28s}: {q50:8.4f} (-{em:.4f}, +{ep:.4f}) {unit}{best_str}")

    fmt("b_sub", r["b_sub_arcsec"], "arcsec")
    fmt("theta_E_host", r["theta_E_arcsec"], "arcsec")
    fmt("r_t = sqrt(b_sub*theta_E)", r["r_t_arcsec"], "arcsec")
    fmt("r_t", r["r_t_kpc"], "kpc")
    if "R_sub_kpc" in r:
        fmt("R_sub (projected offset)", r["R_sub_arcsec"], "arcsec")
        fmt("R_sub", r["R_sub_kpc"], "kpc")
    print("-" * 72)
    fmt("M_tot (= M_sub)", r["M_tot_msun"], "x10^9 Msun", 1e9)
    fmt("M_2D(< r_t)", r["M_2D_lt_rt_msun"], "x10^9 Msun", 1e9)
    fmt(f"M_2D(< {ap2:g} kpc)", r[f"M_2D_lt_{ap2:g}kpc_msun"], "x10^9 Msun", 1e9)
    fmt("M_3D(< r_t)", r["M_3D_lt_rt_msun"], "x10^9 Msun", 1e9)
    fmt(f"M_3D(< {ap3:g} kpc)", r[f"M_3D_lt_{ap3:g}kpc_msun"], "x10^9 Msun", 1e9)
    print("-" * 72)
    ref = report["literature_reference"]
    print(
        f"Literature ({ref['citation']}): "
        f"M_sub = ({ref['M_sub_msun']/1e9:.2f} +/- {ref['M_sub_err_msun']/1e9:.2f}) x 10^9 Msun, "
        f"r_tidal ~ {ref['r_tidal_kpc']:.1f} kpc"
    )
    print("Note: " + report["mass_definitions"]["note"])
    print("=" * 72)


def save_diagnostic_plot(
    report: dict[str, Any],
    derived: dict[str, np.ndarray],
    weights: np.ndarray,
    plot_path: Path,
) -> None:
    ap3 = report["apertures"]["aperture_3d_kpc"]
    ref = report["literature_reference"]
    r = report["results"]

    m_tot_9 = derived["M_tot_msun"] / 1e9
    m_2d_rt_9 = derived["M_2D_rt_msun"] / 1e9
    m_3d_ap_9 = derived["M_3D_ap_msun"] / 1e9
    r_t_kpc = derived["r_t_kpc"]
    b_sub = derived["b_sub_arcsec"]

    def _hist_range(arrays, ref_vals=()):
        los, his = [], []
        for a in arrays:
            q_lo, q_hi = weighted_quantile(a, weights, [0.0005, 0.9995])
            los.append(float(q_lo))
            his.append(float(q_hi))
        for v in ref_vals:
            los.append(float(v))
            his.append(float(v))
        lo, hi = min(los), max(his)
        pad = 0.08 * max(hi - lo, 1e-6)
        return (max(0.0, lo - pad), hi + pad)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))

    # Panel 1: Total mass M_tot
    ax = axes[0, 0]
    m_ref = ref["M_sub_msun"] / 1e9
    e_ref = ref["M_sub_err_msun"] / 1e9
    m_rng = _hist_range([m_tot_9], [m_ref - e_ref, m_ref + e_ref])
    ax.hist(m_tot_9, bins=45, range=m_rng, weights=weights, density=True, color="#1f77b4", alpha=0.8)
    for k, ls in (("q16", ":"), ("q50", "-"), ("q84", ":")):
        ax.axvline(r["M_tot_msun"][k] / 1e9, color="k", linestyle=ls, lw=1.5)
    ax.axvspan(m_ref - e_ref, m_ref + e_ref, color="#d62728", alpha=0.25, label="Vegetti+2010")
    ax.axvline(m_ref, color="#d62728", lw=1.5, ls="--")
    ax.set_xlim(m_rng)
    ax.set_xlabel(r"$M_{\mathrm{tot}} = M_{\mathrm{sub}}\ [10^9\,M_\odot]$")
    ax.set_ylabel("Posterior density")
    m_s = r["M_tot_msun"]
    ax.set_title(
        rf"$M_{{\mathrm{{tot}}}} = {m_s['q50']/1e9:.2f}"
        rf"_{{-{m_s['err_minus']/1e9:.2f}}}^{{+{m_s['err_plus']/1e9:.2f}}} \times 10^9\,M_\odot$"
    )
    ax.legend(frameon=False)

    # Panel 2: Tidal radius r_t [kpc]
    ax = axes[0, 1]
    rt_rng = _hist_range([r_t_kpc], [ref["r_tidal_kpc"]])
    ax.hist(r_t_kpc, bins=45, range=rt_rng, weights=weights, density=True, color="#2ca02c", alpha=0.8)
    for k, ls in (("q16", ":"), ("q50", "-"), ("q84", ":")):
        ax.axvline(r["r_t_kpc"][k], color="k", linestyle=ls, lw=1.5)
    ax.axvline(ref["r_tidal_kpc"], color="#d62728", lw=1.5, ls="--", label="Vegetti+2010 (~1.1 kpc)")
    ax.set_xlim(rt_rng)
    ax.set_xlabel(r"$r_t = \sqrt{b_{\mathrm{sub}}\,\theta_E}\ [\mathrm{kpc}]$")
    ax.set_ylabel("Posterior density")
    rt_s = r["r_t_kpc"]
    ax.set_title(
        rf"$r_t = {rt_s['q50']:.3f}_{{-{rt_s['err_minus']:.3f}}}^{{+{rt_s['err_plus']:.3f}}}\,\mathrm{{kpc}}$"
    )
    ax.legend(frameon=False)

    # Panel 3: Enclosed masses
    ax = axes[1, 0]
    enc_rng = _hist_range([m_2d_rt_9, m_3d_ap_9])
    ax.hist(
        m_2d_rt_9, bins=45, range=enc_rng, weights=weights, density=True,
        color="#ff7f0e", alpha=0.75, label=r"$M_{\mathrm{2D}}(< r_t)$",
    )
    ax.hist(
        m_3d_ap_9, bins=45, range=enc_rng, weights=weights, density=True,
        color="#9467bd", alpha=0.75, label=rf"$M_{{\mathrm{{3D}}}}(< {ap3:g}\,\mathrm{{kpc}})$",
    )
    ax.set_xlim(enc_rng)
    ax.set_xlabel(r"Enclosed mass $[10^9\,M_\odot]$")
    ax.set_ylabel("Posterior density")
    ax.set_title("Enclosed 2D and 3D masses")
    ax.legend(frameon=False)

    # Panel 4: b_sub vs M_tot weighted scatter (subsampled for fast, readable plot)
    ax = axes[1, 1]
    rng = np.random.default_rng(42)
    n_draw = min(4000, len(b_sub))
    idx = rng.choice(len(b_sub), size=n_draw, replace=True, p=weights)
    ax.scatter(b_sub[idx], m_tot_9[idx], s=6, alpha=0.25, color="#1f77b4", rasterized=True)
    ax.axhline(m_ref, color="#d62728", lw=1.3, ls="--", label=r"Vegetti+2010 $M_{\mathrm{sub}}$")
    ax.set_xlabel(r"$b_{\mathrm{sub}}\ [\mathrm{arcsec}]$")
    ax.set_ylabel(r"$M_{\mathrm{tot}}\ [10^9\,M_\odot]$")
    ax.set_title(r"Scaling: $M_{\mathrm{tot}} \propto b_{\mathrm{sub}}^{3/2}\,\theta_E^{1/2}$")
    ax.legend(frameon=False)

    fig.suptitle(
        "SLACS J0946+1006 Pseudo-Jaffe Perturber Mass Posterior",
        fontsize=13, y=0.99,
    )
    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Diagnostic plot saved to: {plot_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute SLACS J0946+1006 Pseudo-Jaffe perturber mass (Vegetti+2010 convention)",
    )
    p.add_argument(
        "--out-dir", type=Path, default=ROOT / "output_slam_dense",
        help="Pipeline output directory containing stage_perturber_search.pkl (default: %(default)s)",
    )
    p.add_argument(
        "--stage-file", type=Path, default=None,
        help="Explicit path to stage_perturber_search.pkl (overrides --out-dir lookup)",
    )
    p.add_argument(
        "--json-out", type=Path, default=None,
        help="Path for JSON report (default: <out-dir>/subhalo_mass_report.json)",
    )
    p.add_argument(
        "--plot-out", type=Path, default=None,
        help="Path for diagnostic figure (default: <out-dir>/subhalo_mass_posterior.png)",
    )
    p.add_argument("--no-plot", action="store_true", help="Skip saving the posterior plot")
    p.add_argument("--H0", type=float, default=DEFAULT_H0, help="Hubble constant [km/s/Mpc] (default: %(default)s)")
    p.add_argument("--omega-m", type=float, default=DEFAULT_OMEGA_M, help="Matter density Omega_m (default: %(default)s)")
    p.add_argument("--z-lens", type=float, default=DEFAULT_Z_LENS, help="Lens redshift (default: %(default)s)")
    p.add_argument("--z-source", type=float, default=DEFAULT_Z_SOURCE, help="Source redshift (default: %(default)s)")
    p.add_argument(
        "--aperture-3d-kpc", type=float, default=DEFAULT_APERTURE_3D_KPC,
        help="3D spherical aperture radius in kpc (default: %(default)s)",
    )
    p.add_argument(
        "--aperture-2d-kpc", type=float, default=DEFAULT_APERTURE_2D_KPC,
        help="2D projected aperture radius in kpc (default: %(default)s)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stage_path = args.stage_file or (args.out_dir / "stage_perturber_search.pkl")
    json_out = args.json_out or (args.out_dir / "subhalo_mass_report.json")
    plot_out = args.plot_out or (args.out_dir / "subhalo_mass_posterior.png")

    payload = load_search_posterior(stage_path)
    report, derived, weights = analyze_posterior(
        payload,
        stage_path=stage_path,
        H0=args.H0,
        omega_m=args.omega_m,
        z_lens=args.z_lens,
        z_source=args.z_source,
        aperture_3d_kpc=args.aperture_3d_kpc,
        aperture_2d_kpc=args.aperture_2d_kpc,
    )
    print_report(report)

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"JSON report saved to: {json_out}")

    if not args.no_plot:
        save_diagnostic_plot(report, derived, weights, plot_out)


if __name__ == "__main__":
    main()
