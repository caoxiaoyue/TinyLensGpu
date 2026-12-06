"""Generate diagnostic figures summarizing Experiments 1-4 for reg_unit study."""

from __future__ import annotations

import gzip
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def load_json(name):
    with (OUT_DIR / name).open() as f:
        return json.load(f)


def load_nautilus_samples(case_name):
    p = OUT_DIR / "nautilus_runs" / case_name / "posterior.pkl.gz"
    with gzip.open(p, "rb") as f:
        payload = pickle.load(f)
    names = list(payload["param_names"])
    samples = np.asarray(payload["samples"], dtype=np.float64)
    weights = np.asarray(payload["weights"], dtype=np.float64)
    weights = weights / np.sum(weights)
    return names, samples, weights


def main():
    e1 = load_json("exp1_results.json")
    e2 = load_json("exp2_results.json")["regimes"]
    e3 = load_json("exp3_results.json")
    e4 = load_json("exp4_results.json")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))

    # --- Panel A: Ridge log_lambda*(gamma) vs prior bounds ---
    ax = axes[0, 0]
    for reg_type, ls, mk in [("first-order", "-", "o"), ("second-order", "--", "s")]:
        scan = e1["ridge_and_hessian"][reg_type]["scan"]
        g = [r["gamma"] for r in scan]
        lp = [r["log_lam_pix_opt"] for r in scan]
        la = [r["log_lam_ang_opt"] for r in scan]
        tag = "1st" if reg_type == "first-order" else "2nd"
        ax.plot(g, lp, color="#1f77b4", linestyle=ls, marker=mk, ms=3.5, lw=1.8, label=f"{tag}-order pixel")
        ax.plot(g, la, color="#d62728", linestyle=ls, marker=mk, ms=3.5, lw=1.8, label=f"{tag}-order angular")
    ax.axhline(np.log(1e-3), color="#ff7f0e", ls=":", lw=1.5, label=r"Example lower $\ln(10^{-3})=-6.91$")
    ax.axhline(np.log(1e-4), color="#7f0000", ls="-.", lw=1.5, label=r"Library default $\ln(10^{-4})=-9.21$")
    ax.axhspan(-15.5, np.log(1e-4), color="#d62728", alpha=0.08)
    ax.axvline(2.3, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.set_ylim(-15.0, 5.5)
    ax.set_xlabel(r"EPL mass slope $\gamma$")
    ax.set_ylabel(r"Optimal $\ln \lambda_{\rm reg}^*(\gamma)$")
    ax.set_title(r"(a) Optimal $\ln\lambda^*(\gamma)$ vs Prior Bounds ($n=40$)")
    ax.legend(loc="lower right", ncol=1, framealpha=0.9)

    # --- Panel B: Resolution (n) scaling ---
    ax = axes[0, 1]
    for reg_type, ls, mk in [("first-order", "-", "o"), ("second-order", "--", "s")]:
        rows = e1["resolution_scaling"][reg_type]["rows"]
        ns = [r["n"] for r in rows]
        lp = [r["log_lam_pix_opt"] for r in rows]
        la = [r["log_lam_ang_opt"] for r in rows]
        ap = e1["resolution_scaling"][reg_type]["powerlaw_exponent_pixel"]
        aa = e1["resolution_scaling"][reg_type]["powerlaw_exponent_angular"]
        tag = "1st" if reg_type == "first-order" else "2nd"
        ax.plot(ns, lp, color="#1f77b4", linestyle=ls, marker=mk, ms=5, lw=2.0,
                label=rf"{tag} pixel ($\lambda^*\propto n^{{{ap:+.2f}}}$)")
        ax.plot(ns, la, color="#d62728", linestyle=ls, marker=mk, ms=5, lw=2.0,
                label=rf"{tag} angular ($\lambda^*\propto n^{{{aa:+.2f}}}$)")
    ax.axhline(np.log(1e-3), color="#ff7f0e", ls=":", lw=1.4)
    ax.axhline(np.log(1e-4), color="#7f0000", ls="-.", lw=1.4)
    ax.axhspan(-13.0, np.log(1e-4), color="#d62728", alpha=0.08)
    ax.set_ylim(-12.5, 4.5)
    ax.set_xlabel(r"Source grid resolution $n$ ($n \times n$)")
    ax.set_ylabel(r"Optimal $\ln \lambda_{\rm reg}^*(n)$ at $\gamma=2.3$")
    ax.set_title(r"(b) Resolution Scaling: 2D Continuum Behavior")
    ax.legend(loc="center right", framealpha=0.9)

    # --- Panel C: Full 15D Nautilus 2D (gamma, delta log_lambda) posteriors ---
    ax = axes[0, 2]
    rng = np.random.default_rng(0)
    plot_specs = [
        ("1st_pixel_ex", "#1f77b4", "1st pixel (r=-0.01)"),
        ("1st_angular_ex", "#ff7f0e", "1st angular (r=+0.33)"),
        ("2nd_pixel_default", "#2ca02c", "2nd pixel default (r=+0.13)"),
        ("2nd_angular_wide", "#9467bd", "2nd angular wide (r=+0.47)"),
        ("2nd_angular_default", "#d62728", "2nd angular default (CLIPPED +5.7σ)"),
    ]
    for case_name, color, label in plot_specs:
        names, samples, w = load_nautilus_samples(case_name)
        idx = rng.choice(len(samples), size=1200, replace=True, p=w)
        g = samples[idx, names.index("gamma")]
        ll = samples[idx, names.index("log_lambda_reg")]
        # Center log_lambda at case median except for clipped case (show shift relative to wide)
        if case_name == "2nd_angular_default":
            ll_shift = ll - e4["2nd_angular_wide"]["log_lambda_reg"]["median"]
        else:
            ll_shift = ll - np.median(ll)
        ax.scatter(g, ll_shift, s=5, alpha=0.28, color=color, label=label, rasterized=True)
    ax.axvline(2.3, color="black", ls="--", lw=1.1, label=r"Truth $\gamma=2.30$")
    ax.set_xlabel(r"EPL mass slope $\gamma$")
    ax.set_ylabel(r"$\ln\lambda_{\rm reg} - \mathrm{median}(\ln\lambda_{\rm unclipped})$")
    ax.set_title(r"(c) Full 15D Nautilus Posteriors ($\gamma$ vs $\ln\lambda$)")
    ax.legend(loc="upper left", fontsize=7.8, markerscale=2.2, framealpha=0.9)

    # --- Panel D: Marginalized p(gamma|d) on 2nd-order baseline (Exp 2) ---
    ax = axes[1, 0]
    r2 = e2["base_n40_2nd"]
    gs = np.array(r2["gammas"])

    def norm_pdf(logp):
        lp = np.array(logp)
        lp = lp - np.max(lp)
        p = np.exp(lp)
        return p / np.trapezoid(p, gs)

    ax.plot(gs, norm_pdf(r2["lib_prior_1e4"]["pixel"]["logp_marg"]), color="#1f77b4", lw=2.4,
            label=r"pixel, default $[-9.21, 9.21]$ ($\gamma=2.322$)")
    ax.plot(gs, norm_pdf(r2["fixed_at_sie"]["pixel"]["logp"]), color="#1f77b4", lw=1.8, ls="--",
            label=r"pixel, fixed at SIE ($\Delta=-0.12\sigma$)")
    ax.plot(gs, norm_pdf(r2["lib_prior_1e4"]["angular"]["logp_marg"]), color="#d62728", lw=2.2,
            label=r"angular, default $[-9.21, 9.21]$ ($\Delta=+5.54\sigma$)")
    ax.plot(gs, norm_pdf(r2["fixed_at_sie"]["angular"]["logp"]), color="#ff7f0e", lw=2.0, ls="-.",
            label=r"angular, fixed at SIE ($\Delta=-3.56\sigma$)")
    ax.axvline(2.3, color="gray", ls=":", lw=1.2)
    ax.set_xlim(2.15, 2.52)
    ax.set_ylim(0, 35)
    ax.set_xlabel(r"EPL mass slope $\gamma$")
    ax.set_ylabel(r"Marginal / conditional density $p(\gamma \mid d)$")
    ax.set_title(r"(d) Posterior Shift on Library-Default 2nd-Order ($n=40$)")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    # --- Panel E: Summary bar chart of |Delta gamma| / sigma across failure modes ---
    ax = axes[1, 1]
    scenarios = [
        ("2nd-ord\nLib prior\n(Exp 2)",
         (e2["base_n40_2nd"]["lib_prior_1e4"]["pixel"]["marginal"]["mean"] - e2["base_n40_2nd"]["unclipped"]["pixel"]["mean"]) / e2["base_n40_2nd"]["unclipped"]["pixel"]["std"],
         (e2["base_n40_2nd"]["lib_prior_1e4"]["angular"]["marginal"]["mean"] - e2["base_n40_2nd"]["unclipped"]["pixel"]["mean"]) / e2["base_n40_2nd"]["unclipped"]["pixel"]["std"]),
        ("2nd-ord\n15D Nautilus\n(Exp 4)",
         (e4["2nd_pixel_default"]["gamma"]["mean"] - e4["2nd_angular_wide"]["gamma"]["mean"]) / e4["2nd_angular_wide"]["gamma"]["std"],
         (e4["2nd_angular_default"]["gamma"]["mean"] - e4["2nd_angular_wide"]["gamma"]["mean"]) / e4["2nd_angular_wide"]["gamma"]["std"]),
        ("Compact 1st\nLib prior\n(Exp 2)",
         (e2["compact_n40_1st"]["lib_prior_1e4"]["pixel"]["marginal"]["mean"] - e2["compact_n40_1st"]["unclipped"]["pixel"]["mean"]) / e2["compact_n40_1st"]["unclipped"]["pixel"]["std"],
         (e2["compact_n40_1st"]["lib_prior_1e4"]["angular"]["marginal"]["mean"] - e2["compact_n40_1st"]["unclipped"]["pixel"]["mean"]) / e2["compact_n40_1st"]["unclipped"]["pixel"]["std"]),
        ("1st-ord\nFix@SIE\n(Exp 2)",
         (e2["base_n40_1st"]["fixed_at_sie"]["pixel"]["stats"]["mean"] - e2["base_n40_1st"]["unclipped"]["pixel"]["mean"]) / e2["base_n40_1st"]["unclipped"]["pixel"]["std"],
         (e2["base_n40_1st"]["fixed_at_sie"]["angular"]["stats"]["mean"] - e2["base_n40_1st"]["unclipped"]["pixel"]["mean"]) / e2["base_n40_1st"]["unclipped"]["pixel"]["std"]),
        ("2nd-ord\nFix@SIE\n(Exp 2)",
         (e2["base_n40_2nd"]["fixed_at_sie"]["pixel"]["stats"]["mean"] - e2["base_n40_2nd"]["unclipped"]["pixel"]["mean"]) / e2["base_n40_2nd"]["unclipped"]["pixel"]["std"],
         (e2["base_n40_2nd"]["fixed_at_sie"]["angular"]["stats"]["mean"] - e2["base_n40_2nd"]["unclipped"]["pixel"]["mean"]) / e2["base_n40_2nd"]["unclipped"]["pixel"]["std"]),
        ("Shallow 1.7\nFix@SIE\n(Exp 2)",
         (e2["shallow17_n40_1st"]["fixed_at_sie"]["pixel"]["stats"]["mean"] - e2["shallow17_n40_1st"]["unclipped"]["pixel"]["mean"]) / e2["shallow17_n40_1st"]["unclipped"]["pixel"]["std"],
         (e2["shallow17_n40_1st"]["fixed_at_sie"]["angular"]["stats"]["mean"] - e2["shallow17_n40_1st"]["unclipped"]["pixel"]["mean"]) / e2["shallow17_n40_1st"]["unclipped"]["pixel"]["std"]),
        ("n=80 1st\nFix@SIE\n(Exp 2)",
         (e2["base_n80_1st"]["fixed_at_sie"]["pixel"]["stats"]["mean"] - e2["base_n80_1st"]["unclipped"]["pixel"]["mean"]) / e2["base_n80_1st"]["unclipped"]["pixel"]["std"],
         (e2["base_n80_1st"]["fixed_at_sie"]["angular"]["stats"]["mean"] - e2["base_n80_1st"]["unclipped"]["pixel"]["mean"]) / e2["base_n80_1st"]["unclipped"]["pixel"]["std"]),
    ]
    x = np.arange(len(scenarios))
    w_bar = 0.36
    pix_vals = [abs(s[1]) for s in scenarios]
    ang_vals = [abs(s[2]) for s in scenarios]
    b1 = ax.bar(x - w_bar / 2, pix_vals, width=w_bar, color="#1f77b4", label="pixel unit")
    b2 = ax.bar(x + w_bar / 2, ang_vals, width=w_bar, color="#d62728", label="angular unit")
    for rect, s in zip(b2, scenarios):
        val = s[2]
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.15,
                f"{val:+.1f}σ", ha="center", va="bottom", fontsize=7.8, color="#8b0000", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in scenarios], fontsize=8.0)
    ax.set_ylabel(r"$|\Delta\gamma| / \sigma_\gamma$ (vs unclipped posterior)")
    ax.set_ylim(0, 8.8)
    ax.set_title(r"(e) Slope Bias Summary Across Practical Failure Modes")
    ax.legend(loc="upper right")

    # --- Panel F: Detached-bbox gradient error ---
    ax = axes[1, 2]
    g_rows_1 = e3["detached_gradients"]["first-order"][:3]
    g_rows_2 = e3["detached_gradients"]["second-order"][:3]
    labels_g = ["1st\non-ridge", "1st\nΔlnλ=+1", "1st\nΔlnλ=-1", "2nd\non-ridge", "2nd\nΔlnλ=+1", "2nd\nΔlnλ=-1"]
    all_g = g_rows_1 + g_rows_2
    xg = np.arange(len(all_g))
    pix_g = [r["rel_err_gamma_pix"] * 100.0 for r in all_g]
    ang_g = [r["rel_err_gamma_ang"] * 100.0 for r in all_g]
    ax.bar(xg - w_bar / 2, pix_g, width=w_bar, color="#1f77b4", label="pixel unit")
    ax.bar(xg + w_bar / 2, ang_g, width=w_bar, color="#d62728", label="angular unit")
    for xi, av in zip(xg, ang_g):
        if av > 60:
            ax.text(xi + w_bar / 2, av + 4, f"{av:.0f}%", ha="center", va="bottom", fontsize=8, color="#8b0000", fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels(labels_g, fontsize=8.5)
    ax.set_ylabel(r"Relative error in $\partial\ln\mathcal{E}/\partial\gamma$ (%)")
    ax.set_ylim(0, 250)
    ax.set_title(r"(f) Detached-Bbox Gradient Error (Default AD Mode)")
    ax.legend(loc="upper left")

    fig.suptitle(
        "Dynamic Source Box Regularization Units: Pixel vs Angular Systematic Investigation",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = OUT_DIR / "reg_unit_diagnostics.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
