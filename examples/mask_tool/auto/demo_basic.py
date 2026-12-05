"""Minimal self-contained demo for :func:`TinyLensGpu.utils.build_lensed_arc_mask`.

Simulates a Euclid-VIS-like off-center double lens (bright outer arc + faint
counter-image), constructs a safeguarded auto mask with ``build_lensed_arc_mask``,
passes it as both ``source_seed_mask`` and ``source_support_mask`` to
``PixelizedImageProbModelOperator``, and saves a 4-panel diagnostic figure.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_default_matmul_precision", "float32")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    EPL,
    PhysicalModel,
    PixelizedSourceModel,
    SersicEllipse,
    Shear,
)
from TinyLensGpu.utils import build_lensed_arc_mask


def make_demo_lens(seed: int = 7) -> dict:
    """Simulate an off-center double lens with a faint counter-image."""
    rng = np.random.default_rng(seed)
    npix, dpix, nsub = 100, 0.1, 4

    # Euclid VIS-like Gaussian PSF (FWHM = 0.17 arcsec)
    psf_n = 21
    half = (psf_n - 1) / 2.0
    py, px = np.mgrid[0:psf_n, 0:psf_n]
    pr2 = ((px - half) * dpix) ** 2 + ((py - half) * dpix) ** 2
    psf = np.exp(-0.5 * pr2 / (0.17 / 2.35482) ** 2)
    psf = (psf / np.sum(psf)).astype(np.float64)

    mass_true = EPL(
        theta_E=1.15, gamma=2.05, e1=0.08, e2=0.05, center_x=0.04, center_y=-0.03
    )
    shear_true = Shear(gamma1=0.02, gamma2=-0.01)
    lens_light = [
        SersicEllipse(
            R_sersic=1.35, n_sersic=1.0, e1=0.12, e2=-0.06,
            center_x=0.04, center_y=-0.03, Ie=1.0,
        ),
        SersicEllipse(
            R_sersic=0.42, n_sersic=4.0, e1=0.08, e2=-0.09,
            center_x=0.04, center_y=-0.03, Ie=3.8,
        ),
    ]
    src_light = [
        SersicEllipse(
            R_sersic=0.06, n_sersic=1.2, e1=0.05, e2=-0.05,
            center_x=0.52, center_y=0.33, Ie=0.58,
        )
    ]

    phys = PhysicalModel(
        lens_mass=[mass_true, shear_true],
        source_light=src_light,
        lens_light=lens_light,
    )
    sim = LensSimulator(
        phys, SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf, nsub=nsub)
    )
    true_src, true_lens = sim.simulate(use_linear=False, ret_each_plane=True)
    true_src = np.asarray(true_src, dtype=np.float64)
    true_lens = np.asarray(true_lens, dtype=np.float64)

    clean = true_src + true_lens
    noise_map = np.sqrt(0.045 ** 2 + np.maximum(clean, 0.0) / 320.0)
    image_data = clean + rng.normal(0.0, noise_map)
    lens_sub = image_data - true_lens

    y = (np.arange(npix) - (npix - 1) / 2.0) * dpix - (-0.03)
    x = (np.arange(npix) - (npix - 1) / 2.0) * dpix - 0.04
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.hypot(xx, yy)
    r_in, r_out = 0.30, 2.0
    fit_mask = (rr < r_in) | (rr > r_out)

    # Approximate Stage-A SIE medians + 48 posterior draws
    medians = {
        "theta_E": 1.15, "e1_mass": 0.08, "e2_mass": 0.05,
        "center_x_mass": 0.04, "center_y_mass": -0.03,
        "gamma1": 0.02, "gamma2": -0.01,
        "center_x_src": 0.52, "center_y_src": 0.33,
    }
    sigmas = {
        "theta_E": 0.02, "e1_mass": 0.025, "e2_mass": 0.025,
        "center_x_mass": 0.012, "center_y_mass": 0.012,
        "gamma1": 0.015, "gamma2": 0.015,
        "center_x_src": 0.015, "center_y_src": 0.015,
    }
    samples = {k: v + rng.normal(0.0, sigmas[k], size=48) for k, v in medians.items()}

    return {
        "lens_sub": lens_sub,
        "true_src": true_src,
        "noise_map": noise_map,
        "psf": psf,
        "fit_mask": fit_mask,
        "dpix": dpix,
        "r_in": r_in,
        "r_out": r_out,
        "lens_center": (0.04, -0.03),
        "mass_params": medians,
        "posterior_samples": samples,
    }


def run_demo(out_dir: Path) -> Path:
    """Build auto mask, run pixelized source reconstruction, and save diagnostic PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = make_demo_lens()

    # 1. Stage-A-informed safeguarded auto mask
    mask, info = build_lensed_arc_mask(
        lens_sub=demo["lens_sub"],
        noise_map=demo["noise_map"],
        psf_kernel=demo["psf"],
        fit_mask=demo["fit_mask"],
        dpix=demo["dpix"],
        lens_center=demo["lens_center"],
        mass_params=demo["mass_params"],
        posterior_samples=demo["posterior_samples"],
        r_in=demo["r_in"],
        r_out=demo["r_out"],
        return_info=True,
    )
    diag = info["diagnostics"]
    print(
        f"[auto-mask] mode={diag['mode']}, n_kept={diag['n_kept']}, "
        f"scatter_ratio={diag['consistency_diag']['scatter_ratio']:.3f}, "
        f"missed_bright_frac={diag['consistency_diag']['missed_bright_frac']:.3f}, "
        f"runtime={info['runtime_ms']:.2f} ms"
    )

    # 2. Image-only fallback demo (mass_params=None)
    mask_img_only, info_img = build_lensed_arc_mask(
        lens_sub=demo["lens_sub"],
        noise_map=demo["noise_map"],
        psf_kernel=demo["psf"],
        fit_mask=demo["fit_mask"],
        dpix=demo["dpix"],
        lens_center=demo["lens_center"],
        return_info=True,
    )
    print(
        f"[image-only fallback] mode={info_img['diagnostics']['mode']}, "
        f"n_kept={info_img['diagnostics']['n_kept']}"
    )

    # 3. Feed auto mask as both source_seed_mask and source_support_mask
    mp = demo["mass_params"]
    epl = EPL(
        theta_E=ParamU("theta_E", mp["theta_E"]),
        gamma=ParamU("gamma", 2.05),
        e1=ParamU("e1", mp["e1_mass"]),
        e2=ParamU("e2", mp["e2_mass"]),
        center_x=ParamU("center_x", mp["center_x_mass"]),
        center_y=ParamU("center_y", mp["center_y_mass"]),
    )
    shear = Shear(gamma1=ParamU("gamma1", mp["gamma1"]), gamma2=ParamU("gamma2", mp["gamma2"]))
    pix_src = PixelizedSourceModel(
        n=50,
        log_lambda_reg=ParamU("log_lambda_reg", -4.0),
        regularization_type="first-order",
        interpolation="bilinear",
    )
    for p in (epl.theta_E, epl.gamma, epl.e1, epl.e2, epl.center_x, epl.center_y, shear.gamma1, shear.gamma2, pix_src.log_lambda_reg):
        p.to_static()

    phys = PhysicalModel(lens_mass=[epl, shear], source_light=[pix_src], lens_light=[])
    prob = PixelizedImageProbModelOperator(
        image_data=demo["lens_sub"],
        noise_map=demo["noise_map"],
        psf_kernel=demo["psf"],
        dpix=demo["dpix"],
        nsub=4,
        phys_model=phys,
        mask=demo["fit_mask"],
        source_seed_mask=mask,
        source_support_mask=mask,
        solver_type="pcg",
        preconditioner_type="gmg",
        evidence_logdet="block",
    )
    result, inv_diag = prob.evaluate_with_diagnostics(include_components=True)
    print(
        f"[pixelized] log_evidence={float(result.log_evidence):.2f}, "
        f"chi2={float(inv_diag.chi2):.1f}, bbox={tuple(round(float(v), 3) for v in result.source_bbox)}"
    )

    # 4. Plot 4-panel summary
    ny, nx = demo["lens_sub"].shape
    ext = [-nx * demo["dpix"] / 2.0, nx * demo["dpix"] / 2.0, -ny * demo["dpix"] / 2.0, ny * demo["dpix"] / 2.0]
    snr = demo["lens_sub"] / demo["noise_map"]
    valid = ~demo["fit_mask"]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.0))

    axes[0].imshow(demo["true_src"] / demo["noise_map"], origin="lower", extent=ext, cmap="magma", vmin=0.0, vmax=6.0)
    axes[0].set_title("True Source S/N (note faint CI)")

    axes[1].imshow(np.where(valid, snr, np.nan), origin="lower", extent=ext, cmap="RdBu_r", vmin=-3.5, vmax=7.0)
    axes[1].contour((~mask).astype(float), levels=[0.5], origin="lower", extent=ext, colors="cyan", linewidths=1.5)
    axes[1].contour((~mask_img_only).astype(float), levels=[0.5], origin="lower", extent=ext, colors="lime", linewidths=1.0, linestyles="--")
    axes[1].set_title(f"Auto Mask (cyan=auto:{diag['n_kept']}px, lime=fallback)")

    axes[2].imshow(np.where(valid, np.asarray(inv_diag.normalized_residuals), np.nan), origin="lower", extent=ext, cmap="RdBu_r", vmin=-3.5, vmax=3.5)
    axes[2].contour((~mask).astype(float), levels=[0.5], origin="lower", extent=ext, colors="cyan", linewidths=1.2)
    axes[2].set_title(f"Norm Residual (logZ={float(result.log_evidence):.1f})")

    xmin, xmax, ymin, ymax = (float(v) for v in result.source_bbox)
    src_img = np.asarray(result.source_pixels, dtype=np.float64).reshape(50, 50)
    axes[3].imshow(src_img, origin="lower", extent=[xmin, xmax, ymin, ymax], cmap="viridis")
    axes[3].set_title(f"Reconstructed Source ({xmax - xmin:.2f}\" box)")
    axes[3].set_xlabel("arcsec")

    for ax in axes[:3]:
        ax.add_patch(Circle(demo["lens_center"], demo["r_in"], fill=False, edgecolor="red", lw=1.0))
        ax.add_patch(Circle(demo["lens_center"], demo["r_out"], fill=False, edgecolor="white", ls="--", lw=0.8))
        ax.set_xlim(-2.1, 2.1)
        ax.set_ylim(-2.1, 2.1)
        ax.set_xlabel("arcsec")

    plt.tight_layout()
    out_path = out_dir / "demo_basic.png"
    plt.savefig(out_path, dpi=135, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Basic demo of TinyLensGpu.utils.build_lensed_arc_mask.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Directory to write demo_basic.png.",
    )
    args = p.parse_args()
    run_demo(args.out_dir)


if __name__ == "__main__":
    main()
