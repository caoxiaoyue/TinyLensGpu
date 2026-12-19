"""Scan a 5x5 patch of the lower-left arc without fitting or drawing noise."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sim_euclid as sim
import matplotlib.pyplot as plt
import numpy as np


# Pixel centers in arcsec, independent of the chosen mock injection.
COORDS = np.round(-0.65 + sim.DPIX * np.arange(-2, 3), 8)


def metrics(snr, aperture):
    values = np.abs(snr[aperture].astype(float))
    if not np.isfinite(values).all():
        raise ValueError("Non-finite perturbation in scan aperture")
    return dict(peak_snr=values.max(), total_snr=np.linalg.norm(values),
                pixels_gt_3sigma=np.count_nonzero(values > 3))


def plot_scan(out_dir, rows, maps, smooth, b_sub):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    half = sim.NPIX * sim.DPIX / 2
    extent = [-half, half] * 2
    axes[0].imshow(smooth, origin="lower", extent=extent, cmap="gray")
    axes[0].scatter(*[v.ravel() for v in np.meshgrid(COORDS, COORDS)],
                    facecolors="none", edgecolors="tab:orange", s=20)
    axes[0].set(xlim=(-1.25, -0.05), ylim=(-1.25, -0.05), title="Smooth arc and injections")
    for ax, key, title in zip(axes[1:], ("peak_snr", "total_snr", "pixels_gt_3sigma"),
                              ("Peak |ΔI/σ|", "Total SNR", "Pixels with |ΔI/σ| > 3")):
        values = np.array([r[key] for r in rows]).reshape(len(COORDS), -1)
        im = ax.imshow(values, origin="lower", cmap="viridis")
        ticks = np.arange(len(COORDS))
        ax.set(xticks=ticks, xticklabels=COORDS, yticks=ticks, yticklabels=COORDS, title=title)
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.2f}" if key != "pixels_gt_3sigma" else str(value),
                    ha="center", va="center", color="black" if im.norm(value) > 0.55 else "white")
    for ax in axes:
        ax.set(xlabel="x (arcsec)", ylabel="y (arcsec)")
    fig.suptitle(f"Fixed smooth lens and source, b_sub = {b_sub:g} arcsec, {sim.EXP_TIME:g} s")
    fig.savefig(out_dir / "scan.png", dpi=150)
    plt.close(fig)

    n = len(COORDS)
    fig, axes = plt.subplots(n, n, figsize=(11, 11), layout="constrained")
    limit = max(max(r["peak_snr"] for r in rows), 1e-8)
    for ax, row, snr in zip(axes[::-1].flat, rows, maps):
        ax.imshow(snr, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.scatter(row["x"], row["y"], facecolors="none", edgecolors="black", s=32)
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), xticks=[], yticks=[],
               title=f"({row['x']:.2f}, {row['y']:.2f})")
    fig.colorbar(axes[0, 0].images[0], ax=axes, label="ΔI / σ", shrink=0.7)
    fig.suptitle("Signed perturbations before refitting; injection coordinates in arcsec")
    fig.savefig(out_dir / "perturbations.png", dpi=150)
    plt.close(fig)


def main(out_dir, b_sub):
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out_dir}")
    config = sim.SimulatorConfig(dpix=sim.DPIX, npix=sim.NPIX, psf_kernel=sim.gaussian_psf(),
                                 nsub=sim.NSUB)
    smooth, _ = sim.render_arc(config)
    aperture = np.hypot(config.xgrid, config.ygrid) <= sim.PREVIEW_RADIUS
    rows, maps = [], []
    for y in COORDS:
        for x in COORDS:
            arc, _, noise, _ = sim.render_injection(config, b_sub, x, y)
            snr = (arc - smooth) / noise
            maps.append(snr)
            rows.append(dict(x=x, y=y, b_sub=b_sub, **metrics(snr, aperture)))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "scan.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot_scan(out_dir, rows, maps, smooth, b_sub)
    print(f"Saved {len(rows)} injections to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=sim.ROOT / "experiments/runs/01_position_scan")
    parser.add_argument("--b-sub", type=float, default=sim.B_SUB)
    main(**vars(parser.parse_args()))
