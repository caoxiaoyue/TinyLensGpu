"""Generate a Euclid VIS-like EPL+shear mock with a Sersic foreground galaxy.

The simulation mirrors ``simple/pix_src_epl_sh_lens_light/sim_data.py`` but
uses Euclid VIS resolution: 0.1 arcsec pixels and a circular Gaussian PSF with
FWHM 0.16 arcsec. The source-arc mask uses the noiseless, PSF-convolved ideal
arc and is intended for idealized mock fits.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d
from TinyLensGpu.PhysicalModel import EPL, GaussianEllipse, PhysicalModel, SersicEllipse, Shear


ROOT = Path(__file__).resolve().parent

TRUTH = {
    "mass": dict(theta_E=1.0, gamma=2.3, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0),
    "shear": dict(gamma1=0.05, gamma2=0.05),
    "source": dict(flux=1.0, sigma=0.15, e1=0.0, e2=0.0, center_x=0.1, center_y=0.1),
    "lens_light": dict(
        R_sersic=1.0, n_sersic=4.0, Ie=1.0,
        e1=0.1, e2=0.0, center_x=0.0, center_y=0.0,
    ),
}

# Euclid VIS-like instrument setup.
DPIX = 0.1
NPIX = 100
PSF_SIZE = 11
PSF_FWHM = 0.16
PSF_SIGMA = PSF_FWHM / np.sqrt(8.0 * np.log(2.0))

NSUB = 16
BACK_RMS = 0.05
EXP_TIME = 100.0
PREVIEW_RADIUS = 3.5
SEED = 42

# High-resolution source-plane grid for the unlensed truth diagnostic panel.
SOURCE_N = 201
SOURCE_DPIX = 0.01


def annular_source_seed(signal, noise_map, data_mask, *, dpix=DPIX):
    """Construct a padded arc annulus from SNR; True means excluded."""
    from scipy.ndimage import binary_dilation, label

    signal = np.asarray(signal)
    noise_map = np.asarray(noise_map)
    data_mask = np.asarray(data_mask, dtype=bool)
    if signal.shape != noise_map.shape or signal.shape != data_mask.shape or signal.ndim != 2:
        raise ValueError("signal, noise_map and data_mask must be same-shaped 2D arrays")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(noise_map)) or np.any(noise_map <= 0):
        raise ValueError("signal and noise must be finite and noise must be positive")
    labels, _ = label((signal / noise_map > 3.0) & ~data_mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    seed = (labels > 0) & (sizes[labels] >= 5)
    if not np.any(seed):
        raise ValueError("No arc seed remains above SNR 3 after removing small components")
    seed = binary_dilation(seed, iterations=1) & ~data_mask
    ny, nx = signal.shape
    x = (np.arange(nx) - (nx - 1) / 2) * dpix
    y = (np.arange(ny) - (ny - 1) / 2) * dpix
    xx, yy = np.meshgrid(x, y)
    radius = np.hypot(xx, yy)
    r_inner = max(0.0, float(np.min(radius[seed])) - 2 * dpix)
    r_outer = float(np.max(radius[seed])) + 2 * dpix
    arc_mask = data_mask | (radius < r_inner) | (radius > r_outer)
    return arc_mask, (r_inner, r_outer)


def main(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    if data_dir.exists() and any(data_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing mock data in {data_dir}")

    phys = PhysicalModel(
        lens_mass=[EPL(**TRUTH["mass"]), Shear(**TRUTH["shear"])],
        source_light=[GaussianEllipse(**TRUTH["source"])],
        lens_light=[SersicEllipse(**TRUTH["lens_light"])],
    )

    x_psf, y_psf = make_grid_2d(PSF_SIZE, DPIX)
    psf = GaussianEllipse(
        flux=1.0, sigma=float(PSF_SIGMA), e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    ).light(x=x_psf, y=y_psf)
    psf = np.asarray(psf / psf.sum())

    sim = LensSimulator(phys, SimulatorConfig(dpix=DPIX, npix=NPIX, psf_kernel=psf, nsub=NSUB))
    arc, lens_light = [np.asarray(x) for x in sim.simulate(ret_each_plane=True)]
    ideal = arc + lens_light
    noise_map = np.sqrt(np.maximum(ideal, 0.0) / EXP_TIME + BACK_RMS**2)
    image = ideal + np.random.default_rng(SEED).normal(0.0, noise_map)
    lens_subtracted = image - lens_light

    xgrid, ygrid = make_grid_2d(NPIX, DPIX)
    radius = np.hypot(np.asarray(xgrid), np.asarray(ygrid))
    mask = radius > PREVIEW_RADIUS
    arc_mask, (inner, outer) = annular_source_seed(arc, noise_map, mask)

    # Noiseless unlensed source truth on a fine source-plane grid.
    x_src, y_src = make_grid_2d(SOURCE_N, SOURCE_DPIX)
    source_truth = np.asarray(GaussianEllipse(**TRUTH["source"]).light(x=x_src, y=y_src))

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, array in (
        ("image.fits", image), ("noise.fits", noise_map), ("psf.fits", psf),
        ("arc_mask.fits", arc_mask.astype(np.uint8)),
        ("arc_ideal.fits", arc), ("lens_light_ideal.fits", lens_light),
    ):
        fits.writeto(data_dir / name, np.asarray(array, dtype=np.float32), overwrite=False)
    with (data_dir / "truth.json").open("x") as stream:
        json.dump(TRUTH, stream, indent=2)

    extent = [-NPIX * DPIX / 2, NPIX * DPIX / 2] * 2
    source_extent = [-SOURCE_N * SOURCE_DPIX / 2, SOURCE_N * SOURCE_DPIX / 2] * 2
    psf_extent = [-PSF_SIZE * DPIX / 2, PSF_SIZE * DPIX / 2] * 2

    snr_data = image / noise_map
    snr_lens_subtracted = lens_subtracted / noise_map
    image_vmax = np.percentile(image[~mask], 99.5)
    lens_sub_vmax = np.percentile(lens_subtracted[~mask], 99.5)
    noise_vmax = np.percentile(noise_map[~mask], 99.5)
    snr_vmax = np.percentile(snr_data[~mask], 99.5)
    snr_sub_vmax = np.percentile(snr_lens_subtracted[~mask], 99.5)

    panels = (
        (image, "Noisy data", extent, "viridis", 0, image_vmax),
        (lens_subtracted, "Lens-light-subtracted data", extent, "viridis", 0, lens_sub_vmax),
        (noise_map, "Noise map", extent, "viridis", 0, noise_vmax),
        (np.where(mask, np.nan, snr_data), "Noisy data SNR", extent, "viridis", 0, snr_vmax),
        (np.where(mask, np.nan, snr_lens_subtracted), "Lens-light-subtracted SNR",
         extent, "viridis", 0, snr_sub_vmax),
        (source_truth, "Unlensed source truth", source_extent, "viridis", 0, np.max(source_truth)),
        (psf, "PSF", psf_extent, "viridis", 0, np.max(psf)),
    )

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), layout="constrained")
    fig.suptitle(
        f"Euclid VIS-like mock: {DPIX:.1f} arcsec/pixel, {NPIX}x{NPIX}, "
        f"PSF FWHM {PSF_FWHM:.2f} arcsec, kernel {PSF_SIZE}x{PSF_SIZE}"
    )
    for ax, (values, title, panel_extent, cmap, vmin, vmax) in zip(axes.flat, panels):
        im = ax.imshow(values, origin="lower", extent=panel_extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("arcsec")
        ax.set_ylabel("arcsec")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes.flat[-1].axis("off")
    fig.savefig(data_dir / "sim_preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved mock to {data_dir}")
    print(
        f"Preview pixels: {int((~mask).sum())}; ideal arc seed: {inner:.3f}-{outer:.3f} arcsec; "
        f"PSF sigma: {PSF_SIGMA:.4f} arcsec"
    )
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    main(**vars(parser.parse_args()))
