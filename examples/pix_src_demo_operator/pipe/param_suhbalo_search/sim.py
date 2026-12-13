"""Generate a Euclid-like EPL+shear mock with a Pseudo-Jaffe subhalo.

The pixel scale and circular Gaussian PSF approximate Euclid VIS, but the
noise is inherited from the EPL+shear mock, not calibrated to Euclid. The
source-seed mask uses the ideal arc and is only intended for mock fits.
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
from scipy.ndimage import binary_dilation, label

from TinyLensGpu.example_support import draw_image_panel
from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig
from TinyLensGpu.PhysicalModel import (
    EPL,
    GaussianEllipse,
    PhysicalModel,
    PseudoJaffeSubhalo,
    SersicEllipse,
    Shear,
)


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
DPIX = 0.1
NPIX = 50
NSUB = 16
PSF_SIZE = 9
PSF_FWHM = 0.16
PSF_SIGMA = PSF_FWHM / np.sqrt(8.0 * np.log(2.0))
B_SUB = 0.08
BRIGHT_FRACTION = 0.5
BACK_RMS = 0.05
EXP_TIME = 100.0
RADIUS = 2.0
SEED = 42


def gaussian_psf():
    """Sample the circular Gaussian at native pixel centers."""
    axis = (np.arange(PSF_SIZE) - PSF_SIZE // 2) * DPIX
    kernel_1d = np.exp(-0.5 * (axis / PSF_SIGMA) ** 2)
    psf = np.outer(kernel_1d, kernel_1d)
    return psf / psf.sum()


def render(config, subhalo=None):
    lens_mass = [EPL(**TRUTH["mass"]), Shear(**TRUTH["shear"])]
    if subhalo is not None:
        lens_mass.append(subhalo)
    phys = PhysicalModel(
        lens_mass=lens_mass,
        source_light=[GaussianEllipse(**TRUTH["source"])],
        lens_light=[SersicEllipse(**TRUTH["lens_light"])],
    )
    arc, lens = LensSimulator(phys, config).simulate(ret_each_plane=True)
    return np.asarray(arc), np.asarray(lens)


def injection_position(arc, mask, xgrid, ygrid):
    """Choose the steepest gradient on the bright part of the smooth arc."""
    dy, dx = np.gradient(arc, DPIX)
    bright = ~mask & (arc >= BRIGHT_FRACTION * arc[~mask].max())
    score = np.where(bright, np.hypot(dx, dy), -np.inf)
    pixel = np.unravel_index(np.argmax(score), arc.shape)
    return float(xgrid[pixel]), float(ygrid[pixel])


def annular_source_seed(arc, noise, mask, radius):
    """Pad the connected ideal-arc detections as in the reference mock."""
    labels, _ = label((arc / noise > 3.0) & ~mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    seed = (labels > 0) & (sizes[labels] >= 5)
    if not np.any(seed):
        raise ValueError("No arc seed remains above SNR 3 after removing small components")
    seed = binary_dilation(seed) & ~mask
    inner = max(0.0, float(radius[seed].min()) - 2 * DPIX)
    outer = float(radius[seed].max()) + 2 * DPIX
    return mask | (radius < inner) | (radius > outer), (inner, outer)


def save_preview(path, image, noise, arc_smooth, arc, lens, mask, seed_mask, position):
    delta = arc - arc_smooth
    arc_max = max(arc_smooth.max(), arc.max())
    delta_max = np.abs(delta).max()
    image_max = np.percentile(image[~mask], 99.5)
    extent = [-NPIX * DPIX / 2, NPIX * DPIX / 2] * 2
    panels = (
        (image, "Noisy image", "viridis", 0, image_max, None),
        (lens, "Ideal lens light", "viridis", 0, image_max, None),
        (arc_smooth, "Ideal arc: no subhalo", "viridis", 0, arc_max, "white"),
        (arc, "Ideal arc: with subhalo", "viridis", 0, arc_max, "white"),
        (np.where(mask, np.nan, arc / noise), "Ideal arc / total noise", "viridis", 0, None, None),
        (delta, "Arc difference: with minus without", "RdBu_r", -delta_max, delta_max, "black"),
        (mask, "Data mask (white = excluded)", "gray", 0, 1, None),
        (seed_mask, "Ideal arc seed mask (white = excluded)", "gray", 0, 1, None),
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    fig.suptitle("Euclid-like mock: rings mark the injected Pseudo-Jaffe subhalo")
    for ax, (values, title, cmap, vmin, vmax, mark) in zip(axes.flat, panels):
        draw_image_panel(
            ax, values, extent=extent, title=title, cmap=cmap,
            vmin=vmin, vmax=vmax, interpolation="nearest",
        )
        if mark is not None:
            ax.scatter(*position, s=120, facecolors="none", edgecolors=mark, linewidths=1.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    if data_dir.exists() and any(data_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing mock data in {data_dir}")

    psf = gaussian_psf()
    config = SimulatorConfig(dpix=DPIX, npix=NPIX, psf_kernel=psf, nsub=NSUB)
    xgrid, ygrid = np.asarray(config.xgrid), np.asarray(config.ygrid)
    radius = np.hypot(xgrid, ygrid)
    mask = radius > RADIUS

    arc_smooth, _ = render(config)
    x_sub, y_sub = injection_position(arc_smooth, mask, xgrid, ygrid)
    subhalo_params = dict(
        b_sub=B_SUB, theta_E_host=TRUTH["mass"]["theta_E"], center_x=x_sub, center_y=y_sub,
    )
    subhalo = PseudoJaffeSubhalo(**subhalo_params)
    arc, lens = render(config, subhalo)
    ideal = arc + lens
    noise = np.sqrt(np.maximum(ideal, 0.0) / EXP_TIME + BACK_RMS**2)
    image = ideal + np.random.default_rng(SEED).normal(0.0, noise)
    seed_mask, (inner, outer) = annular_source_seed(arc, noise, mask, radius)

    truth = {
        **TRUTH,
        "subhalo": subhalo_params,
        "injection": dict(
            tidal_radius_arcsec=float(subhalo.rt.value),
            placement="steepest smooth-arc gradient above the specified peak fraction",
            min_arc_peak_fraction=BRIGHT_FRACTION,
        ),
        "observation": dict(
            dpix_arcsec=DPIX, npix=NPIX, nsub=NSUB, psf_fwhm_arcsec=PSF_FWHM,
            psf_sigma_arcsec=PSF_SIGMA, psf_size=PSF_SIZE, back_rms=BACK_RMS,
            exp_time=EXP_TIME, seed=SEED, mask_radius_arcsec=RADIUS,
        ),
    }

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, array in (
        ("image", image), ("noise", noise), ("psf", psf),
        ("mask", mask), ("source_seed_mask", seed_mask),
        ("arc_ideal", arc), ("arc_no_subhalo_ideal", arc_smooth), ("lens_light_ideal", lens),
    ):
        dtype = np.uint8 if array.dtype == np.bool_ else np.float32
        fits.writeto(data_dir / f"{name}.fits", np.asarray(array, dtype=dtype), overwrite=False)
    with (data_dir / "truth.json").open("x") as stream:
        json.dump(truth, stream, indent=2)
        stream.write("\n")
    save_preview(
        data_dir / "sim_preview.png", image, noise, arc_smooth, arc, lens,
        mask, seed_mask, (x_sub, y_sub),
    )
    print(f"Saved mock to {data_dir}")
    print(f"Injected b_sub={B_SUB:.2f} arcsec at (x, y)=({x_sub:.2f}, {y_sub:.2f}) arcsec")
    print(f"Data pixels: {int((~mask).sum())}; ideal arc seed: {inner:.3f}-{outer:.3f} arcsec")
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    main(**vars(parser.parse_args()))
