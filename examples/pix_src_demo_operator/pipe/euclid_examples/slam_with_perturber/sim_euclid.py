"""Generate a Euclid VIS-like EPL+shear mock with a Pseudo-Jaffe subhalo.

The smooth lens and observation setup mirror ``../slam_no_perturber/sim_euclid.py``
(Euclid VIS resolution, circular Gaussian PSF), with an additional
``PseudoJaffeSubhalo`` at explicit image-plane coordinates in arcsec.
The noise map is computed from the
ideal, subhalo-perturbed image. No arc mask is written; the modeling pipeline
builds its own mask from the data.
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

# Euclid VIS-like instrument setup.
DPIX = 0.1
NPIX = 100
PSF_SIZE = 11
PSF_FWHM = 0.16
PSF_SIGMA = PSF_FWHM / np.sqrt(8.0 * np.log(2.0))

NSUB = 16
BACK_RMS = 0.05
EXP_TIME = 400.0
PREVIEW_RADIUS = 3.5
SEED = 42

# Pseudo-Jaffe subhalo injection.
B_SUB = 0.05
SUB_X = -0.75
SUB_Y = -0.55
RELATIVE_FLOOR = 0.01

# High-resolution source-plane grid for the unlensed truth diagnostic panel.
SOURCE_N = 201
SOURCE_DPIX = 0.01


def gaussian_psf():
    """Circular Gaussian PSF sampled at native pixel centers."""
    x_psf, y_psf = make_grid_2d(PSF_SIZE, DPIX)
    psf = GaussianEllipse(
        flux=1.0, sigma=float(PSF_SIGMA), e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    ).light(x=x_psf, y=y_psf)
    psf = np.asarray(psf)
    return psf / psf.sum()


def render_arc(config, subhalo=None):
    """Render the PSF-convolved ideal lensed arc, with or without a subhalo."""
    lens_mass = [EPL(**TRUTH["mass"]), Shear(**TRUTH["shear"])]
    if subhalo is not None:
        lens_mass.append(subhalo)
    phys = PhysicalModel(
        lens_mass=lens_mass,
        source_light=[GaussianEllipse(**TRUTH["source"])],
        lens_light=[SersicEllipse(**TRUTH["lens_light"])],
    )
    arc, lens_light = [np.asarray(x) for x in LensSimulator(phys, config).simulate(ret_each_plane=True)]
    return arc, lens_light


def render_injection(config, b_sub, sub_x, sub_y):
    """Render the perturbed planes and their expected per-pixel noise."""
    if not np.isfinite([b_sub, sub_x, sub_y]).all() or b_sub < 0:
        raise ValueError("Injection parameters must be finite and b_sub non-negative")
    params = dict(b_sub=float(b_sub), theta_E_host=TRUTH["mass"]["theta_E"],
                  center_x=float(sub_x), center_y=float(sub_y))
    arc, lens_light = render_arc(config, PseudoJaffeSubhalo(**params))
    noise = np.sqrt(np.maximum(arc + lens_light, 0.0) / EXP_TIME + BACK_RMS**2)
    return arc, lens_light, noise, params


def symmetric_limit(values, mask, *, percentile=99.5):
    """Symmetric color scale limit from finite values inside the aperture."""
    values = np.asarray(values)[~mask]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    limit = float(np.percentile(np.abs(values), percentile))
    return limit if limit > 0 else 1.0


def main(data_dir=ROOT / "data", b_sub=B_SUB, sub_x=SUB_X, sub_y=SUB_Y):
    data_dir = Path(data_dir)
    if data_dir.exists() and any(data_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing mock data in {data_dir}")

    psf = gaussian_psf()
    config = SimulatorConfig(dpix=DPIX, npix=NPIX, psf_kernel=psf, nsub=NSUB)
    xgrid, ygrid = np.asarray(config.xgrid), np.asarray(config.ygrid)
    radius = np.hypot(xgrid, ygrid)
    mask = radius > PREVIEW_RADIUS

    arc_smooth, _ = render_arc(config)
    arc, lens_light, noise_map, subhalo_params = render_injection(config, b_sub, sub_x, sub_y)
    ideal = arc + lens_light
    image = ideal + np.random.default_rng(SEED).normal(0.0, noise_map)
    lens_subtracted = image - lens_light

    perturbation = arc - arc_smooth
    perturbation_snr = perturbation / noise_map
    relative_floor = RELATIVE_FLOOR * np.max(arc_smooth[~mask])
    relative_valid = arc_smooth > relative_floor
    safe_arc = np.where(relative_valid, arc_smooth, 1.0)
    perturbation_relative = np.where(relative_valid, perturbation / safe_arc, np.nan)

    # Noiseless unlensed source truth on a fine source-plane grid.
    x_src, y_src = make_grid_2d(SOURCE_N, SOURCE_DPIX)
    source_truth = np.asarray(GaussianEllipse(**TRUTH["source"]).light(x=x_src, y=y_src))

    tidal_radius = float(np.sqrt(subhalo_params["b_sub"] * subhalo_params["theta_E_host"]))
    truth = {
        **TRUTH,
        "subhalo": subhalo_params,
        "injection": dict(
            tidal_radius_arcsec=tidal_radius,
            placement="explicit image-plane coordinates (arcsec)",
            relative_floor_fraction=RELATIVE_FLOOR,
        ),
        "observation": dict(
            dpix_arcsec=DPIX, npix=NPIX, nsub=NSUB, psf_fwhm_arcsec=PSF_FWHM,
            psf_sigma_arcsec=PSF_SIGMA, psf_size=PSF_SIZE, back_rms=BACK_RMS,
            exp_time=EXP_TIME, seed=SEED, preview_radius_arcsec=PREVIEW_RADIUS,
        ),
    }

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, array in (
        ("image.fits", image), ("noise.fits", noise_map), ("psf.fits", psf),
        ("arc_ideal.fits", arc), ("arc_no_subhalo_ideal.fits", arc_smooth),
        ("lens_light_ideal.fits", lens_light),
        ("perturbation_ideal.fits", perturbation),
        ("perturbation_snr.fits", perturbation_snr),
        ("perturbation_relative.fits", perturbation_relative),
    ):
        fits.writeto(data_dir / name, np.asarray(array, dtype=np.float32), overwrite=False)
    with (data_dir / "truth.json").open("x") as stream:
        json.dump(truth, stream, indent=2)
        stream.write("\n")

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
    arc_vmax = max(np.max(arc_smooth), np.max(arc))
    perturbation_limit = symmetric_limit(perturbation, mask)
    snr_perturbation_limit = symmetric_limit(perturbation_snr, mask)
    relative_limit = symmetric_limit(perturbation_relative, mask)

    panels = (
        (image, "Noisy data", extent, "viridis", 0, image_vmax, False),
        (lens_subtracted, "Lens-light-subtracted data", extent, "viridis", 0, lens_sub_vmax, False),
        (noise_map, "Noise map", extent, "viridis", 0, noise_vmax, False),
        (np.where(mask, np.nan, snr_data), "Noisy data SNR", extent, "viridis", 0, snr_vmax, False),
        (np.where(mask, np.nan, snr_lens_subtracted), "Lens-light-subtracted SNR",
         extent, "viridis", 0, snr_sub_vmax, False),
        (source_truth, "Unlensed source truth", source_extent, "viridis", 0, np.max(source_truth), False),
        (psf, "PSF", psf_extent, "viridis", 0, np.max(psf), False),
        (arc_smooth, "Ideal arc: no subhalo", extent, "viridis", 0, arc_vmax, True),
        (arc, "Ideal arc: with subhalo", extent, "viridis", 0, arc_vmax, True),
        (perturbation, "Perturbation: with - without subhalo",
         extent, "RdBu_r", -perturbation_limit, perturbation_limit, True),
        (perturbation_snr, "Perturbation / noise (normalized residual, sigma)",
         extent, "RdBu_r", -snr_perturbation_limit, snr_perturbation_limit, True),
        (perturbation_relative, "Perturbation / no-subhalo arc (relative)",
         extent, "RdBu_r", -relative_limit, relative_limit, True),
    )

    fig, axes = plt.subplots(3, 4, figsize=(18, 12.5), layout="constrained")
    fig.suptitle(
        f"Euclid VIS-like mock with Pseudo-Jaffe subhalo: {DPIX:.1f} arcsec/pixel, "
        f"{NPIX}x{NPIX}, PSF FWHM {PSF_FWHM:.2f} arcsec; "
        f"b_sub={b_sub:.3f} arcsec, rt={tidal_radius:.3f} arcsec "
        f"at ({sub_x:.2f}, {sub_y:.2f}) arcsec"
    )
    for ax, (values, title, panel_extent, cmap, vmin, vmax, mark) in zip(axes.flat, panels):
        im = ax.imshow(values, origin="lower", extent=panel_extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("arcsec")
        ax.set_ylabel("arcsec")
        if mark:
            ax.scatter(sub_x, sub_y, s=120, facecolors="none", edgecolors="white", linewidths=1.2)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(data_dir / "sim_preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    peak_snr = float(np.nanmax(np.abs(perturbation_snr[~mask])))
    print(f"Saved mock to {data_dir}")
    print(
        f"Injected b_sub={b_sub:.3f} arcsec at (x, y)=({sub_x:.2f}, {sub_y:.2f}) arcsec; "
        f"tidal radius {tidal_radius:.4f} arcsec"
    )
    print(
        f"Preview pixels: {int((~mask).sum())}; peak |perturbation|/noise: {peak_snr:.2f} sigma; "
        f"PSF sigma: {PSF_SIGMA:.4f} arcsec"
    )
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--b-sub", type=float, default=B_SUB,
                        help="Pseudo-Jaffe subhalo strength in arcsec")
    parser.add_argument("--sub-x", type=float, default=SUB_X, help="Image-plane x (arcsec)")
    parser.add_argument("--sub-y", type=float, default=SUB_Y, help="Image-plane y (arcsec)")
    main(**vars(parser.parse_args()))
