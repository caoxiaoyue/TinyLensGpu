"""Generate the Gaussian-source mock with an added compact Sersic core.

The saved source-seed mask uses the simulated, PSF-convolved ideal arc.
It is therefore an idealized input intended for the single-stage mock fit.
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

from epl_lens_light_utils import DPIX, ROOT, annular_source_seed


SOURCE_CENTER = dict(center_x=0.1, center_y=0.1)
TRUTH = {
    "mass": dict(theta_E=1.0, gamma=2.3, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0),
    "shear": dict(gamma1=0.05, gamma2=0.05),
    "source": dict(flux=1.0, sigma=0.15, e1=0.0, e2=0.0, **SOURCE_CENTER),
    # Equal magnitude and zero point give the added core unit intrinsic flux.
    "compact_source": dict(
        R_sersic=0.1, n_sersic=3.5, e1=0.0, e2=0.0,
        magnitude=22.0, mag_zero_point=22.0, **SOURCE_CENTER,
    ),
    "lens_light": dict(
        R_sersic=1.0, n_sersic=4.0, Ie=1.0,
        e1=0.1, e2=0.0, center_x=0.0, center_y=0.0,
    ),
}
NPIX = 100
BACK_RMS = 0.05
EXP_TIME = 100.0
RADIUS = 2.0
SEED = 42


def main(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    if data_dir.exists() and any(data_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing mock data in {data_dir}")

    phys = PhysicalModel(
        lens_mass=[EPL(**TRUTH["mass"]), Shear(**TRUTH["shear"])],
        source_light=[
            GaussianEllipse(**TRUTH["source"]),
            SersicEllipse(**TRUTH["compact_source"]),
        ],
        lens_light=[SersicEllipse(**TRUTH["lens_light"])],
    )
    x_psf, y_psf = make_grid_2d(21, DPIX)
    psf = GaussianEllipse(
        flux=1.0, sigma=0.04, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    ).light(x=x_psf, y=y_psf)
    psf = np.asarray(psf / psf.sum())
    sim = LensSimulator(phys, SimulatorConfig(dpix=DPIX, npix=NPIX, psf_kernel=psf, nsub=16))
    arc, lens_light = [np.asarray(x) for x in sim.simulate(ret_each_plane=True)]
    ideal = arc + lens_light
    noise_map = np.sqrt(np.maximum(ideal, 0.0) / EXP_TIME + BACK_RMS**2)
    image = ideal + np.random.default_rng(SEED).normal(0.0, noise_map)

    xgrid, ygrid = make_grid_2d(NPIX, DPIX)
    radius = np.hypot(np.asarray(xgrid), np.asarray(ygrid))
    mask = radius > RADIUS
    seed_mask, (inner, outer) = annular_source_seed(arc, noise_map, mask)

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, array in (
        ("image.fits", image), ("noise.fits", noise_map), ("psf.fits", psf),
        ("mask.fits", mask.astype(np.uint8)), ("source_seed_mask.fits", seed_mask.astype(np.uint8)),
        ("arc_ideal.fits", arc), ("lens_light_ideal.fits", lens_light),
    ):
        fits.writeto(data_dir / name, np.asarray(array, dtype=np.float32), overwrite=False)
    with (data_dir / "truth.json").open("x") as stream:
        json.dump(TRUTH, stream, indent=2)

    extent = [-NPIX * DPIX / 2, NPIX * DPIX / 2] * 2
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    image_vmax = np.percentile(image[~mask], 99.5)
    panels = (
        (image, "Noisy image", "viridis", 0, image_vmax),
        (lens_light, "Ideal lens light", "viridis", 0, image_vmax),
        (arc, "Ideal lensed source", "viridis", 0, np.max(arc)),
        (np.where(mask, np.nan, arc / noise_map), "Ideal arc / total noise", "viridis", 0, None),
        (mask, "Data mask (white = excluded)", "gray", 0, 1),
        (seed_mask, "Ideal arc seed mask (white = excluded)", "gray", 0, 1),
    )
    for ax, (values, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        im = ax.imshow(values, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("arcsec")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(data_dir / "sim_preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved mock to {data_dir}")
    print(f"Data pixels: {int((~mask).sum())}; ideal arc seed: {inner:.3f}-{outer:.3f} arcsec")
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    main(**vars(parser.parse_args()))
