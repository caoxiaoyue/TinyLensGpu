"""Generate the shared source-only mock data."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from matplotlib import pyplot as plt

from TinyLensGpu.ForwardSimulation import SimulatorConfig, LensSimulator, make_grid_2d
from TinyLensGpu.PhysicalModel import PhysicalModel, SersicEllipse, SIE, Shear, GaussianEllipse
from TinyLensGpu.utils.geometry import phi_q2_ellipticity

if __package__:
    from .source_config import IMAGE_POSITIONS
else:
    from source_config import IMAGE_POSITIONS


def main(*, show_positions=False, data_dir=None):
    data_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent / "data"
    e1_l, e2_l = phi_q2_ellipticity(90*np.pi/180, 0.9)

    phy_model = PhysicalModel(
        lens_mass=[
            SIE(theta_E=1.5, e1=e1_l, e2=e2_l, center_x=0.0, center_y=0.0),
            Shear(gamma1=0.05, gamma2=0.05),
        ],
        source_light=[
            SersicEllipse(R_sersic=0.3, n_sersic=1.0, e1=0.05, e2=0.05, center_x=0.0, center_y=0.3, Ie=1.0)
        ],
        lens_light=[],
    )

    x_psf, y_psf = make_grid_2d(21, 0.074)
    psf_kernel = GaussianEllipse(flux=1.0, sigma=0.05, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0).light(x=x_psf, y=y_psf)
    psf_kernel = np.asarray(psf_kernel / psf_kernel.sum())
    sim_config = SimulatorConfig(dpix=0.074, npix=200, psf_kernel=psf_kernel, nsub=16)
    img_2d = LensSimulator(phy_model, sim_config).simulate()

    plt.figure()
    if show_positions:
        hw = sim_config.dpix * sim_config.npix / 2
        plt.imshow(img_2d, origin="lower", extent=[-hw, hw, -hw, hw])
        positions = np.asarray(IMAGE_POSITIONS)
        plt.scatter(positions[:, 0], positions[:, 1], marker="x", color="red")
    else:
        plt.imshow(img_2d, origin="lower")
    plt.colorbar()
    plt.show()

    noise_map = np.sqrt(img_2d / 300 + 0.1**2)
    noisy_image = img_2d + np.random.normal(0, noise_map)
    plt.figure()
    plt.imshow(noisy_image / noise_map, origin="lower")
    plt.colorbar()
    plt.show()

    data_dir.mkdir(parents=True, exist_ok=True)
    fits.writeto(data_dir / "image.fits", np.asarray(noisy_image), overwrite=True)
    fits.writeto(data_dir / "noise.fits", np.asarray(noise_map), overwrite=True)
    fits.writeto(data_dir / "psf.fits", np.asarray(psf_kernel), overwrite=True)


if __name__ == "__main__":
    main()
