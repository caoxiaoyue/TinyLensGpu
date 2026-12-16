"""Controlled EPL slope scan. Run once against 8c3e3a5 (--legacy), once against HEAD."""

import argparse
import csv
import sys

import numpy as np
from scipy.ndimage import binary_dilation

from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig, make_grid_2d
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, PixelizedSourceModel, Shear

SIDE = 24
N = 12
SIGMA = 0.03
R = np.hypot(*make_grid_2d(SIDE, 0.1, 1))
FIT = R > 1.1
ARC = FIT | (R < 0.32) | (R > 0.83)


def simulator(gamma, **masks):
    model = PhysicalModel(
        lens_mass=[
            EPL(
                theta_E=0.6,
                gamma=float(gamma),
                e1=0.08,
                e2=-0.04,
                center_x=0.0,
                center_y=0.0,
            ),
            Shear(gamma1=0.03, gamma2=-0.02),
        ],
        source_light=[
            PixelizedSourceModel(
                n=N, regularization_type="first-order", log_lambda_reg=0.0
            )
        ],
        lens_light=[],
    )
    return PixelizedLensSimulator(model, SimulatorConfig(0.1, SIDE, mask=FIT, **masks))


def scan(legacy):
    # Analytic exponential (Sersic n=1), delta PSF, no foreground subtraction error.
    x, y = simulator(2.0).ray_trace_seed()
    data = np.exp(-np.hypot(x - 0.04, y + 0.02) / 0.055)
    data += np.random.default_rng(42).normal(0, SIGMA, data.shape)
    # Proper Gaussian first-difference prior, fixed across the scan.
    diff = np.diff(np.eye(N), axis=0)
    lap = diff.T @ diff
    prior = 10 * (np.kron(lap, np.eye(N)) + np.kron(np.eye(N), lap)) + 1e-4 * np.eye(
        N * N
    )
    log_prior = np.linalg.slogdet(prior)[1]
    cases = (
        {"A": ARC, "B": FIT | np.logical_not(binary_dilation(~ARC)), "C": FIT}
        if legacy
        else {"D": ARC}
    )
    for label, region in cases.items():
        masks = (
            {"source_seed_mask": ARC, "source_support_mask": region}
            if legacy
            else {"arc_mask": ARC}
        )
        for gamma in np.linspace(1.7, 2.3, 31):
            sim = simulator(gamma, **masks)
            # Delta PSF: use L directly so FFT roundoff cannot hide zero rows.
            matrix = np.asarray(sim.build_mapping_matrix(use_subgrid=False), dtype=float)
            escaped = np.mean(~matrix[~region[~FIT]].any(axis=1))
            curvature = matrix.T @ matrix / SIGMA**2 + prior
            pixels = np.linalg.solve(curvature, matrix.T @ data / SIGMA**2)
            chi2 = np.sum(((matrix @ pixels - data) / SIGMA) ** 2)
            penalty = pixels @ prior @ pixels
            log_curv = np.linalg.slogdet(curvature)[1]
            log_z = -0.5 * (chi2 + penalty + log_curv - log_prior)
            yield label, gamma, escaped, chi2, penalty, log_curv, log_prior, log_z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "gamma",
            "escaped",
            "chi2",
            "penalty",
            "log_curv",
            "log_prior",
            "log_z_without_data_constant",
        ]
    )
    writer.writerows(scan(parser.parse_args().legacy))
