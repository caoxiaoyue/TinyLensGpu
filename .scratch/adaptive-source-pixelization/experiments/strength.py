"""Reproduce the fixed-grid strength calibration on CPU in double precision."""

import argparse
import csv
from itertools import product
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import softmax

from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d
from TinyLensGpu.Inference import StagePosterior
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, PixelizedSourceModel
from TinyLensGpu.utils.lensing.mapping import UniformSourceGrid
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFConfig

SLOPES = np.linspace(1.8, 2.4, 25)
LOG10 = np.arange(-9, 10.01, 0.05).round(2)
NOISE = 0.04
DPIX = 0.09
ORDERS = ("zero-order", "first-order", "second-order")
OUTPUT = Path(__file__).with_name("strength.csv")


def lens(gamma):
    return EPL(0.62, float(gamma), 0.09, -0.04, 0.0, 0.0)


def rays(gamma):
    x, y = make_grid_2d(22, DPIX)
    ax, ay = lens(gamma).deriv(x, y)
    return (x - ax).ravel(), (y - ay).ravel()


def brightness(x, y, width, peak):
    return peak * np.exp(
        -0.5 * (((x - 0.06) / width) ** 2 + ((y + 0.03) / (0.7 * width)) ** 2)
    )


def design(grid, ray):
    weights, indices, _ = grid.stencil(*ray)
    matrix = np.zeros((weights.shape[0], grid.x_axis.size**2))
    np.add.at(matrix, (np.arange(len(matrix))[:, None], np.asarray(indices)), weights)
    return matrix / NOISE


def surface(designs, data, precision):
    """Marginalize in detector space using the spectrum of F R^-1 F.T."""
    lower = np.linalg.cholesky(precision)
    scores = []
    for f in designs:
        u, singular, _ = np.linalg.svd(
            solve_triangular(lower, f.T, lower=True).T, full_matrices=False
        )
        ratio = singular[:, None] ** 2 / 10**LOG10
        gain = (data @ u) ** 2 @ (ratio / (1 + ratio))
        scores.append(
            -0.5
            * (
                data @ data
                - gain
                + np.log1p(ratio).sum(axis=0)
                + data.size * np.log(2 * np.pi * NOISE**2)
            )
        )
    return np.array(scores)


def summarize(scores, limits):
    selected = (LOG10 >= limits[0]) & (LOG10 <= limits[1])
    logs = LOG10[selected]
    z = scores[:, selected]
    i, j = np.unravel_index(z.argmax(), z.shape)
    w = softmax(z)
    a = SLOPES[:, None] - w.sum(axis=1) @ SLOPES
    b = logs - w.sum(axis=0) @ logs
    corr = (w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum())
    return dict(
        gamma=SLOPES[i],
        log10_lambda=logs[j],
        score=z[i, j],
        hit=int(j in (0, len(logs) - 1)),
        corr=corr,
    )


def boundary_matrix(n, order):
    """Independent index-unit endpoint rows for anchor sensitivity."""
    nodes = np.eye(n * n).reshape(n, n, -1)
    rows = []
    for lines in (nodes, nodes.transpose(1, 0, 2)):
        for end in (lines, lines[:, ::-1]):
            rows.append(end[:, 0])
            if order == "second-order":
                rows.append(end[:, 1] - end[:, 0])
    a = np.vstack(rows)
    return a.T @ a


def replay(n, settings, fixed, image, row, scores, bounds):
    """Check the grid optimum and transfer the marginal log-strength median."""

    def fit(value):
        source = PixelizedSourceModel(n, log_lambda_reg=value, **settings)
        model = PhysicalModel(
            lens_mass=[lens(row["adopted_gamma"])], source_light=[source]
        )
        prob = PixelizedImageProbModel(
            image,
            np.full_like(image, NOISE),
            np.ones((1, 1)),
            DPIX,
            model,
            nsub=1,
            solver_type="cholesky",
            **fixed,
        )
        return float(prob.evaluate().log_evidence)

    optimum = row["adopted_log10_lambda"] * np.log(10.0)
    row["dense_score"] = fit(optimum)
    np.testing.assert_allclose(row["dense_score"], row["wide_score"], atol=1e-6, rtol=0)
    logs = LOG10 * np.log(10.0)
    use = (logs >= bounds[0] - 1e-10) & (logs <= bounds[1] + 1e-10)
    name = "log_lambda_reg"
    stage = StagePosterior(logs[use, None], softmax(scores[:, use]).sum(axis=0), [name])
    inherited = stage.gaussian(name, model="PixelizedSource", attr=name, limits=bounds)
    median, sigma = inherited.prior_settings
    row.update(
        stage_ln_lambda=median, stage_sigma=sigma, stage_score=fit(stage.fixed(name))
    )
    np.testing.assert_allclose(row["stage_score"], fit(median), atol=1e-7, rtol=0)


def run():
    traced = [rays(g) for g in SLOPES]
    truth = rays(2.1)
    noise = np.random.default_rng(1301).normal(size=(22, 22)) * NOISE
    for (width, peak), n, half, kind in product(
        [(0.065, 1.0), (0.18, 3.0)], [8, 14], [0.38, 0.65], ["uniform", "mixture_cdf"]
    ):
        image = brightness(*truth, width, peak).reshape(noise.shape) + noise
        bbox = np.array([-half, half, -half, half], dtype=np.float64)
        if kind == "uniform":
            grid = UniformSourceGrid.from_bbox(n, bbox)
            axes = dict(source_bbox=bbox)
            fixed = dict(fixed_source_bbox=bbox)
        else:
            config = MixtureCDFConfig(weighting="snr", power=2)
            weights = config.seed_weights(
                image, np.full_like(image, NOISE), np.zeros_like(image, bool)
            )
            grid = config.grid(n, bbox, *truth, weights)
            axes = dict(source_grid=grid)
            fixed = dict(fixed_source_grid=grid)
        s = brightness(*grid.coordinates.T, width, peak)
        designs = [design(grid, ray) for ray in traced]
        for geometry, order in product(["pixel", "metric_energy"], ORDERS):
            settings = dict(
                strength_prior="calibrated",
                source_grid_type=kind,
                mixture_cdf_config=config if kind == "mixture_cdf" else None,
                regularization_geometry=geometry,
                regularization_type=order,
                adaptive_reg_weighting_scheme="derivative",
            )
            source = PixelizedSourceModel(n, log_lambda_reg=0.0, **settings)
            prior = source.regularization(**axes)
            interior, anchor = prior.energy_terms(s)
            precision = np.asarray(prior.matrix())
            data = image.ravel() / NOISE
            scores = surface(designs, data, precision)
            bounds = np.asarray(source.log_lambda_reg.limits)
            adopted = np.round(bounds / np.log(10.0), 10)
            row = dict(
                width=width,
                peak=peak,
                n=n,
                half=half,
                grid=kind,
                geometry=geometry,
                order=order,
                interior=float(interior),
                anchor=float(anchor),
            )
            for label, limits in [
                ("wide", (-9, 10)),
                ("old", (-3, 4)),
                ("adopted", adopted),
            ]:
                for key, value in summarize(scores, limits).items():
                    row[label + "_" + key] = value
            assert not row["adopted_hit"]
            assert row["adopted_gamma"] == row["wide_gamma"]
            assert row["adopted_log10_lambda"] == row["wide_log10_lambda"]
            if order == "zero-order":
                assert anchor == 0
            np.testing.assert_allclose(row["adopted_corr"], row["wide_corr"], atol=1e-6)
            replay(n, settings, fixed, image, row, scores, bounds)
            # Profile over strength at the injecting slope for alternative anchors.
            central = len(SLOPES) // 2
            if order != "zero-order":
                boundary = boundary_matrix(n, order)
                np.testing.assert_allclose(s @ boundary @ s, anchor, atol=1e-10)
            for factor in (0.1, 10.0):
                delta = 0.0
                if order != "zero-order":
                    trial = surface(
                        [designs[central]], data, precision + (factor - 1) * boundary
                    )
                    delta = trial.max() - scores[central].max()
                row[f"delta_anchor_{factor:g}"] = delta
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write", action="store_true", help="replace retained calibration"
    )
    args = parser.parse_args()
    with jax.experimental.enable_x64():
        rows = list(run())
    if args.write:
        with OUTPUT.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with OUTPUT.open() as stream:
            for row, expected in zip(rows, csv.DictReader(stream), strict=True):
                assert row.keys() == expected.keys()
                for key, value in row.items():
                    if isinstance(value, str):
                        assert value == expected[key]
                    else:
                        np.testing.assert_allclose(
                            value,
                            float(expected[key]),
                            rtol=1e-8,
                            atol=1e-7,
                            err_msg=key,
                        )
    print(f"{len(rows)} fits verified")
