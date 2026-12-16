"""Paired CPU profile experiment. See docs/validation/source-recovery.md."""

from dataclasses import asdict, dataclass, replace
from functools import cache, partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import convolve
from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
    _project_rays,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    EPL,
    GaussianEllipse,
    PhysicalModel,
    PixelizedSourceModel,
)
from TinyLensGpu.utils.lensing.mapping import UniformSourceGrid, infer_source_bbox
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFConfig


def check_profile():
    # One detector datum, unit noise, source response 2, prior precision 4.
    # The marginal variance at lambda=1 is 2, posterior mean is 3/4.
    score, source = profile(
        np.array([[2.0]]), np.array([3.0]), np.array([[4.0]]), np.array([0.0])
    )
    np.testing.assert_allclose(score, -0.5 * (4.5 + np.log(4 * np.pi)))
    np.testing.assert_allclose(source, [0.75])


def profile(f, data, precision, logs):
    """Whitened Gaussian evidence over natural log strengths, MAP at best."""
    eigen, vectors = eigh(f.T @ f, precision)
    rhs = vectors.T @ (f.T @ data)
    strength = np.exp(logs)
    denom = np.maximum(eigen[:, None], 0) + strength
    scores = -0.5 * (
        data @ data
        + data.size * np.log(2 * np.pi)
        - (rhs**2) @ (1 / denom)
        + np.log(denom / strength).sum(axis=0)
    )
    j = scores.argmax()
    return scores, vectors @ (rhs / denom[:, j])


def check_dense(case, config, n, row, operator=False):
    image, reference, sigma = observation(case, config.joint)
    source = PixelizedSourceModel(
        n, log_lambda_reg=row["log_lambda"], **settings(config)
    )
    model = PhysicalModel(
        lens_mass=[lens(row["gamma"])],
        source_light=[source],
        lens_light=[light()] if config.joint else [],
    )
    backend = PixelizedImageProbModelOperator if operator else PixelizedImageProbModel
    opts = (
        dict(
            solver_type="pcg",
            preconditioner_type="jacobi",
            evidence_logdet="slq",
            slq_probing_stride=n,
            slq_lanczos_steps=n * n,
            slq_seed=23,
        )
        if operator
        else {}
    )
    fit = backend(
        image,
        np.full_like(image, sigma),
        PSF,
        PIXEL,
        model,
        nsub=config.sub,
        adapt_image=reference,
        source_support_mask=support(config),
        source_seed_mask=seed_mask(),
        lens_light_regularization=EPS,
        **opts
    )
    if operator:
        fit.pcg_rtol = 1e-11
    result = fit.evaluate()
    if operator:
        assert result.solver_info.converged
    np.testing.assert_allclose(result.log_evidence, row["score"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.source_pixels, row["source"], atol=1e-7, rtol=0)
    return float(result.log_evidence) - row["score"]


SIDE, PIXEL, EPS = 18, 0.1, 1e-6
PSF = np.array([[0, 1, 0], [1, 6, 1], [0, 1, 0]]) / 10
SLOPES = np.arange(170, 251, 4) / 100
MIX = MixtureCDFConfig(weighting="snr", power=2)


@dataclass(frozen=True)
class Case:
    truth: float
    width: float
    x: float
    y: float
    sigma: float
    seed: int


@dataclass(frozen=True)
class Config:
    grid: str = "mixture_cdf"
    geometry: str = "metric_energy"
    order: str = "first-order"
    weighting: str = "derivative"
    projection: int = 0
    sub: int = 4
    interpolation: str = "bilinear"
    truncated: bool = False
    joint: bool = False


def settings(c):
    return dict(
        source_grid_type=c.grid,
        mixture_cdf_config=MIX if c.grid == "mixture_cdf" else None,
        regularization_geometry=c.geometry,
        regularization_type=c.order,
        adaptive_reg_weighting_scheme=c.weighting,
        adaptive_reg_rho=2.0,
        adaptive_reg_envelope="asinh",
        adaptive_reg_projection_n=c.projection or None,
        interpolation=c.interpolation,
        strength_prior="calibrated",
    )


def lens(gamma, theta=0.52):
    return EPL(theta, float(gamma), 0.09, -0.04, 0.0, 0.0)


def light():
    return GaussianEllipse(1.0, 0.25, 0.0, 0.0, 0.0, 0.0)


@cache
def rays(gamma, sub, theta=0.52):
    x, y = make_grid_2d(SIDE, PIXEL, sub)
    ax, ay = lens(gamma, theta).deriv(x, y)
    return (x - ax).ravel(), (y - ay).ravel()


def radius():
    return np.hypot(*make_grid_2d(SIDE, PIXEL))


def seed_mask():
    return (radius() < 0.22) | (radius() > 0.84)


def support(c):
    return radius() > 0.68 if c.truncated else np.zeros((SIDE, SIDE), bool)


def brightness(case, x, y):
    return np.exp(
        -0.5
        * (((x - case.x) / case.width) ** 2 + ((y - case.y) / (0.75 * case.width)) ** 2)
    )


def detector(values, sub):
    binned = np.asarray(values).reshape(SIDE, sub, SIDE, sub).mean(axis=(1, 3))
    return convolve(binned, PSF, mode="constant")


@cache
def foreground(sub):
    return detector(light().light(*make_grid_2d(SIDE, PIXEL, sub)), sub)


@cache
def observation(case, joint):
    arc = detector(brightness(case, *rays(case.truth, 12)), 12)
    noise = np.random.default_rng(case.seed).normal(size=arc.shape) if case.seed else 0
    full = arc + 0.15 * foreground(12) + case.sigma * noise
    return full if joint else full - 0.15 * foreground(12), full, case.sigma


def expand(a, sub):
    return np.repeat(np.repeat(a, sub, axis=0), sub, axis=1).ravel()


@partial(jax.jit, static_argnames=("n", "sub", "kind", "interp", "proj"))
def render(x, y, seeds, ref, allowed, *, n, sub, kind, interp, proj):
    mask = ~expand(seed_mask_np, sub)
    sx, sy = x[mask], y[mask]
    bbox = infer_source_bbox(sx, sy)
    grid = (
        MIX.grid(n, bbox, sx, sy, seeds)
        if kind == "mixture_cdf"
        else UniformSourceGrid.from_bbox(n, bbox)
    )

    def stencil(size):
        w, i, _ = grid.stencil(x, y, interpolation=interp, n=size)
        return w * allowed[:, None], i

    w, i = stencil(n)
    parents = expand(np.arange(SIDE**2).reshape(SIDE, SIDE), sub)
    f = jnp.zeros((SIDE**2, n * n)).at[parents[:, None], i].add(w / sub**2)
    pw, pi = stencil(proj) if proj else (w, i)
    u = _project_rays(ref, pw, pi, (proj or n) ** 2, sub, interpolation=interp)
    if proj:
        axis = jnp.linspace(0, proj - 1, n)
        u = jax.scipy.ndimage.map_coordinates(
            u.reshape(proj, proj),
            jnp.meshgrid(axis, axis, indexing="ij"),
            order=1,
            mode="nearest",
        ).ravel()
    return grid, f, u


@cache
def regularizer(c, n):
    source = PixelizedSourceModel(n, log_lambda_reg=0.0, **settings(c))
    lo, hi = np.asarray(source.log_lambda_reg.limits)
    logs = np.linspace(lo, hi, round((hi - lo) / np.log(10) * 20) + 1)

    @jax.jit
    def matrix(grid, u):
        x, y = grid.x_axis, grid.y_axis
        where = (
            dict(source_grid=grid)
            if c.grid == "mixture_cdf"
            else dict(source_bbox=(x[0], x[-1], y[0], y[-1]))
        )
        return source.regularization(projected_brightness=u, **where).matrix()

    return matrix, logs


def scan(case, c, n, slopes=SLOPES, theta=0.52):
    image, ref, sigma = observation(case, c.joint)
    seeds = MIX.seed_weights(ref, np.full_like(ref, sigma), seed_mask(), c.sub)
    positive = np.maximum(ref, 0)
    signal = expand(np.clip(positive / np.percentile(positive, 99.5), 0, 1), c.sub)
    allowed = expand(~support(c), c.sub)
    matrix, logs = regularizer(c, n)
    normal = image.size * np.log(sigma)
    data = image.ravel() / sigma
    if c.joint:
        # Integrate the single Gaussian foreground amplitude by whitening
        # its rank-one contribution to detector covariance.
        basis = foreground(c.sub).ravel() / sigma
        norm = np.linalg.norm(basis)
        direction = basis / norm
        factor = np.sqrt(1 + norm**2 / EPS)
        normal += np.log(factor)

        def whiten(a):
            return a + (1 / factor - 1) * np.multiply.outer(direction, direction @ a)

        data = whiten(data)
    best = None
    for gamma in slopes:
        grid, design, u = render(
            *rays(gamma, c.sub, theta),
            seeds,
            signal,
            allowed,
            n=n,
            sub=c.sub,
            kind=c.grid,
            interp=c.interpolation,
            proj=c.projection
        )
        f = (
            convolve(
                np.asarray(design).reshape(SIDE, SIDE, -1),
                PSF[:, :, None],
                mode="constant",
            ).reshape(SIDE**2, -1)
            / sigma
        )
        precision = np.asarray(matrix(grid, u))
        scores, source = profile(whiten(f) if c.joint else f, data, precision, logs)
        if not np.isfinite(scores).all():
            raise ArithmeticError((case, c, n, gamma))
        j = scores.argmax()
        score = scores[j] - normal
        if best is None or score > best["score"]:
            residual = image.ravel() / sigma - f @ source
            amp = 0.0
            if c.joint:
                amp = basis @ residual / (norm**2 + EPS)
                residual -= amp * basis
            best = dict(
                gamma=gamma,
                log_lambda=logs[j],
                score=score,
                clipped=int(j in (0, len(logs) - 1)),
                amp=amp,
                rms=np.sqrt(np.mean(residual**2)),
                source=source,
                grid=grid,
            )
    return best


seed_mask_np = seed_mask()


def check_recovery():
    test = Case(2.1, 0.08, 0.0, 0.0, 0.03, 0)
    grid = UniformSourceGrid.from_bbox(81, (-0.4, 0.4, -0.4, 0.4))
    s = brightness(test, *grid.coordinates.T)
    m = recovery(test, Config(grid="uniform"), grid, s)
    np.testing.assert_allclose([m["peak"], m["flux"]], 1.0, atol=0.005)
    assert m["dark"] < 0.001


@partial(jax.jit, static_argnames=("interp",))
def interpolate(grid, s, x, y, interp):
    w, i, _ = grid.stencil(x, y, interpolation=interp)
    return (w * s[i]).sum(axis=1)


def recovery(case, c, grid, s):
    x, y = make_grid_2d(81, 0.01)
    truth = brightness(case, x, y).ravel()
    fit = np.asarray(
        interpolate(grid, jnp.asarray(s), x.ravel(), y.ravel(), c.interpolation)
    )
    aperture = np.hypot(x - case.x, y - case.y).ravel() <= 0.23
    dark = truth < 0.01
    return dict(
        peak=fit.max(),
        flux=fit[aperture].sum() / truth[aperture].sum(),
        dark=np.abs(fit[dark]).mean(),
    )


SCENES = [
    (1.9, 0.065, 0.04, -0.02, 0.02),
    (2.1, 0.15, -0.08, 0.05, 0.04),
    (2.3, 0.065, 0.10, 0.04, 0.04),
]
DRAWS = {
    "control": [0],
    "primary": [2301, 2302, 2303],
    "replication": [2381, 2382, 2383],
}
BASE = Config()
VARIANTS = {
    "base": BASE,
    "uniform": replace(BASE, grid="uniform"),
    "pixel": replace(BASE, geometry="pixel"),
    "zero": replace(BASE, order="zero-order"),
    "second": replace(BASE, order="second-order"),
    "node": replace(BASE, weighting="node"),
    "coarse": replace(BASE, projection=5),
    "fine": replace(BASE, sub=8),
    "hermite": replace(BASE, interpolation="cubic_hermite"),
    "truncated": replace(BASE, truncated=True),
    "joint": replace(BASE, joint=True),
    "historical": Config("uniform", "pixel", "second-order", "node"),
}


def run():
    for variant, c in VARIANTS.items():
        print(variant, flush=True)
        for scene, (group, seeds), n in product(SCENES, DRAWS.items(), [8, 12]):
            for seed in seeds:
                case = Case(*scene, seed)
                row = scan(case, c, n)
                metrics = recovery(case, c, row.pop("grid"), row.pop("source"))
                yield dict(
                    variant=variant, group=group, **asdict(case), n=n, **row, **metrics
                )


def sensitivity():
    """Rescan noiseless baseline with fourfold finer slope steps and free radius."""
    for scene, n in product(SCENES, [8, 12]):
        case = Case(*scene, 0)
        coarse = scan(case, BASE, n)
        candidates = {
            theta: scan(case, BASE, n, np.arange(170, 251) / 100, theta)
            for theta in (0.51, 0.52, 0.53)
        }
        best = max(candidates, key=lambda t: candidates[t]["score"])
        print(
            case.truth,
            n,
            coarse["gamma"],
            candidates[0.52]["gamma"],
            best,
            candidates[best]["gamma"],
            flush=True,
        )


def checks():
    for variant, n in [
        ("base", 8),
        ("second", 12),
        ("historical", 8),
        ("joint", 8),
        ("coarse", 8),
        ("hermite", 8),
        ("truncated", 8),
        ("fine", 8),
    ]:
        case = Case(*SCENES[0], 2301)
        c = VARIANTS[variant]
        row = scan(case, c, n)
        print(variant, n, row["gamma"], check_dense(case, c, n, row), flush=True)
        if variant == "base":
            print("operator", check_dense(case, c, n, row, True), flush=True)


if __name__ == "__main__":
    import argparse
    import csv
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    with jax.experimental.enable_x64():
        check_profile()
        check_recovery()
        if args.sensitivity:
            sensitivity()
            raise SystemExit
        if args.checks:
            checks()
            raise SystemExit
        rows = list(run())
    path = Path(__file__).with_name("qualification.csv")
    if args.write:
        with path.open("w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open() as stream:
            for row, expected in zip(rows, csv.DictReader(stream), strict=True):
                for key, value in row.items():
                    if isinstance(value, str):
                        assert value == expected[key]
                    else:
                        np.testing.assert_allclose(
                            value, float(expected[key]), rtol=1e-8, atol=1e-7
                        )
    print(len(rows), "fits")
