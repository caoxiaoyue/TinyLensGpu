"""Fixed-mass source recovery benchmark for issue 28."""

from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import convolve2d
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import (
    EPL,
    SIE,
    SIS,
    GaussianEllipse,
    PhysicalModel,
    Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import MixtureCDFConfig, UnstructuredConfig

SCALE = 0.07
Y, X = (np.indices((32, 32)) - 15.5) * SCALE
R = np.hypot(X, Y)
MASK = (R < 0.32) | (R > 0.97)
SUPPORT = (R < 0.21) | (R > 1.08)
PSF = np.exp(-np.square(np.arange(-2, 3) / 0.85) / 2)
PSF = np.outer(PSF, PSF) / PSF.sum() ** 2
SY, SX = (np.indices((64, 64)) - 31.5) * 0.01


def truth(scene, x, y):
    if scene == "extended":
        return np.exp(-np.hypot(x - 0.05, (y + 0.03) / 0.8) / 0.105)

    def g(cx, cy, a, b):
        return np.exp(-0.5 * (((x - cx) / a) ** 2 + ((y - cy) / b) ** 2))

    if scene == "compact":
        return np.exp(-np.hypot(x - 0.09, y - 0.04) / 0.036)
    if scene == "pair":
        return (
            g(-0.16, 0, 0.037, 0.043)
            + 0.75 * g(0.16, 0, 0.044, 0.04)
            + 0.065 * g(0, 0, 0.13, 0.026)
        )
    if scene == "clumps":
        return (
            g(-0.12, -0.1, 0.04, 0.05)
            + 0.7 * g(0.1, 0.13, 0.04, 0.03)
            + 0.5 * g(0.13, -0.09, 0.05, 0.035)
        )
    if scene == "core":
        return g(0.06, -0.04, 0.029, 0.029) + 0.08 * g(0, 0, 0.17, 0.11)
    if scene == "crossing":
        return g(0, 0, 0.16, 0.034)
    raise ValueError(scene)


def masses(lens, radius=0.56):
    if lens == "sis":
        return [SIS(radius, 0.0, 0.0)]
    if lens == "sie":
        main = SIE(radius, 0.12, -0.05, 0.0, 0.0)
    elif lens == "epl":
        main = EPL(radius, 2.08, 0.12, -0.05, 0.0, 0.0)
    else:
        raise ValueError(lens)
    return [main, Shear(-0.035, 0.025)]


@lru_cache(None)
def mock(scene, lens):
    y, x = (np.indices((64, 64)) - 31.5) * SCALE / 2
    bx, by = x.copy(), y.copy()
    for mass in masses(lens):
        dx, dy = mass.deriv(x=jnp.asarray(x), y=jnp.asarray(y))
        bx -= np.asarray(dx)
        by -= np.asarray(dy)
    signal = truth(scene, bx, by).reshape(32, 2, 32, 2).mean((1, 3))
    signal[SUPPORT] = 0
    foreground = 0.08 * np.exp(-(x * x + y * y) / (2 * 0.19**2)) / (2 * np.pi * 0.19**2)
    foreground = foreground.reshape(32, 2, 32, 2).mean((1, 3))
    return convolve2d(signal, PSF, "same"), convolve2d(foreground, PSF, "same")


def build(image, sigma, ref, lens, side, method, **settings):
    if method in ("uniform", "mixture_cdf"):
        options = {
            "n": side,
            "source_grid_type": method,
            "interpolation": "cubic_hermite",
        }
    else:
        placement, prior = method.split("_")
        config = {
            "weighting": placement,
            "first_order_method": prior,
            "seed": settings.pop("anchor_seed", 41),
            "power": 1,
            "mixing_fraction": 0.5,
            "bandwidth_scale": 5,
            "reg_bandwidth_scale": 8,
            "max_neighbors": side**2,
            "max_reg_neighbors": side**2,
            "chunk_size": 128,
        }
        config.update(settings)
        options = {
            "n_nodes": side**2,
            "source_grid_type": "unstructured",
            "unstructured_config": UnstructuredConfig(**config),
        }
    if method == "mixture_cdf":
        options["mixture_cdf_config"] = MixtureCDFConfig(weighting="snr", power=2)
    source = PixelizedSourceModel(log_lambda_reg=0.0, **options)
    source.log_lambda_reg.to_dynamic()
    physical = PhysicalModel(
        lens_mass=masses(lens, None),
        source_light=[source],
        lens_light=[GaussianEllipse(1.0, 0.19, 0.0, 0.0, 0.0, 0.0)],
    )
    return PixelizedImageProbModel(
        image,
        np.full_like(image, sigma),
        PSF,
        SCALE,
        physical,
        mask=MASK,
        nsub=2,
        source_support_mask=SUPPORT,
        adapt_image=ref if method == "mixture_cdf" else None,
        source_seed_image=ref if method.startswith("brightness") else None,
    )


@jax.jit
def raster(result):
    return result.evaluate_source(SX, SY)


@contextmanager
def bind(obj, **values):
    saved = {key: getattr(obj, key) for key in values}
    try:
        for key, value in values.items():
            setattr(obj, key, value)
        yield
    finally:
        for key, value in saved.items():
            setattr(obj, key, value)


def compile_scan(model):
    """Trace evaluate with observation and placement arrays as inputs.

    Mass stays dynamic to disable fixed-design caches. Only strength varies
    within a scan. Restore the template immediately after JAX tracing.
    """
    grid = model.sim_obj.grid_builder

    @jax.jit
    def scan(data, noise, logdet, geometry):
        with (
            bind(model, data_1d=data, noise_1d=noise, logdet_C=logdet),
            bind(grid, **geometry),
        ):
            strengths = jnp.linspace(-3.0, 5.0, 17)

            def fit(power):
                return model.evaluate(jnp.stack((0.56, jnp.log(10.0) * power)))

            results = jax.vmap(fit)(strengths)
            i = jnp.argmax(results.log_evidence)
            return (
                jax.tree.map(lambda v: v[i], results),
                strengths[i],
                results.log_evidence,
            )

    return scan


SCANS = {}


def recover(scene, lens, sigma, seed, side, method, **settings):
    signal, foreground = mock(scene, lens)
    ref = signal + np.random.default_rng(seed).normal(size=signal.shape) * sigma
    image = ref + foreground
    model = build(image, sigma, ref, lens, side, method, **settings)
    grid = model.sim_obj.grid_builder
    geometry = {
        key: getattr(grid, key)
        for key in ("weights", "anchors")
        if getattr(grid, key, None) is not None
    }
    inputs = (model.data_1d, model.noise_1d, model.logdet_C, geometry)
    key = (lens, side, method.split("_")[-1], tuple(sorted(settings.items())))
    if key not in SCANS:
        SCANS[key] = compile_scan(model)
    scan = SCANS[key]
    result, power, scores = jax.block_until_ready(scan(*inputs))
    if not np.isfinite(scores).all() or np.min(scores) <= -1e10:
        diag = model.grid_diagnostics(jnp.array([0.56, 0.0]))
        if diag is not None and not diag["valid"]:
            return {
                "status": "coverage" if diag["uncovered_rays"] else "grid",
                "missing": int(diag["uncovered_rays"]),
            }
        return {"status": "evidence"}
    times = []
    for _ in range(5):
        start = perf_counter()
        jax.block_until_ready(scan(*inputs))
        times.append(1000 * (perf_counter() - start))
    z, valid = map(np.asarray, raster(result))
    if not valid.all():
        return {"status": "query", "missing": int((~valid).sum())}
    t = truth(scene, SX, SY)
    bridge = (abs(SX) < 0.06) & (abs(SY) < 0.04)
    fields = {}
    if scene == "pair":
        fields = {
            "bridge_truth": t[bridge].sum() * 1e-4,
            "bridge_flux": z[bridge].sum() * 1e-4,
            "bridge_bias": z[bridge].sum() / t[bridge].sum() - 1,
        }
    peak = np.unravel_index(t.argmax(), t.shape)
    local = np.hypot(SX - SX[peak], SY - SY[peak]) < 0.065
    return dict(
        status="ok",
        nrmse=np.linalg.norm(z - t) / np.linalg.norm(t),
        flux_bias=z.sum() / t.sum() - 1,
        local_bias=z[local].sum() / t[local].sum() - 1,
        peak_bias=z.max() / t.max() - 1,
        offset=np.linalg.norm(np.subtract(peak, np.unravel_index(z.argmax(), z.shape)))
        * 0.01,
        log10_strength=float(power),
        evidence=float(result.log_evidence),
        lens_flux=float(result.lens_amplitudes[0]),
        ms=np.median(times),
        residual=np.sqrt(
            np.mean(((np.asarray(result.model_image) - image)[~MASK] / sigma) ** 2)
        ),
        **fields,
    )


SCENES = ("extended", "compact", "pair", "clumps", "core", "crossing")
LENSES = ("sis", "sie", "epl")
METHODS = (
    "uniform",
    "mixture_cdf",
    "uniform_graph",
    "uniform_mls",
    "brightness_graph",
    "brightness_mls",
)
VARIANTS = {
    "base": {},
    "mix80": {"mixing_fraction": 0.8},
    "narrow": {"bandwidth_scale": 3.0},
    "wide": {"bandwidth_scale": 7.0},
    "kde5": {"reg_bandwidth_scale": 5.0},
    "damp": {"first_order_damping": 0.1},
    "restart": {"anchor_seed": 73},
}


def study(runtime=False):
    import csv
    import sys
    from itertools import product

    fields = [
        "variant",
        "scene",
        "lens",
        "sigma",
        "seed",
        "side",
        "method",
        "status",
        "missing",
        "snr",
        "nrmse",
        "flux_bias",
        "local_bias",
        "peak_bias",
        "offset",
        "bridge_truth",
        "bridge_flux",
        "bridge_bias",
        "residual",
        "lens_flux",
        "log10_strength",
        "evidence",
        "ms",
    ]
    writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    writer.writeheader()
    variants = {"runtime": {}} if runtime else VARIANTS
    for variant, settings in variants.items():
        if variant == "runtime":
            cases = product(
                ("epl",), (24, 30), SCENES, (0.015,), (41, 42, 43), METHODS[:2]
            )
        elif variant == "base":
            cases = product(
                LENSES, (12, 18), SCENES, (0.015, 0.04), (41, 42, 43), METHODS
            )
        else:
            cases = product(
                ("epl",), (12,), SCENES, (0.015,), (41, 42, 43), METHODS[4:]
            )
        for lens, side, scene, sigma, seed, method in cases:
            row = recover(scene, lens, sigma, seed, side, method, **settings)
            writer.writerow(
                dict(
                    variant=variant,
                    scene=scene,
                    lens=lens,
                    side=side,
                    sigma=sigma,
                    seed=seed,
                    method=method,
                    snr=mock(scene, lens)[0][~MASK].max() / sigma,
                    **row,
                )
            )
            sys.stdout.flush()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        action="store_true",
        help="Larger square grids for runtime matching",
    )
    with jax.experimental.enable_x64():
        study(parser.parse_args().runtime)
