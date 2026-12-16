"""Fixed-mass image and source recovery through the public dense fit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import convolve2d

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import (
    EPL,
    SIS,
    GaussianEllipse,
    PhysicalModel,
    Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import MixtureCDFConfig, UnstructuredConfig

SIGMA = 0.015
SCALE = 0.07
Y, X = (np.indices((32, 32)) - 15.5) * SCALE
R = np.hypot(X, Y)
MASK = (R < 0.32) | (R > 0.97)
SUPPORT = (R < 0.21) | (R > 1.08)
PSF = np.exp(-np.square(np.arange(-2, 3) / 0.85) / 2)
PSF = np.outer(PSF, PSF) / PSF.sum() ** 2
SY, SX = (np.indices((64, 64)) - 31.5) * 0.01


def observation(scene, method, *, bandwidth_scale=5):
    """Reproduce the 144-coefficient controls with the mass fixed at truth."""

    def truth(x, y):
        if scene == "extended":
            return np.exp(-np.hypot(x - 0.05, (y + 0.03) / 0.8) / 0.105)

        def knot(cx, a, b):
            return np.exp(-0.5 * (((x - cx) / a) ** 2 + (y / b) ** 2))

        return (
            knot(-0.16, 0.037, 0.043)
            + 0.75 * knot(0.16, 0.044, 0.04)
            + 0.065 * knot(0, 0.13, 0.026)
        )

    masses = (
        [SIS(0.56, 0.0, 0.0)]
        if scene == "extended"
        else [EPL(0.56, 2.08, 0.12, -0.05, 0.0, 0.0), Shear(-0.035, 0.025)]
    )
    y, x = (np.indices((64, 64)) - 31.5) * SCALE / 2
    bx, by = x.copy(), y.copy()
    for mass in masses:
        dx, dy = mass.deriv(x=jnp.asarray(x), y=jnp.asarray(y))
        bx -= np.asarray(dx)
        by -= np.asarray(dy)
    signal = truth(bx, by).reshape(32, 2, 32, 2).mean((1, 3))
    signal[SUPPORT] = 0
    foreground = 0.08 * np.exp(-(x * x + y * y) / (2 * 0.19**2)) / (2 * np.pi * 0.19**2)
    foreground = foreground.reshape(32, 2, 32, 2).mean((1, 3))
    ref = (
        convolve2d(signal, PSF, "same")
        + np.random.default_rng(41).normal(size=signal.shape) * SIGMA
    )
    image = ref + convolve2d(foreground, PSF, "same")
    if method == "brightness_graph":
        config = UnstructuredConfig(
            weighting="brightness",
            first_order_method="graph",
            seed=41,
            power=1,
            mixing_fraction=0.5,
            bandwidth_scale=bandwidth_scale,
            reg_bandwidth_scale=8,
            max_neighbors=144,
            max_reg_neighbors=144,
            chunk_size=128,
        )
        options = {
            "n_nodes": 144,
            "source_grid_type": "unstructured",
            "unstructured_config": config,
        }
    else:
        options = {
            "n": 12,
            "source_grid_type": method,
            "interpolation": "cubic_hermite",
        }
    if method == "mixture_cdf":
        options["mixture_cdf_config"] = MixtureCDFConfig(weighting="snr", power=2)
    source = PixelizedSourceModel(log_lambda_reg=0.0, **options)
    source.log_lambda_reg.to_dynamic()
    physical = PhysicalModel(
        lens_mass=masses,
        source_light=[source],
        lens_light=[GaussianEllipse(1.0, 0.19, 0.0, 0.0, 0.0, 0.0)],
    )
    model = PixelizedImageProbModel(
        image,
        np.full_like(image, SIGMA),
        PSF,
        SCALE,
        physical,
        mask=MASK,
        nsub=2,
        source_support_mask=SUPPORT,
        adapt_image=ref if method == "mixture_cdf" else None,
        source_seed_image=ref if method == "brightness_graph" else None,
    )
    return model, truth(SX, SY), image


def recover(*args, **settings):
    model, target, image = observation(*args, **settings)
    stats = model.grid_diagnostics(jnp.zeros(1))
    if stats is not None and stats["uncovered_rays"]:
        return {"status": "coverage", "missing": int(stats["uncovered_rays"])}
    strengths = jnp.linspace(-3.0, 5.0, 17)[:, None] * jnp.log(10.0)
    results = jax.jit(jax.vmap(model.evaluate))(strengths)
    assert (
        np.all(np.isfinite(results.log_evidence)) and results.log_evidence.min() > -1e10
    )
    best = jnp.argmax(results.log_evidence)
    result = jax.tree.map(lambda a: a[best], results)
    values, valid = result.evaluate_source(SX, SY)
    assert valid.all()
    bridge = (abs(SX) < 0.06) & (abs(SY) < 0.04)
    return {
        "status": "ok",
        "strength": strengths[best],
        "evidence": result.log_evidence,
        "lens_flux": result.lens_amplitudes[0],
        "nrmse": np.linalg.norm(values - target) / np.linalg.norm(target),
        "flux_bias": values.sum() / target.sum() - 1,
        "bridge_truth": target[bridge].sum() * 1e-4,
        "bridge_flux": values[bridge].sum() * 1e-4,
        "residual": np.sqrt(
            np.mean(((result.model_image - image)[~MASK] / SIGMA) ** 2)
        ),
    }


def replay(args, row):
    model, target, image = observation(*args)
    result = model.evaluate(row["strength"])
    values, valid = result.evaluate_source(SX, SY)
    assert valid.all()
    measured = [
        result.log_evidence,
        result.lens_amplitudes[0],
        np.linalg.norm(values - target) / np.linalg.norm(target),
        np.sqrt(np.mean(((result.model_image - image)[~MASK] / SIGMA) ** 2)),
    ]
    expected = [row[k] for k in ("evidence", "lens_flux", "nrmse", "residual")]
    np.testing.assert_allclose(measured, expected, atol=1e-7, rtol=1e-8)


@pytest.mark.parametrize("method", ["uniform", "mixture_cdf", "brightness_graph"])
def test_resolves_the_extended_source(method):
    with jax.experimental.enable_x64():
        row = recover("extended", method)
    assert row["status"] == "ok"
    assert row["nrmse"] < 0.4
    assert abs(row["flux_bias"]) < 0.2
    assert 0.75 < row["residual"] < 2


def test_bridge_and_inadequate_support():
    args = ("pair", "brightness_graph")
    with jax.experimental.enable_x64():
        row = recover(*args)
        failed = recover(*args, bandwidth_scale=0.1)
    assert row["status"] == "ok"
    assert row["bridge_truth"] > 0
    assert row["bridge_flux"] > 0
    assert failed["status"] == "coverage" and failed["missing"] > 0


def test_replay_detects_incorrect_evidence():
    with jax.experimental.enable_x64():
        args = ("extended", "uniform")
        row = recover(*args)
        replay(args, row)
        with pytest.raises(AssertionError):
            replay(args, {**row, "evidence": row["evidence"] + 1})
