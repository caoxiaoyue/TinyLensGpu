"""Paired FP64 dense mass recovery for issue 29."""

import json
from functools import lru_cache
from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.signal import convolve2d
from TinyLensGpu.Inference import ParamU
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

RADIUS, SLOPE = 0.55, 2.08
LIMITS = np.log([1e-3, 1e5]).tolist()
PSF = np.outer([1, 4, 1], [1, 4, 1]) / 36
# Central brightness, x, y, half-light radius, Sersic index.
SCENES = {
    "extended": [(1, 0.09, -0.05, 0.24, 1)],
    "compact": [(1, 0.09, -0.05, 0.075, 1)],
    "pair": [(1, -0.19, -0.08, 0.09, 0.5), (0.8, 0.2, 0.1, 0.1, 0.5)],
    "clumps": [
        (1, 0.08, 0.03, 0.06, 0.5),
        (0.7, -0.1, 0.1, 0.07, 0.5),
        (0.5, 0.03, -0.14, 0.05, 0.5),
        (0.4, 0.2, 0.12, 0.055, 0.5),
    ],
    "core": [(1, 0.05, 0.06, 0.05, 0.5), (0.12, 0.05, 0.06, 0.31, 1)],
    "crossing": [(1, 0, 0, 0.16, 0.5)],
}


def lens(family):
    if family == "SIS":
        return [SIS(RADIUS, 0.0, 0.0)]
    shape = {
        "theta_E": RADIUS,
        "e1": 0.13,
        "e2": -0.065,
        "center_x": 0.0,
        "center_y": 0.0,
    }
    mass = SIE(**shape) if family == "SIE" else EPL(gamma=SLOPE, **shape)
    return [mass, Shear(0.025, 0.035)]


@lru_cache(None)
def mock(family, scene):
    y, x = (np.indices((40, 40)) - 19.5) * 0.05
    bx, by = PhysicalModel(lens_mass=lens(family), source_light=[]).deflection(
        jnp.asarray(x), jnp.asarray(y)
    )
    image = np.zeros_like(x)
    for peak, cx, cy, re, n in SCENES[scene]:
        r = np.hypot(bx - cx, by - cy) / re
        image += peak * np.exp(-(np.log(2) if n == 0.5 else 1.678347) * r ** (1 / n))
    if family == "EPL":
        image += 0.12 * np.exp(-(x * x + y * y) / (2 * 0.16**2)) / (2 * np.pi * 0.16**2)
    return convolve2d(image.reshape(20, 2, 20, 2).mean((1, 3)), PSF, mode="same")


def build(
    family,
    scene,
    side,
    sigma,
    seed,
    method,
    placement,
    weighting="derivative",
    *,
    defaults=False,
):
    image = mock(family, scene) + sigma * np.random.default_rng(seed).normal(
        size=(20, 20)
    )
    y, x = np.indices(image.shape) - 9.5
    mask = np.hypot(x, y) > 8.8
    masses = lens(family)
    masses[0].theta_E.to_dynamic()
    light = []
    if family == "EPL":
        masses[0].gamma.to_dynamic()
        light = [GaussianEllipse(1.0, 0.16, 0.0, 0.0, 0.0, 0.0)]
    if method in ("graph", "mls"):
        grid = {
            "source_grid_type": "unstructured",
            "n_nodes": side**2,
            "unstructured_config": UnstructuredConfig(
                weighting=placement,
                seed=41,
                power=1,
                mixing_fraction=0.8,
                bandwidth_scale=10,
                reg_bandwidth_scale=4,
                first_order_method=method,
                first_order_damping=0.001,
                chunk_size=1536,
                max_neighbors=side**2,
                max_reg_neighbors=side**2,
            ),
        }
        if defaults:
            grid["unstructured_config"] = UnstructuredConfig(
                weighting=placement, power=2, first_order_method=method
            )
    else:
        grid = {"n": side, "source_grid_type": method, "interpolation": "cubic_hermite"}
        if method == "mixture_cdf":
            grid["mixture_cdf_config"] = MixtureCDFConfig(weighting="snr", power=2)
    source = PixelizedSourceModel(
        **grid,
        regularization_type="first-order",
        log_lambda_reg=ParamU(
            "log_lambda_reg",
            None,
            prior_type="uniform",
            prior_settings=LIMITS,
            limits=LIMITS,
        ),
        adaptive_reg_rho=ParamU("adaptive_reg_rho", 1.5),
        adaptive_reg_weighting_scheme=weighting,
        adaptive_reg_envelope="asinh",
    )
    source.log_lambda_reg.to_dynamic()
    source.adaptive_reg_rho.to_dynamic()
    model = PixelizedImageProbModel(
        image,
        np.full_like(image, sigma),
        PSF,
        0.1,
        PhysicalModel(lens_mass=masses, source_light=[source], lens_light=light),
        mask=mask,
        nsub=2,
        adapt_image=image,
        source_seed_image=image if placement == "brightness" else None,
    )
    names = [p.name for p in model.get_dynamic_params()]
    assert names == ["theta_E"] + (["gamma"] if light else []) + [
        "log_lambda_reg",
        "adaptive_reg_rho",
    ], names
    return model


def inputs(model):
    builder = model.sim_obj.grid_builder
    return (
        model.data_1d,
        model.noise_1d,
        model.logdet_C,
        model._adapt_brightness,
        builder.anchors,
        getattr(builder, "weights", None),
    )


def compile_fit(model, *, coverage=False):
    """Expose observation-dependent constants during tracing, then restore them."""
    builder = model.sim_obj.grid_builder

    def score(theta, data, noise, logdet, brightness, anchors, weights):
        fields = {
            "data_1d": data,
            "noise_1d": noise,
            "logdet_C": logdet,
            "_adapt_brightness": brightness,
        }
        geometry = {"anchors": anchors}
        if weights is not None:
            geometry["weights"] = weights
        saved = {key: getattr(model, key) for key in fields}
        original = {key: getattr(builder, key) for key in geometry}
        try:
            vars(model).update(fields)
            vars(builder).update(geometry)
            if coverage:
                return model.grid_diagnostics(theta)["uncovered_rays"]
            return model(theta)
        finally:
            vars(model).update(saved)
            vars(builder).update(original)

    return jax.jit(score if coverage else jax.value_and_grad(score))


def outcome(start, end, gain, success):
    if np.max(abs(start[:-1] - end[:-1])) < 1e-7:
        return "stationary"
    if not success or gain <= 1e-6:
        return "optimizer"
    if abs(end[0] - RADIUS) >= 0.02 or (len(end) == 3 and abs(end[1] - SLOPE) >= 0.1):
        return "miss"
    return "recovered"


def fit(model, evaluate, family, rho, sign, uncovered=None):
    epl = family == "EPL"
    truth = np.array([RADIUS, SLOPE, 0.0] if epl else [RADIUS, 0.0])
    scale = np.array([0.05, 0.15, 2.0] if epl else [0.05, 2.0])
    bounds = [(0.43, 0.67)] + ([(1.7, 2.4)] if epl else []) + [LIMITS]
    args = inputs(model)
    failed = {}

    def objective(z):
        theta = np.append(truth + z * scale, rho)
        score, grad = evaluate(theta, *args)
        score, grad = float(score), np.asarray(grad)[:-1]
        if not np.isfinite(score) or score <= -1e10 or not np.isfinite(grad).all():
            if score > -1e10 and np.isfinite(score):
                reason = "gradient"
            elif uncovered is not None and (count := int(uncovered(theta, *args))):
                reason = "coverage"
                failed.update(uncovered=count)
            else:
                _, diag = model.evaluate_with_diagnostics(jnp.asarray(theta))
                reason = "solver" if not diag.valid else "evidence"
                failed.update(
                    detail=diag.invalid_reason or diag.evidence_invalid_reason
                )
            failed.update(state=reason, failed_theta=theta.tolist())
            raise FloatingPointError
        return -score, -grad * scale

    z0 = np.full_like(scale, sign)
    try:
        ref = -objective(z0 * 0)[0]
        initial = -objective(z0)[0]
        opt = minimize(
            objective,
            z0,
            method="L-BFGS-B",
            jac=True,
            bounds=(np.array(bounds) - truth[:, None]) / scale[:, None],
            options={"maxiter": 80, "ftol": 1e-10},
        )
        end = truth + opt.x * scale
        score = -objective(opt.x)[0]
        return {
            "state": outcome(truth + scale * z0, end, score - initial, opt.success),
            "radius": end[0],
            "slope": end[1] if epl else None,
            "strength": end[-1],
            "initial": initial,
            "score": score,
            "truth": ref,
            "iterations": opt.nit,
            "status": int(opt.status),
            "message": str(opt.message),
        }
    except FloatingPointError:
        if not failed:
            raise
        return failed


class Case(NamedTuple):
    family: str
    scene: str
    side: int
    sigma: float
    seed: int
    method: str
    placement: str
    weighting: str
    rho: float
    sign: int


def design(family):
    for side, method in product((6, 8), ("uniform", "mixture_cdf", "graph", "mls")):
        scattered = method in ("graph", "mls")
        placements = ("uniform", "brightness") if scattered else ("uniform",)
        modes = (
            ("derivative", "node") if scattered and family == "EPL" else ("derivative",)
        )
        for mode in modes:
            levels = (
                (0.0, 1.5)
                if scattered and mode == "derivative"
                else ((1.5,) if mode == "node" else (0.0,))
            )
            for scene, sigma, seed, placement, rho, sign in product(
                SCENES, (0.02, 0.05), (29, 30, 31), placements, levels, (-1, 1)
            ):
                yield Case(
                    family, scene, side, sigma, seed, method, placement, mode, rho, sign
                )


def aggregation_control():
    for case in design("EPL"):
        if case.method == "mls" and case.rho and case.weighting == "derivative":
            yield case


def run(cases, *, defaults=False):
    key = obs = None
    for case in cases:
        if obs != case[:-2]:
            obs = case[:-2]
            model = build(*obs, defaults=defaults)
        group = case.side, case.method, case.weighting
        if group != key:
            key = group
            evaluate = compile_fit(model)
            uncovered = (
                compile_fit(model, coverage=True)
                if model.sim_obj.grid_builder.anchors is not None
                else None
            )
        result = fit(model, evaluate, case.family, case.rho, case.sign, uncovered)
        print(json.dumps(case._asdict() | result, allow_nan=False), flush=True)


if __name__ == "__main__":
    import sys

    with jax.experimental.enable_x64():
        run(design(sys.argv[1]))
