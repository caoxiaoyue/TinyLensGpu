"""Unit and integration tests for :func:`TinyLensGpu.utils.build_lensed_arc_mask`."""

from __future__ import annotations

import json
import numpy as np
import pytest
import jax.numpy as jnp

from TinyLensGpu.Inference import ParamU, StagePosterior
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    PhysicalModel,
    PixelizedSourceModel,
    SIE,
    SIS,
    SersicEllipse,
    Shear,
)
from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig
from TinyLensGpu.utils import build_lensed_arc_mask
from TinyLensGpu.utils.lensing import build_lensed_arc_mask as lensing_build_lensed_arc_mask
from TinyLensGpu.utils.lensing.arc_mask import _ray_trace_batch


def _make_gaussian_psf(size: int = 15, dpix: float = 0.1, fwhm: float = 0.18) -> np.ndarray:
    half = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    rr2 = ((xx - half) * dpix) ** 2 + ((yy - half) * dpix) ** 2
    sigma = fwhm / 2.354820045
    psf = np.exp(-0.5 * rr2 / sigma ** 2)
    return psf / np.sum(psf)


def _simulate_sie_lens(
    *,
    shape: tuple[int, int] = (72, 72),
    dpix: float = 0.1,
    theta_e: float = 1.15,
    e1: float = 0.12,
    e2: float = -0.06,
    cx: float = 0.03,
    cy: float = -0.02,
    g1: float = 0.03,
    g2: float = -0.02,
    src_x: float = 0.35,
    src_y: float = 0.22,
    src_ie: float = 0.85,
    seed: int = 123,
) -> dict:
    rng = np.random.default_rng(seed)
    ny, nx = shape
    psf = _make_gaussian_psf(15, dpix, 0.18)
    sie = SIE(theta_E=theta_e, e1=e1, e2=e2, center_x=cx, center_y=cy)
    shear = Shear(gamma1=g1, gamma2=g2)
    src = SersicEllipse(
        R_sersic=0.10, n_sersic=1.1, e1=0.05, e2=-0.05,
        center_x=src_x, center_y=src_y, Ie=src_ie,
    )
    phys = PhysicalModel(lens_mass=[sie, shear], source_light=[src], lens_light=[])

    # Build grid on square max(ny, nx) if rectangular, or use LensSimulator for square
    if ny == nx:
        sim = LensSimulator(phys, SimulatorConfig(dpix=dpix, npix=nx, psf_kernel=psf, nsub=2))
        clean = np.asarray(sim.simulate(use_linear=False), dtype=np.float64)
    else:
        y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix
        x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix
        xx, yy = np.meshgrid(x, y, indexing="xy")
        bx, by = phys.deflection(x=jnp.asarray(xx), y=jnp.asarray(yy))
        from scipy.signal import fftconvolve
        clean_unconv = np.asarray(src.light(x=bx, y=by), dtype=np.float64)
        clean = fftconvolve(clean_unconv, psf, mode="same")

    noise = np.full(shape, 0.04, dtype=np.float64)
    lens_sub = clean + rng.normal(0.0, noise)

    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix - cy
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix - cx
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.hypot(xx, yy)
    fit_mask = (rr < 0.25) | (rr > 2.0)

    mass_params = {
        "theta_E": theta_e, "e1_mass": e1, "e2_mass": e2,
        "center_x_mass": cx, "center_y_mass": cy,
        "gamma1": g1, "gamma2": g2,
        "center_x_src": src_x, "center_y_src": src_y,
    }
    samples = {k: v + rng.normal(0.0, 0.015, size=32) for k, v in mass_params.items()}
    samples["theta_E"] = np.clip(samples["theta_E"], 0.2, 5.0)
    return {
        "lens_sub": lens_sub,
        "clean": clean,
        "noise_map": noise,
        "psf": psf,
        "fit_mask": fit_mask,
        "dpix": dpix,
        "lens_center": (cx, cy),
        "mass_params": mass_params,
        "samples": samples,
    }


@pytest.mark.unit
def test_public_exports():
    assert build_lensed_arc_mask is lensing_build_lensed_arc_mask
    assert callable(build_lensed_arc_mask)


@pytest.mark.unit
@pytest.mark.parametrize(
    "e1,e2,te_los",
    [
        (0.18, -0.11, 0.0),
        (0.0, 0.0, 0.0),
        (0.14, 0.07, 0.22),
    ],
)
def test_ray_trace_batch_matches_tinylens_physical_model(e1, e2, te_los):
    sie = SIE(theta_E=1.18, e1=e1, e2=e2, center_x=0.04, center_y=-0.03)
    shear = Shear(gamma1=0.04, gamma2=-0.03)
    mass_list = [sie, shear]
    d = {
        "theta_E": 1.18, "e1_mass": e1, "e2_mass": e2,
        "center_x_mass": 0.04, "center_y_mass": -0.03,
        "gamma1": 0.04, "gamma2": -0.03,
    }
    if te_los > 0.0:
        mass_list.append(SIS(theta_E=te_los, center_x=0.32, center_y=-0.18))
        d.update({"theta_E_los": te_los, "center_x_los": 0.32, "center_y_los": -0.18})

    phys = PhysicalModel(lens_mass=mass_list, source_light=[], lens_light=[])
    rng = np.random.default_rng(11)
    x = rng.uniform(-2.0, 2.0, size=200)
    y = rng.uniform(-2.0, 2.0, size=200)
    bx_ref, by_ref = phys.deflection(x=jnp.asarray(x), y=jnp.asarray(y))
    bx_np, by_np = _ray_trace_batch(x, y, [d])

    np.testing.assert_allclose(bx_np[0], np.asarray(bx_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(by_np[0], np.asarray(by_ref), atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_invariants_determinism_and_json_info():
    data = _simulate_sie_lens()
    m1 = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        mass_params=data["mass_params"],
        posterior_samples=data["samples"],
        source_model=data["clean"],
    )
    m2, info = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        mass_params=data["mass_params"],
        posterior_samples=data["samples"],
        source_model=data["clean"],
        return_info=True,
    )
    assert m1.dtype == bool
    assert m1.shape == data["lens_sub"].shape
    np.testing.assert_array_equal(m1, m2)
    assert np.all((~m1) <= (~data["fit_mask"]))
    assert int(np.count_nonzero(~m1)) >= 2
    assert info["diagnostics"]["mode"] == "physics_ensemble_hybrid"
    assert info["diagnostics"]["self_consistent"] is True
    json.dumps(info)  # must be strictly JSON-serializable

    # Verify high recall on true lensed flux
    valid = ~data["fit_mask"]
    flux_recall = float(np.sum(data["clean"][~m1]) / np.sum(data["clean"][valid]))
    assert flux_recall >= 0.96


@pytest.mark.unit
def test_stage_posterior_duck_typing_and_fit_mask_none():
    data = _simulate_sie_lens()
    names = [
        "theta_E", "e1_mass", "e2_mass",
        "center_x_mass", "center_y_mass", "gamma1", "gamma2",
    ]
    mat = np.column_stack([data["samples"][k] for k in names])
    weights = np.linspace(1.0, 2.0, mat.shape[0])
    stage_post = StagePosterior(mat, weights, param_names=names)

    m_post, info_post = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=None,
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        posterior_samples=stage_post,
        return_info=True,
    )
    assert m_post.dtype == bool and m_post.shape == data["lens_sub"].shape
    assert info_post["diagnostics"]["mode"] == "physics_ensemble_hybrid"
    assert int(np.count_nonzero(~m_post)) >= 2


@pytest.mark.unit
def test_edge_cases_and_safeguard_fallbacks():
    data = _simulate_sie_lens()

    # 1. No Stage A model -> fallback_no_stage_a
    m_no_a, info_no_a = build_lensed_arc_mask(
        data["lens_sub"], data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], dpix=data["dpix"], lens_center=data["lens_center"],
        return_info=True,
    )
    assert info_no_a["diagnostics"]["mode"] == "fallback_no_stage_a"
    assert np.all((~m_no_a) <= (~data["fit_mask"]))
    assert int(np.count_nonzero(~m_no_a)) >= 2

    # 2. Corrupted mass params -> graceful fallback_no_stage_a
    m_bad, info_bad = build_lensed_arc_mask(
        data["lens_sub"], data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], mass_params={"theta_E": -5.0, "e1_mass": float("nan")},
        return_info=True,
    )
    assert info_bad["diagnostics"]["mode"] == "fallback_no_stage_a"
    assert np.all((~m_bad) <= (~data["fit_mask"]))

    # 3. Severe Stage-A misfit -> physics consistency triggers fallback_elliptical_annulus
    misfit = dict(data["mass_params"])
    misfit.update(theta_E=2.1, e1_mass=-0.45, e2_mass=0.45, center_x_mass=0.5, center_y_mass=-0.5)
    m_misfit, info_misfit = build_lensed_arc_mask(
        data["lens_sub"], data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], dpix=data["dpix"], lens_center=data["lens_center"],
        mass_params=misfit, source_model=np.zeros_like(data["lens_sub"]), return_info=True,
    )
    assert info_misfit["diagnostics"]["self_consistent"] is False
    assert info_misfit["diagnostics"]["mode"] == "fallback_elliptical_annulus"
    assert np.all((~m_misfit) <= (~data["fit_mask"]))

    # 4. Pure noise residual + NaN/Inf in excluded pixels
    rng = np.random.default_rng(77)
    pure_noise = rng.normal(0.0, 0.04, size=data["lens_sub"].shape)
    pure_noise[data["fit_mask"]] = np.nan
    m_noise, info_noise = build_lensed_arc_mask(
        pure_noise, data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], dpix=data["dpix"], lens_center=data["lens_center"],
        return_info=True,
    )
    assert np.all((~m_noise) <= (~data["fit_mask"]))
    assert int(np.count_nonzero(~m_noise)) >= 2
    json.dumps(info_noise)

    # 5. Non-square image with different pixel scale
    rect = _simulate_sie_lens(shape=(64, 96), dpix=0.05)
    m_rect = build_lensed_arc_mask(
        rect["lens_sub"], rect["noise_map"], rect["psf"],
        fit_mask=rect["fit_mask"], dpix=0.05, lens_center=rect["lens_center"],
        mass_params=rect["mass_params"], posterior_samples=rect["samples"],
    )
    assert m_rect.shape == (64, 96)
    assert np.all((~m_rect) <= (~rect["fit_mask"]))


@pytest.mark.unit
@pytest.mark.parametrize("r_out,dpix", [(0.25, 0.05), (0.10, 0.02)])
def test_fallback_small_r_out_is_feasible(r_out, dpix):
    ny = nx = 48
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.hypot(xx, yy)
    fit_mask = (rr < 0.02) | (rr > r_out)

    # Plant strong signal inside the small annulus so least_squares fallback runs.
    lens_sub = 8.0 * np.exp(-0.5 * ((rr - 0.65 * r_out) / max(dpix, 0.02)) ** 2)
    noise_map = np.full((ny, nx), 0.1, dtype=np.float64)
    psf = _make_gaussian_psf(9, dpix, 2.0 * dpix)

    mask, info = build_lensed_arc_mask(
        lens_sub,
        noise_map,
        psf,
        fit_mask=fit_mask,
        dpix=dpix,
        r_in=0.02,
        r_out=r_out,
        return_info=True,
    )
    assert mask.dtype == bool
    assert info["diagnostics"]["mode"] == "fallback_no_stage_a"
    assert info["diagnostics"]["fallback_info"]["fallback_mode"] == "elliptical_annulus"
    assert np.all((~mask) <= (~fit_mask))
    assert int(np.count_nonzero(~mask)) >= 2


@pytest.mark.unit
def test_weighted_posterior_dict_matches_stage_posterior():
    data = _simulate_sie_lens()
    mp = data["mass_params"]
    n_true, n_bad = 20, 80
    n_total = n_true + n_bad
    names = [
        "theta_E", "e1_mass", "e2_mass",
        "center_x_mass", "center_y_mass", "gamma1", "gamma2",
    ]
    weighted_dict = {
        name: np.concatenate([
            np.full(n_true, mp[name], dtype=np.float64),
            np.full(n_bad, 2.40 if name == "theta_E" else (-0.45 if name == "e1_mass" else 0.0), dtype=np.float64),
        ])
        for name in names
    }
    weights = np.concatenate([
        np.full(n_true, 0.99 / n_true, dtype=np.float64),
        np.full(n_bad, 0.01 / n_bad, dtype=np.float64),
    ])
    weighted_dict["weights"] = weights

    mat = np.column_stack([weighted_dict[k] for k in names])
    stage_post = StagePosterior(mat, weights, param_names=names)

    m_dict, info_dict = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        posterior_samples=weighted_dict,
        return_info=True,
    )
    m_post, info_post = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        posterior_samples=stage_post,
        return_info=True,
    )
    assert np.array_equal(m_dict, m_post)
    assert info_dict["diagnostics"]["mode"] == "physics_ensemble_hybrid"
    assert info_post["diagnostics"]["mode"] == "physics_ensemble_hybrid"
    valid = ~data["fit_mask"]
    assert float(np.sum(data["clean"][~m_dict]) / np.sum(data["clean"][valid])) >= 0.95

    # Unweighted dict path remains supported
    m_unw = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        mass_params=data["mass_params"],
        posterior_samples=data["samples"],
    )
    assert m_unw.dtype == bool
    assert np.all((~m_unw) <= valid)


@pytest.mark.unit
def test_monotonic_knobs_and_input_validation():
    data = _simulate_sie_lens()
    m_wide = build_lensed_arc_mask(
        data["lens_sub"], data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], mass_params=data["mass_params"],
        posterior_samples=data["samples"], p_thresh=0.05, psf_dilate_sigma=2.2,
    )
    m_tight = build_lensed_arc_mask(
        data["lens_sub"], data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], mass_params=data["mass_params"],
        posterior_samples=data["samples"], p_thresh=0.50, psf_dilate_sigma=1.0,
    )
    assert int(np.count_nonzero(~m_wide)) >= int(np.count_nonzero(~m_tight))

    with pytest.raises(ValueError, match="2D array"):
        build_lensed_arc_mask(np.zeros((10,)), data["noise_map"], data["psf"])
    with pytest.raises(ValueError, match="must match"):
        build_lensed_arc_mask(data["lens_sub"], np.ones((10, 10)), data["psf"])
    with pytest.raises(ValueError, match="dpix"):
        build_lensed_arc_mask(data["lens_sub"], data["noise_map"], data["psf"], dpix=-0.1)
    with pytest.raises(ValueError, match="p_thresh"):
        build_lensed_arc_mask(data["lens_sub"], data["noise_map"], data["psf"], p_thresh=0.0)
    with pytest.raises(TypeError, match="posterior_samples"):
        build_lensed_arc_mask(data["lens_sub"], data["noise_map"], data["psf"], posterior_samples=[1, 2, 3])


@pytest.mark.integration
def test_integration_with_pixelized_operator():
    data = _simulate_sie_lens()
    mask = build_lensed_arc_mask(
        data["lens_sub"], data["noise_map"], data["psf"],
        fit_mask=data["fit_mask"], dpix=data["dpix"], lens_center=data["lens_center"],
        mass_params=data["mass_params"], posterior_samples=data["samples"],
    )
    mp = data["mass_params"]
    sie = SIE(
        theta_E=ParamU("theta_E", mp["theta_E"]),
        e1=ParamU("e1", mp["e1_mass"]),
        e2=ParamU("e2", mp["e2_mass"]),
        center_x=ParamU("center_x", mp["center_x_mass"]),
        center_y=ParamU("center_y", mp["center_y_mass"]),
    )
    shear = Shear(gamma1=ParamU("gamma1", mp["gamma1"]), gamma2=ParamU("gamma2", mp["gamma2"]))
    pix_src = PixelizedSourceModel(
        n=30,
        log_lambda_reg=ParamU("log_lambda_reg", 0.0),
        regularization_type="first-order",
        interpolation="bilinear",
    )
    for p in (sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y, shear.gamma1, shear.gamma2, pix_src.log_lambda_reg):
        p.to_static()

    phys = PhysicalModel(lens_mass=[sie, shear], source_light=[pix_src], lens_light=[])
    prob = PixelizedImageProbModelOperator(
        image_data=data["lens_sub"],
        noise_map=data["noise_map"],
        psf_kernel=data["psf"],
        dpix=data["dpix"],
        nsub=2,
        phys_model=phys,
        mask=data["fit_mask"],
        source_seed_mask=mask,
        source_support_mask=mask,
        solver_type="pcg",
        preconditioner_type="gmg",
        evidence_logdet="block",
        evidence_block_size=10,
    )
    result, diag = prob.evaluate_with_diagnostics()
    assert diag.valid
    assert np.isfinite(float(result.log_evidence))


@pytest.mark.unit
def test_unweighted_mapping_without_mass_params_uses_median_not_first_draw():
    data = _simulate_sie_lens()
    mp = data["mass_params"]
    names = [
        "theta_E", "e1_mass", "e2_mass",
        "center_x_mass", "center_y_mass", "gamma1", "gamma2",
    ]
    unw_dict = {}
    for k in names:
        arr = np.full(25, mp[k], dtype=np.float64)
        # First draw is a severe misfit; draws 1..24 match truth.
        if k == "theta_E":
            arr[0] = 2.40
        elif k == "e1_mass":
            arr[0] = -0.45
        elif k == "e2_mass":
            arr[0] = 0.45
        elif k == "center_x_mass":
            arr[0] = 0.5
        elif k == "center_y_mass":
            arr[0] = -0.5
        unw_dict[k] = arr

    mask, info = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        mass_params=None,
        posterior_samples=unw_dict,
        source_model=data["clean"],
        return_info=True,
    )
    assert info["diagnostics"]["mode"] == "physics_ensemble_hybrid"
    assert info["diagnostics"]["self_consistent"] is True
    valid = ~data["fit_mask"]
    assert float(np.sum(data["clean"][~mask]) / np.sum(data["clean"][valid])) >= 0.95


@pytest.mark.unit
def test_posterior_mapping_ignores_non_numeric_metadata_keys():
    data = _simulate_sie_lens()
    n = data["samples"]["theta_E"].size
    unw_with_meta = dict(data["samples"])
    unw_with_meta.update({
        "model": "SIE",
        "tags": ["ok"] * n,
        "converged": True,
        "matrix": np.zeros((2, 2), dtype=np.float64),
    })

    m_unw, info_unw = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        posterior_samples=unw_with_meta,
        return_info=True,
    )
    assert m_unw.dtype == bool
    assert info_unw["diagnostics"]["mode"] == "physics_ensemble_hybrid"

    weighted_with_meta = dict(unw_with_meta)
    weighted_with_meta["weights"] = np.ones(n, dtype=np.float64)
    m_w, info_w = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        posterior_samples=weighted_with_meta,
        return_info=True,
    )
    assert m_w.dtype == bool
    assert info_w["diagnostics"]["mode"] == "physics_ensemble_hybrid"


@pytest.mark.unit
def test_all_nan_column_fallback_and_invalid_weights_raise():
    data = _simulate_sie_lens()
    n = data["samples"]["theta_E"].size

    all_nan_col = dict(data["samples"])
    all_nan_col["e1_mass"] = np.full(n, np.nan, dtype=np.float64)
    m_nan, info_nan = build_lensed_arc_mask(
        data["lens_sub"],
        data["noise_map"],
        data["psf"],
        fit_mask=data["fit_mask"],
        dpix=data["dpix"],
        lens_center=data["lens_center"],
        mass_params=None,
        posterior_samples=all_nan_col,
        return_info=True,
    )
    assert m_nan.dtype == bool
    assert info_nan["diagnostics"]["mode"] == "fallback_no_stage_a"

    for bad_weights in ([True, False] * (n // 2), [None] * n):
        bad_dict = dict(data["samples"])
        bad_dict["weights"] = bad_weights
        with pytest.raises(ValueError, match="weights"):
            build_lensed_arc_mask(
                data["lens_sub"],
                data["noise_map"],
                data["psf"],
                fit_mask=data["fit_mask"],
                dpix=data["dpix"],
                lens_center=data["lens_center"],
                posterior_samples=bad_dict,
            )
