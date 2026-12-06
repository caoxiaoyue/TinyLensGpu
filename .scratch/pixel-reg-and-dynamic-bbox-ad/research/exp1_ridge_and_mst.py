"""Experiment 1: Exact angular/pixel identity, (gamma, log_lambda) ridge geometry,
2D Hessian correlation, resolution (n) scaling, and exact MST invariance.

Reference system: examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["JAX_ENABLE_X64"] = "true"

import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from scipy.optimize import minimize_scalar

jax.config.update("jax_enable_x64", True)

import TinyLensGpu  # noqa: E402, F401 - initializes caskade jax backend
import caskade as ck  # noqa: E402, F401

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light"
DATA_DIR = EXAMPLE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(EXAMPLE_DIR))

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, SersicEllipse, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils import load_lens_data

DPIX = 0.05
NSUB = 4


def load_ref_data():
    image, noise, psf, data_mask = load_lens_data(
        image_path=DATA_DIR / "image.fits",
        noise_path=DATA_DIR / "noise.fits",
        psf_path=DATA_DIR / "psf.fits",
        mask_path=DATA_DIR / "mask.fits",
    )
    seed_mask = np.asarray(fits.getdata(DATA_DIR / "source_seed_mask.fits"), dtype=bool)
    arc_ideal = np.asarray(fits.getdata(DATA_DIR / "arc_ideal.fits"), dtype=np.float64)
    with (DATA_DIR / "truth.json").open() as f:
        truth = json.load(f)
    return (
        np.asarray(image, dtype=np.float64),
        np.asarray(noise, dtype=np.float64),
        np.asarray(psf, dtype=np.float64),
        np.asarray(data_mask, dtype=bool),
        seed_mask,
        arc_ideal,
        truth,
    )


def build_dense_model(
    image,
    noise,
    psf,
    data_mask,
    seed_mask,
    truth,
    *,
    n=40,
    reg_type="first-order",
    reg_units="angular",
    fixed_bbox=None,
    adapt_image=None,
    rho=0.0,
    source_support_mask=None,
    include_lens_light=True,
):
    mass = truth["mass"]
    shear_d = truth["shear"]
    ll = truth["lens_light"]

    gamma_p = ParamU("gamma", mass["gamma"], prior_type="uniform", prior_settings=[1.2, 2.8], limits=[1.2, 2.8])
    gamma_p.to_dynamic()
    log_lam_p = ParamU("log_lambda_reg", 0.0, prior_type="uniform", prior_settings=[-25.0, 25.0], limits=[-25.0, 25.0])
    log_lam_p.to_dynamic()

    epl = EPL(
        theta_E=mass["theta_E"],
        gamma=gamma_p,
        e1=mass["e1"],
        e2=mass["e2"],
        center_x=mass["center_x"],
        center_y=mass["center_y"],
    )
    shear = Shear(gamma1=shear_d["gamma1"], gamma2=shear_d["gamma2"])
    source = PixelizedSourceModel(
        n=n,
        regularization_type=reg_type,
        regularization_units=reg_units,
        log_lambda_reg=log_lam_p,
        adaptive_reg_rho=rho,
        interpolation="bilinear",
    )
    lens_light = (
        [
            SersicEllipse(
                Ie=1.0,
                R_sersic=ll["R_sersic"],
                n_sersic=ll["n_sersic"],
                e1=ll["e1"],
                e2=ll["e2"],
                center_x=ll["center_x"],
                center_y=ll["center_y"],
            )
        ]
        if include_lens_light
        else []
    )
    phys = PhysicalModel(lens_mass=[epl, shear], source_light=[source], lens_light=lens_light)
    model = PixelizedImageProbModel(
        image_data=jnp.asarray(image, dtype=jnp.float64),
        noise_map=jnp.asarray(noise, dtype=jnp.float64),
        psf_kernel=jnp.asarray(psf, dtype=jnp.float64),
        dpix=DPIX,
        nsub=NSUB,
        phys_model=phys,
        mask=data_mask,
        source_seed_mask=seed_mask,
        source_support_mask=source_support_mask if source_support_mask is not None else seed_mask,
        fixed_source_bbox=fixed_bbox,
        adapt_image=adapt_image,
        solver_type="cholesky",
    )
    return model


def build_operator_model(
    image,
    noise,
    psf,
    data_mask,
    seed_mask,
    truth,
    *,
    n=40,
    reg_type="first-order",
    reg_units="angular",
    fixed_bbox=None,
    dtype=jnp.float64,
):
    mass = truth["mass"]
    shear_d = truth["shear"]
    ll = truth["lens_light"]

    gamma_p = ParamU("gamma", mass["gamma"], prior_type="uniform", prior_settings=[1.2, 2.8], limits=[1.2, 2.8])
    gamma_p.to_dynamic()
    log_lam_p = ParamU("log_lambda_reg", 0.0, prior_type="uniform", prior_settings=[-25.0, 25.0], limits=[-25.0, 25.0])
    log_lam_p.to_dynamic()

    epl = EPL(
        theta_E=mass["theta_E"],
        gamma=gamma_p,
        e1=mass["e1"],
        e2=mass["e2"],
        center_x=mass["center_x"],
        center_y=mass["center_y"],
    )
    shear = Shear(gamma1=shear_d["gamma1"], gamma2=shear_d["gamma2"])
    source = PixelizedSourceModel(
        n=n,
        regularization_type=reg_type,
        regularization_units=reg_units,
        log_lambda_reg=log_lam_p,
        interpolation="bilinear",
    )
    lens_light = [
        SersicEllipse(
            Ie=1.0,
            R_sersic=ll["R_sersic"],
            n_sersic=ll["n_sersic"],
            e1=ll["e1"],
            e2=ll["e2"],
            center_x=ll["center_x"],
            center_y=ll["center_y"],
        )
    ]
    phys = PhysicalModel(lens_mass=[epl, shear], source_light=[source], lens_light=lens_light)
    model = PixelizedImageProbModelOperator(
        image_data=jnp.asarray(image, dtype=dtype),
        noise_map=jnp.asarray(noise, dtype=dtype),
        psf_kernel=jnp.asarray(psf, dtype=dtype),
        dpix=DPIX,
        nsub=NSUB,
        phys_model=phys,
        mask=data_mask,
        source_seed_mask=seed_mask,
        source_support_mask=seed_mask,
        fixed_source_bbox=fixed_bbox,
        solver_type="pcg",
        evidence_logdet="slq",
    )
    return model


def eval_model_at(model, gamma_val, log_lam_val):
    theta = jnp.asarray([gamma_val, log_lam_val], dtype=model.image_data.dtype)
    res = model.evaluate(theta)
    return float(res.log_evidence), [float(x) for x in res.source_bbox]


def optimize_log_lam(model, gamma_val, bracket=(-18.0, 12.0)):
    ev_fn = jax.jit(lambda x: model(x))
    dtype = model.image_data.dtype

    def neg_ev(ll):
        v = float(ev_fn(jnp.asarray([gamma_val, ll], dtype=dtype)))
        return -v if np.isfinite(v) else 1e30

    # Coarse grid search first to guarantee right bracket
    grid = np.linspace(bracket[0], bracket[1], 31)
    vals = [neg_ev(g) for g in grid]
    best_i = int(np.argmin(vals))
    lo = grid[max(0, best_i - 2)]
    hi = grid[min(len(grid) - 1, best_i + 2)]
    res = minimize_scalar(neg_ev, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    ll_opt = float(res.x)
    ev_opt, bbox = eval_model_at(model, gamma_val, ll_opt)
    return ll_opt, ev_opt, bbox


def test_exact_identity(image, noise, psf, data_mask, seed_mask, arc_ideal, truth):
    print("\n=== 1. Exact Reparameterization Identity Check ===")
    results = {}
    for reg_type, p in [("zero-order", 0), ("first-order", 2), ("second-order", 4)]:
        for rho in [0.0, 4.0]:
            m_ang = build_dense_model(
                image, noise, psf, data_mask, seed_mask, truth,
                n=40, reg_type=reg_type, reg_units="angular",
                adapt_image=arc_ideal if rho > 0 else None, rho=rho,
            )
            m_pix = build_dense_model(
                image, noise, psf, data_mask, seed_mask, truth,
                n=40, reg_type=reg_type, reg_units="pixel",
                adapt_image=arc_ideal if rho > 0 else None, rho=rho,
            )
            diffs = []
            for g in [1.7, 2.0, 2.3, 2.6]:
                ll_pix = 1.0
                ev_pix, bbox = eval_model_at(m_pix, g, ll_pix)
                W = bbox[1] - bbox[0]
                dbeta = W / (40 - 1)
                ll_ang = ll_pix + p * np.log(dbeta)
                ev_ang, bbox_a = eval_model_at(m_ang, g, ll_ang)
                diffs.append(abs(ev_ang - ev_pix))
            max_diff = float(max(diffs))
            key = f"{reg_type}_rho{int(rho)}"
            results[key] = {"max_abs_diff_f64": max_diff}
            print(f"  [{key}] max |logE_ang - logE_pix| = {max_diff:.3e}")
    return results


def test_ridge_and_hessian(image, noise, psf, data_mask, seed_mask, truth):
    print("\n=== 2. Ridge log_lambda*(gamma) & 2D Hessian Correlation ===")
    gammas = np.round(np.linspace(1.5, 2.7, 25), 4)
    out = {}

    for reg_type, p in [("first-order", 2), ("second-order", 4)]:
        m_pix = build_dense_model(image, noise, psf, data_mask, seed_mask, truth, n=40, reg_type=reg_type, reg_units="pixel")
        m_ang = build_dense_model(image, noise, psf, data_mask, seed_mask, truth, n=40, reg_type=reg_type, reg_units="angular")

        pix_rows = []
        for g in gammas:
            ll_pix, ev_pix, bbox = optimize_log_lam(m_pix, float(g), bracket=(-10.0, 15.0))
            W = bbox[1] - bbox[0]
            dbeta = W / 39.0
            log_sf = p * np.log(39.0 / W)
            ll_ang_pred = ll_pix - log_sf
            ev_ang_check, _ = eval_model_at(m_ang, float(g), ll_ang_pred)
            pix_rows.append({
                "gamma": float(g),
                "W": float(W),
                "dbeta": float(dbeta),
                "log_sf": float(log_sf),
                "log_lam_pix_opt": float(ll_pix),
                "log_lam_ang_opt": float(ll_ang_pred),
                "log_ev_opt": float(ev_pix),
                "ang_pix_ev_diff": float(abs(ev_ang_check - ev_pix)),
            })

        # Compute 2D Hessian around gamma=2.3 (local optimum) in (gamma, log_lam) for both units
        # Find gamma peak by parabolic fit near 2.3
        ev_arr = np.array([r["log_ev_opt"] for r in pix_rows])
        best_idx = int(np.argmax(ev_arr))
        g0 = pix_rows[best_idx]["gamma"]
        ll_pix0 = pix_rows[best_idx]["log_lam_pix_opt"]
        ll_ang0 = pix_rows[best_idx]["log_lam_ang_opt"]

        def finite_diff_hessian(model, g_c, ll_c, dg=0.01, dl=0.05):
            ev_fn = jax.jit(lambda x: model(x))

            def f(g, l):
                return float(ev_fn(jnp.asarray([g, l], dtype=jnp.float64)))

            f00 = f(g_c, ll_c)
            f_pg = f(g_c + dg, ll_c)
            f_mg = f(g_c - dg, ll_c)
            f_pl = f(g_c, ll_c + dl)
            f_ml = f(g_c, ll_c - dl)
            f_pp = f(g_c + dg, ll_c + dl)
            f_pm = f(g_c + dg, ll_c - dl)
            f_mp = f(g_c - dg, ll_c + dl)
            f_mm = f(g_c - dg, ll_c - dl)

            H_gg = -(f_pg - 2 * f00 + f_mg) / (dg ** 2)
            H_ll = -(f_pl - 2 * f00 + f_ml) / (dl ** 2)
            H_gl = -(f_pp - f_pm - f_mp + f_mm) / (4 * dg * dl)
            H = np.array([[H_gg, H_gl], [H_gl, H_ll]], dtype=np.float64)
            cov = np.linalg.inv(H)
            corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
            eigs = np.linalg.eigvalsh(H)
            cond = float(eigs[-1] / eigs[0]) if eigs[0] > 0 else float("inf")
            # Conditional sigma_gamma (holding log_lam fixed) vs marginal sigma_gamma
            sig_g_marg = float(np.sqrt(cov[0, 0]))
            sig_g_cond = float(1.0 / np.sqrt(H_gg))
            sig_l_marg = float(np.sqrt(cov[1, 1]))
            # Ridge slope d(log_lam*)/d(gamma) = -H_gl / H_ll
            ridge_slope = float(-H_gl / H_ll)
            return {
                "center": [float(g_c), float(ll_c)],
                "H": H.tolist(),
                "corr_gamma_loglam": float(corr),
                "cond_H": cond,
                "sigma_gamma_marginal": sig_g_marg,
                "sigma_gamma_fixed_lambda": sig_g_cond,
                "sigma_shrinkage_ratio": sig_g_cond / sig_g_marg,
                "sigma_loglam_marginal": sig_l_marg,
                "ridge_slope_dloglam_dgamma": ridge_slope,
            }

        h_pix = finite_diff_hessian(m_pix, g0, ll_pix0)
        h_ang = finite_diff_hessian(m_ang, g0, ll_ang0)

        # Compute numerical drift across [1.6, 2.6]
        sub = [r for r in pix_rows if 1.59 <= r["gamma"] <= 2.61]
        pix_span = max(r["log_lam_pix_opt"] for r in sub) - min(r["log_lam_pix_opt"] for r in sub)
        ang_span = max(r["log_lam_ang_opt"] for r in sub) - min(r["log_lam_ang_opt"] for r in sub)

        out[reg_type] = {
            "order_p": p,
            "scan": pix_rows,
            "gamma_peak": float(g0),
            "log_lam_pix_span_1p6_2p6": float(pix_span),
            "log_lam_ang_span_1p6_2p6": float(ang_span),
            "hessian_pixel": h_pix,
            "hessian_angular": h_ang,
        }
        print(f"  [{reg_type}] gamma_peak={g0:.3f}")
        print(f"    log_lam*(gamma in [1.6,2.6]) span: pixel={pix_span:.3f}, angular={ang_span:.3f}")
        print(f"    at peak: log_lam_pix*={ll_pix0:.3f}, log_lam_ang*={ll_ang0:.3f}")
        print(
            f"    Corr(gamma, log_lam): pixel={h_pix['corr_gamma_loglam']:+.4f} "
            f"(slope={h_pix['ridge_slope_dloglam_dgamma']:+.3f}), "
            f"angular={h_ang['corr_gamma_loglam']:+.4f} "
            f"(slope={h_ang['ridge_slope_dloglam_dgamma']:+.3f})"
        )
        print(
            f"    sigma_gamma (fixed_lam / marginal): "
            f"pixel={h_pix['sigma_shrinkage_ratio']:.4f}, "
            f"angular={h_ang['sigma_shrinkage_ratio']:.4f}"
        )
    return out


def test_resolution_scaling(image, noise, psf, data_mask, seed_mask, truth):
    print("\n=== 3. Grid Resolution (n) Scaling at gamma=2.3 ===")
    ns = [20, 30, 40, 60, 80]
    out = {}
    for reg_type, p in [("first-order", 2), ("second-order", 4)]:
        rows = []
        for n in ns:
            if n <= 40:
                model = build_dense_model(
                    image, noise, psf, data_mask, seed_mask, truth,
                    n=n, reg_type=reg_type, reg_units="pixel",
                )
            else:
                model = build_operator_model(
                    image, noise, psf, data_mask, seed_mask, truth,
                    n=n, reg_type=reg_type, reg_units="pixel", dtype=jnp.float64,
                )
            ll_pix, ev_pix, bbox = optimize_log_lam(model, 2.3, bracket=(-8.0, 14.0))
            W = bbox[1] - bbox[0]
            dbeta = W / (n - 1)
            log_sf = p * np.log((n - 1) / W)
            ll_ang = ll_pix - log_sf
            rows.append({
                "n": int(n),
                "W": float(W),
                "dbeta": float(dbeta),
                "log_sf": float(log_sf),
                "log_lam_pix_opt": float(ll_pix),
                "lam_pix_opt": float(np.exp(ll_pix)),
                "log_lam_ang_opt": float(ll_ang),
                "lam_ang_opt": float(np.exp(ll_ang)),
                "log_ev_opt": float(ev_pix),
            })
            print(
                f"  [{reg_type}] n={n:2d} (dbeta={dbeta:.4f}\"): "
                f"log_lam_pix*={ll_pix:+7.3f} (lam={np.exp(ll_pix):.3e}) | "
                f"log_lam_ang*={ll_ang:+7.3f} (lam={np.exp(ll_ang):.3e})"
            )
        # Fit power-law slope d(log_lam)/d(log(n-1))
        x = np.log(np.array([r["n"] - 1 for r in rows], dtype=np.float64))
        yp = np.array([r["log_lam_pix_opt"] for r in rows], dtype=np.float64)
        ya = np.array([r["log_lam_ang_opt"] for r in rows], dtype=np.float64)
        slope_pix = float(np.polyfit(x, yp, 1)[0])
        slope_ang = float(np.polyfit(x, ya, 1)[0])
        out[reg_type] = {
            "rows": rows,
            "powerlaw_exponent_pixel": slope_pix,
            "powerlaw_exponent_angular": slope_ang,
        }
        print(f"  [{reg_type}] empirical scaling lam* ~ (n-1)^alpha: pixel alpha={slope_pix:+.3f}, angular alpha={slope_ang:+.3f}")
    return out


def inspect_existing_nautilus_posterior():
    print("\n=== 4. Empirical Correlation in Existing Reference Nautilus Run ===")
    p = EXAMPLE_DIR / "output_single/run_85zcwanw/posterior.pkl.gz"
    if not p.exists():
        print("  Reference posterior not found, skipping.")
        return None
    with gzip.open(p, "rb") as f:
        payload = pickle.load(f)
    names = list(payload["param_names"])
    samples = np.asarray(payload["samples"], dtype=np.float64)
    weights = np.asarray(payload["weights"], dtype=np.float64)
    weights = weights / np.sum(weights)
    ig = names.index("gamma")
    il = names.index("log_lambda_reg")
    g = samples[:, ig]
    ll = samples[:, il]
    mg = np.sum(weights * g)
    ml = np.sum(weights * ll)
    vg = np.sum(weights * (g - mg) ** 2)
    vl = np.sum(weights * (ll - ml) ** 2)
    cov_gl = np.sum(weights * (g - mg) * (ll - ml))
    corr = float(cov_gl / np.sqrt(vg * vl))
    slope = float(cov_gl / vg)
    res = {
        "source_file": str(p),
        "gamma_mean": float(mg),
        "gamma_std": float(np.sqrt(vg)),
        "log_lam_mean": float(ml),
        "log_lam_std": float(np.sqrt(vl)),
        "corr_gamma_loglam": corr,
        "slope_dloglam_dgamma": slope,
    }
    print(f"  run_85zcwanw (1st-order angular): gamma={mg:.4f}+/-{np.sqrt(vg):.4f}, log_lam={ml:.4f}+/-{np.sqrt(vl):.4f}")
    print(f"  Empirical Corr(gamma, log_lam_ang) = {corr:+.4f}, slope = {slope:+.3f}")
    return res


def main():
    t0 = time.time()
    image, noise, psf, data_mask, seed_mask, arc_ideal, truth = load_ref_data()

    res = {
        "exact_identity": test_exact_identity(image, noise, psf, data_mask, seed_mask, arc_ideal, truth),
        "ridge_and_hessian": test_ridge_and_hessian(image, noise, psf, data_mask, seed_mask, truth),
        "resolution_scaling": test_resolution_scaling(image, noise, psf, data_mask, seed_mask, truth),
        "existing_nautilus_run": inspect_existing_nautilus_posterior(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = OUT_DIR / "exp1_results.json"
    with out_path.open("w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {out_path} in {res['elapsed_sec']} s")


if __name__ == "__main__":
    main()
