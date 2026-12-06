"""Experiment 3:
  (A) Autodiff detached-bbox gradient error: angular vs pixel
  (B) 9D L-BFGS-B optimization convergence (detach_bbox=False and True): angular vs pixel
  (C) Float32 numerical accuracy & PCG convergence across box sizes / grid sizes (1st & 2nd order)
  (D) Static source box exact equivalence check across gamma
"""

from __future__ import annotations

import json
import os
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
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

import TinyLensGpu  # noqa: E402, F401
from TinyLensGpu.Inference import ParamU  # noqa: E402
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (  # noqa: E402
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (  # noqa: E402
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, SersicEllipse, Shear  # noqa: E402
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel  # noqa: E402
from TinyLensGpu.utils import load_lens_data  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light"
DATA_DIR = EXAMPLE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent

DPIX = 0.05
NSUB = 4


def load_ref_mock():
    image, noise, psf, data_mask = load_lens_data(
        image_path=DATA_DIR / "image.fits",
        noise_path=DATA_DIR / "noise.fits",
        psf_path=DATA_DIR / "psf.fits",
        mask_path=DATA_DIR / "mask.fits",
    )
    seed_mask = np.asarray(fits.getdata(DATA_DIR / "source_seed_mask.fits"), dtype=bool)
    with (DATA_DIR / "truth.json").open() as f:
        truth = json.load(f)
    return (
        np.asarray(image, dtype=np.float64),
        np.asarray(noise, dtype=np.float64),
        np.asarray(psf, dtype=np.float64),
        np.asarray(data_mask, dtype=bool),
        seed_mask,
        truth,
    )


def build_9d_model(
    image, noise, psf, data_mask, seed_mask, truth, *,
    n=40, reg_type="first-order", reg_units="pixel",
    backend="dense", dtype=jnp.float64,
    differentiate_source_bbox=True, fixed_bbox=None,
    evidence_logdet="slq",
):
    """9 dynamic params: [theta_E, gamma, e1, e2, center_x, center_y, gamma1, gamma2, log_lambda_reg]."""
    mass = truth["mass"]
    sh = truth["shear"]
    ll = truth["lens_light"]

    def dyn(name, val, lo, hi):
        p = ParamU(name, val, prior_type="uniform", prior_settings=[lo, hi], limits=[lo, hi])
        p.to_dynamic()
        return p

    epl = EPL(
        theta_E=dyn("theta_E", mass["theta_E"], 0.3, 3.0),
        gamma=dyn("gamma", mass["gamma"], 1.2, 2.8),
        e1=dyn("e1", mass["e1"], -0.8, 0.8),
        e2=dyn("e2", mass["e2"], -0.8, 0.8),
        center_x=dyn("center_x", mass["center_x"], -0.5, 0.5),
        center_y=dyn("center_y", mass["center_y"], -0.5, 0.5),
    )
    shear = Shear(
        gamma1=dyn("gamma1", sh["gamma1"], -0.5, 0.5),
        gamma2=dyn("gamma2", sh["gamma2"], -0.5, 0.5),
    )
    source = PixelizedSourceModel(
        n=n,
        regularization_type=reg_type,
        regularization_units=reg_units,
        log_lambda_reg=dyn("log_lambda_reg", 0.0, -30.0, 30.0),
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
    if backend == "dense":
        model = PixelizedImageProbModel(
            image_data=jnp.asarray(image, dtype=dtype),
            noise_map=jnp.asarray(noise, dtype=dtype),
            psf_kernel=jnp.asarray(psf, dtype=dtype),
            dpix=DPIX, nsub=NSUB, phys_model=phys,
            mask=data_mask, source_seed_mask=seed_mask, source_support_mask=seed_mask,
            fixed_source_bbox=fixed_bbox,
            solver_type="cholesky",
        )
        model.sim_obj.detach_bbox = not differentiate_source_bbox
        return model
    model = PixelizedImageProbModelOperator(
        image_data=jnp.asarray(image, dtype=dtype),
        noise_map=jnp.asarray(noise, dtype=dtype),
        psf_kernel=jnp.asarray(psf, dtype=dtype),
        dpix=DPIX, nsub=NSUB, phys_model=phys,
        mask=data_mask, source_seed_mask=seed_mask, source_support_mask=seed_mask,
        fixed_source_bbox=fixed_bbox,
        differentiate_source_bbox=differentiate_source_bbox,
        solver_type="pcg",
        evidence_logdet=evidence_logdet,
    )
    return model


def test_detached_gradient_errors(image, noise, psf, data_mask, seed_mask, truth):
    print("\n=== A. Detached-Bbox Gradient Error: angular vs pixel ===")
    mass = truth["mass"]
    sh = truth["shear"]
    base_mass = [
        mass["theta_E"], mass["gamma"], mass["e1"], mass["e2"],
        mass["center_x"], mass["center_y"], sh["gamma1"], sh["gamma2"],
    ]
    out = {}

    for reg_type, p in [("first-order", 2), ("second-order", 4)]:
        # Find approximate optimal log_lam_pix at truth
        m_pix_exact = build_9d_model(
            image, noise, psf, data_mask, seed_mask, truth,
            n=40, reg_type=reg_type, reg_units="pixel",
            backend="dense", differentiate_source_bbox=True,
        )
        m_pix_det = build_9d_model(
            image, noise, psf, data_mask, seed_mask, truth,
            n=40, reg_type=reg_type, reg_units="pixel",
            backend="dense", differentiate_source_bbox=False,
        )
        m_ang_exact = build_9d_model(
            image, noise, psf, data_mask, seed_mask, truth,
            n=40, reg_type=reg_type, reg_units="angular",
            backend="dense", differentiate_source_bbox=True,
        )
        m_ang_det = build_9d_model(
            image, noise, psf, data_mask, seed_mask, truth,
            n=40, reg_type=reg_type, reg_units="angular",
            backend="dense", differentiate_source_bbox=False,
        )

        vg_pix_ex = jax.jit(jax.value_and_grad(lambda x: m_pix_exact(x)))
        vg_pix_dt = jax.jit(jax.value_and_grad(lambda x: m_pix_det(x)))
        vg_ang_ex = jax.jit(jax.value_and_grad(lambda x: m_ang_exact(x)))
        vg_ang_dt = jax.jit(jax.value_and_grad(lambda x: m_ang_det(x)))

        # Rough optimal log_lam_pix at truth
        ll_opt = 0.55 if reg_type == "first-order" else 2.0
        # Refine with 1D Newton-like scan
        best_v = -1e30
        for ll_try in np.linspace(-2.0, 6.0, 33):
            v, _ = vg_pix_ex(jnp.asarray(base_mass + [ll_try], dtype=jnp.float64))
            if float(v) > best_v:
                best_v = float(v)
                ll_opt = float(ll_try)

        checkpoints = [
            ("truth_on_ridge", 2.30, ll_opt),
            ("truth_off_lam_p1", 2.30, ll_opt + 1.0),
            ("truth_off_lam_m1", 2.30, ll_opt - 1.0),
            ("isothermal_g2p0", 2.00, ll_opt),
            ("steep_g2p55", 2.55, ll_opt),
        ]

        rows = []
        for label, g_val, ll_pix_val in checkpoints:
            th_pix = np.array(base_mass + [ll_pix_val], dtype=np.float64)
            th_pix[1] = g_val
            bbox = [float(x) for x in m_pix_exact.evaluate(jnp.asarray(th_pix)).source_bbox]
            W = bbox[1] - bbox[0]
            log_sf = p * np.log(39.0 / W)
            th_ang = th_pix.copy()
            th_ang[8] = ll_pix_val - log_sf

            vp, gp_ex = vg_pix_ex(jnp.asarray(th_pix))
            _, gp_dt = vg_pix_dt(jnp.asarray(th_pix))
            va, ga_ex = vg_ang_ex(jnp.asarray(th_ang))
            _, ga_dt = vg_ang_dt(jnp.asarray(th_ang))

            gp_ex, gp_dt = np.asarray(gp_ex), np.asarray(gp_dt)
            ga_ex, ga_dt = np.asarray(ga_ex), np.asarray(ga_dt)

            # Relative errors on gamma gradient and full 8D mass gradient
            err_g_pix = abs(gp_dt[1] - gp_ex[1]) / max(abs(gp_ex[1]), 1e-12)
            err_g_ang = abs(ga_dt[1] - ga_ex[1]) / max(abs(ga_ex[1]), 1e-12)
            err_l2_pix = np.linalg.norm(gp_dt[:8] - gp_ex[:8]) / max(np.linalg.norm(gp_ex[:8]), 1e-12)
            err_l2_ang = np.linalg.norm(ga_dt[:8] - ga_ex[:8]) / max(np.linalg.norm(ga_ex[:8]), 1e-12)
            row = {
                "checkpoint": label,
                "gamma": g_val,
                "W": W,
                "log_ev": float(vp),
                "dE_dlam": float(gp_ex[8]),
                "dE_dgamma_pix_exact": float(gp_ex[1]),
                "dE_dgamma_pix_detach": float(gp_dt[1]),
                "dE_dgamma_ang_exact": float(ga_ex[1]),
                "dE_dgamma_ang_detach": float(ga_dt[1]),
                "rel_err_gamma_pix": float(err_g_pix),
                "rel_err_gamma_ang": float(err_g_ang),
                "rel_err_mass_l2_pix": float(err_l2_pix),
                "rel_err_mass_l2_ang": float(err_l2_ang),
            }
            rows.append(row)
            print(
                f"  [{reg_type} | {label:16s}] dE/dlam={gp_ex[8]:+7.1f} | "
                f"dE/dg err: pix={err_g_pix*100:6.2f}% ({gp_ex[1]:+7.1f} vs {gp_dt[1]:+7.1f}), "
                f"ang={err_g_ang*100:6.2f}% ({ga_ex[1]:+7.1f} vs {ga_dt[1]:+7.1f})"
            )
        out[reg_type] = rows
    return out


def test_lbfgs_optimization(image, noise, psf, data_mask, seed_mask, truth):
    print("\n=== B. 9D L-BFGS-B Optimization: angular vs pixel (full AD & detached) ===")
    mass = truth["mass"]
    sh = truth["shear"]
    # Scaled coordinates for L-BFGS-B
    scales = np.array([0.05, 0.2, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 1.0], dtype=np.float64)
    bounds_phys = [
        (0.5, 2.0), (1.3, 2.7), (-0.6, 0.6), (-0.6, 0.6),
        (-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.3), (-20.0, 20.0),
    ]
    out = {}

    for reg_type, p in [("first-order", 2), ("second-order", 4)]:
        out[reg_type] = {}
        for reg_units in ["pixel", "angular"]:
            for diff_bbox in [True, False]:
                key = f"{reg_units}_diff{int(diff_bbox)}"
                model = build_9d_model(
                    image, noise, psf, data_mask, seed_mask, truth,
                    n=40, reg_type=reg_type, reg_units=reg_units,
                    backend="dense", differentiate_source_bbox=diff_bbox,
                )
                vg = jax.jit(jax.value_and_grad(lambda x: model(x)))
                # Also exact gradient model to measure true residual grad norm at optimum
                m_check = build_9d_model(
                    image, noise, psf, data_mask, seed_mask, truth,
                    n=40, reg_type=reg_type, reg_units=reg_units,
                    backend="dense", differentiate_source_bbox=True,
                )
                vg_check = jax.jit(jax.value_and_grad(lambda x: m_check(x)))

                runs = []
                for g_init, ll_pix_init in [(1.85, 0.0), (2.00, 1.0), (2.55, -1.0)]:
                    x0 = np.array([
                        mass["theta_E"] + 0.03, g_init, mass["e1"] - 0.03, mass["e2"] + 0.02,
                        0.01, -0.01, sh["gamma1"] - 0.01, sh["gamma2"] + 0.01, ll_pix_init,
                    ], dtype=np.float64)
                    if reg_units == "angular":
                        bbox0 = [float(x) for x in model.evaluate(jnp.asarray(x0)).source_bbox]
                        W0 = bbox0[1] - bbox0[0]
                        x0[8] = ll_pix_init - p * np.log(39.0 / W0)

                    bnds_u = [((lo - c) / s, (hi - c) / s) for (lo, hi), c, s in zip(bounds_phys, x0, scales)]

                    def fun(u):
                        x = x0 + u * scales
                        v, g = vg(jnp.asarray(x, dtype=jnp.float64))
                        v_f = float(v)
                        g_np = np.asarray(g, dtype=np.float64)
                        if not np.isfinite(v_f) or not np.all(np.isfinite(g_np)):
                            return 1e30, np.zeros_like(u)
                        return -v_f, -(g_np * scales)

                    res = minimize(
                        fun, np.zeros(9), method="L-BFGS-B", jac=True, bounds=bnds_u,
                        options={"maxiter": 120, "ftol": 1e-12, "gtol": 1e-6},
                    )
                    x_opt = x0 + res.x * scales
                    v_ex, g_ex = vg_check(jnp.asarray(x_opt, dtype=jnp.float64))
                    g_inf = float(np.max(np.abs(np.asarray(g_ex) * scales)))
                    runs.append({
                        "gamma_init": g_init,
                        "gamma_final": float(x_opt[1]),
                        "log_lam_final": float(x_opt[8]),
                        "log_ev_final": float(v_ex),
                        "nit": int(res.nit),
                        "nfev": int(res.nfev),
                        "exact_scaled_grad_inf": g_inf,
                        "success": bool(res.success),
                    })
                out[reg_type][key] = runs
                g_med = np.mean([r["gamma_final"] for r in runs])
                nfev_mean = np.mean([r["nfev"] for r in runs])
                ev_mean = np.mean([r["log_ev_final"] for r in runs])
                g_inf_mean = np.mean([r["exact_scaled_grad_inf"] for r in runs])
                print(
                    f"  [{reg_type:12s} | {key:14s}] mean gamma={g_med:.5f}, "
                    f"mean logE={ev_mean:.3f}, mean nfev={nfev_mean:5.1f}, "
                    f"mean |grad_exact|_inf={g_inf_mean:.3e}"
                )
    return out


def test_float32_precision_and_static_box(image, noise, psf, data_mask, seed_mask, truth):
    print("\n=== C. Float32 Numerical Accuracy & Static Box Exact Equivalence ===")
    mass = truth["mass"]
    sh = truth["shear"]
    base_mass = [
        mass["theta_E"], mass["gamma"], mass["e1"], mass["e2"],
        mass["center_x"], mass["center_y"], sh["gamma1"], sh["gamma2"],
    ]

    # C1. Float32 vs Float64 operator PCG+SLQ parity across n and reg_type
    precision_rows = []
    for reg_type, p in [("first-order", 2), ("second-order", 4)]:
        for n in [40, 80]:
            for g_val in [1.6, 2.3]:
                ll_pix = 0.55 if reg_type == "first-order" else 2.0
                th_pix = np.array(base_mass + [ll_pix], dtype=np.float64)
                th_pix[1] = g_val

                # Reference: operator f64 with pixel unit
                m_ref = build_9d_model(
                    image, noise, psf, data_mask, seed_mask, truth,
                    n=n, reg_type=reg_type, reg_units="pixel",
                    backend="operator", dtype=jnp.float64,
                )
                r_ref = m_ref.evaluate(jnp.asarray(th_pix, dtype=jnp.float64))
                ev_ref = float(r_ref.log_evidence)
                bbox = [float(x) for x in r_ref.source_bbox]
                W = bbox[1] - bbox[0]
                sf = ((n - 1) / W) ** p
                ll_ang = ll_pix - np.log(sf)
                th_ang = th_pix.copy()
                th_ang[8] = ll_ang

                # Compare operator f32 pixel vs operator f32 angular
                row = {"reg_type": reg_type, "n": n, "gamma": g_val, "W": W, "scale_factor": float(sf), "ev_ref_f64": ev_ref}
                for reg_units, th in [("pixel", th_pix), ("angular", th_ang)]:
                    for ev_mode in ["slq", "block"]:
                        m32 = build_9d_model(
                            image, noise, psf, data_mask, seed_mask, truth,
                            n=n, reg_type=reg_type, reg_units=reg_units,
                            backend="operator", dtype=jnp.float32,
                            evidence_logdet=ev_mode,
                        )
                        r32 = m32.evaluate(jnp.asarray(th, dtype=jnp.float32))
                        ev32 = float(r32.log_evidence)
                        iters = int(r32.solver_info.n_iter)
                        conv = bool(r32.solver_info.converged)
                        row[f"{reg_units}_{ev_mode}_f32"] = {
                            "log_ev": ev32,
                            "diff_vs_ref": float(ev32 - ev_ref) if ev_mode == "slq" else None,
                            "n_iter": iters,
                            "converged": conv,
                        }
                # Also f32 pixel vs angular difference directly for SLQ and Block
                row["slq_f32_ang_minus_pix"] = (
                    row["angular_slq_f32"]["log_ev"] - row["pixel_slq_f32"]["log_ev"]
                )
                row["block_f32_ang_minus_pix"] = (
                    row["angular_block_f32"]["log_ev"] - row["pixel_block_f32"]["log_ev"]
                )
                precision_rows.append(row)
                print(
                    f"  [{reg_type:12s} n={n:2d} g={g_val:.1f} sf={sf:.2e}] "
                    f"SLQ f32 err: pix={row['pixel_slq_f32']['diff_vs_ref']:+.4f} (it={row['pixel_slq_f32']['n_iter']}), "
                    f"ang={row['angular_slq_f32']['diff_vs_ref']:+.4f} (it={row['angular_slq_f32']['n_iter']}) | "
                    f"Block f32 (ang-pix)={row['block_f32_ang_minus_pix']:+.4f}"
                )

    # C2. Static source box exact equivalence across gamma
    print("\n=== D. Static Source Box Exact Equivalence Check ===")
    m_tmp = build_9d_model(
        image, noise, psf, data_mask, seed_mask, truth,
        n=40, reg_type="first-order", reg_units="pixel", backend="dense",
    )
    fixed_bbox = tuple(float(x) for x in m_tmp.evaluate(jnp.asarray(base_mass + [0.5])).source_bbox)
    W_fix = fixed_bbox[1] - fixed_bbox[0]
    static_rows = []
    for reg_type, p in [("first-order", 2), ("second-order", 4)]:
        m_fix_pix = build_9d_model(
            image, noise, psf, data_mask, seed_mask, truth,
            n=40, reg_type=reg_type, reg_units="pixel", backend="dense", fixed_bbox=fixed_bbox,
        )
        m_fix_ang = build_9d_model(
            image, noise, psf, data_mask, seed_mask, truth,
            n=40, reg_type=reg_type, reg_units="angular", backend="dense", fixed_bbox=fixed_bbox,
        )
        const_shift = p * np.log(39.0 / W_fix)
        max_ev_diff = 0.0
        max_src_diff = 0.0
        for g_val in [1.7, 2.0, 2.3, 2.6]:
            th_p = np.array(base_mass + [1.0], dtype=np.float64)
            th_p[1] = g_val
            th_a = th_p.copy()
            th_a[8] = 1.0 - const_shift
            rp = m_fix_pix.evaluate(jnp.asarray(th_p))
            ra = m_fix_ang.evaluate(jnp.asarray(th_a))
            max_ev_diff = max(max_ev_diff, abs(float(ra.log_evidence) - float(rp.log_evidence)))
            max_src_diff = max(max_src_diff, float(np.max(np.abs(np.asarray(ra.source_pixels) - np.asarray(rp.source_pixels)))))
        static_rows.append({
            "reg_type": reg_type,
            "fixed_bbox": list(fixed_bbox),
            "constant_log_shift": float(const_shift),
            "max_ev_diff_across_gamma": float(max_ev_diff),
            "max_source_pixel_diff": float(max_src_diff),
        })
        print(
            f"  [static box | {reg_type:12s}] constant shift={const_shift:.4f} (independent of gamma): "
            f"max|dLogE|={max_ev_diff:.3e}, max|dS|={max_src_diff:.3e}"
        )

    return {"float32_precision": precision_rows, "static_box_equivalence": static_rows}


def main():
    t0 = time.time()
    image, noise, psf, data_mask, seed_mask, truth = load_ref_mock()
    res = {
        "detached_gradients": test_detached_gradient_errors(image, noise, psf, data_mask, seed_mask, truth),
        "lbfgs_optimization": test_lbfgs_optimization(image, noise, psf, data_mask, seed_mask, truth),
        "precision_and_static": test_float32_precision_and_static_box(image, noise, psf, data_mask, seed_mask, truth),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "exp3_results.json"
    with out_path.open("w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {out_path} in {res['elapsed_sec']} s")


if __name__ == "__main__":
    main()
