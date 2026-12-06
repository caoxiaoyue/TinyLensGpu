"""Experiment 4: Full end-to-end 15D Nautilus posterior sampling on the exact
reference example (examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light).

Compares angular vs pixel regularization units on:
  - 1st-order with example prior [log(1e-3), log(1e3)]
  - 2nd-order with library default prior [log(1e-4), log(1e4)] (exposes clipping bias!)
  - 2nd-order angular with widened prior [log(1e-8), log(1e4)] (unclipped control)
  - 1st-order with log_lambda_reg frozen at SIE (gamma=2.0) optimum (exposes fixed-lambda bias!)
"""

from __future__ import annotations

import argparse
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
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from astropy.io import fits
from nautilus import Sampler

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light"
DATA_DIR = EXAMPLE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(EXAMPLE_DIR))

from TinyLensGpu.Inference import ParamU  # noqa: E402
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (  # noqa: E402
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel  # noqa: E402
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel  # noqa: E402
from TinyLensGpu.example_support import SamplingConfig, posterior_quantiles, run_sampling  # noqa: E402

from epl_lens_light_utils import (  # noqa: E402
    DPIX,
    NSUB,
    SOURCE_N,
    _mass_from_truth,
    read_data,
    sersic_lens,
    truth_positions,
    uniform_param,
)


CASES = {
    "1st_angular_ex": dict(
        reg_type="first-order",
        reg_units="angular",
        log_lam_bounds=(float(np.log(1e-3)), float(np.log(1e3))),
        fixed_log_lam=None,
    ),
    "1st_pixel_ex": dict(
        reg_type="first-order",
        reg_units="pixel",
        log_lam_bounds=(float(np.log(1e-3)), float(np.log(1e3))),
        fixed_log_lam=None,
    ),
    "2nd_angular_default": dict(
        reg_type="second-order",
        reg_units="angular",
        log_lam_bounds=(float(np.log(1e-4)), float(np.log(1e4))),
        fixed_log_lam=None,
    ),
    "2nd_pixel_default": dict(
        reg_type="second-order",
        reg_units="pixel",
        log_lam_bounds=(float(np.log(1e-4)), float(np.log(1e4))),
        fixed_log_lam=None,
    ),
    "2nd_angular_wide": dict(
        reg_type="second-order",
        reg_units="angular",
        log_lam_bounds=(float(np.log(1e-8)), float(np.log(1e4))),
        fixed_log_lam=None,
    ),
}


def build_case_model(image, noise, psf, data_mask, seed_mask, positions, truth, cfg):
    epl, shear = _mass_from_truth(truth)
    if cfg["fixed_log_lam"] is None:
        lo, hi = cfg["log_lam_bounds"]
        log_lam = uniform_param("log_lambda_reg", lo, hi)
    else:
        log_lam = ParamU("log_lambda_reg", float(cfg["fixed_log_lam"]))
        log_lam.to_static(float(cfg["fixed_log_lam"]))

    source = PixelizedSourceModel(
        n=SOURCE_N,
        interpolation="bilinear",
        regularization_type=cfg["reg_type"],
        regularization_units=cfg["reg_units"],
        log_lambda_reg=log_lam,
    )
    phys = PhysicalModel(
        lens_mass=[epl, shear],
        source_light=[source],
        lens_light=[sersic_lens(None)],
    )
    pos_config = {
        "positions": np.asarray(positions, dtype=float).tolist(),
        "threshold_arcsec": 0.3,
        "min_log_like": -1.0e10,
    }
    model = PixelizedImageProbModelOperator(
        image_data=image,
        noise_map=noise,
        psf_kernel=psf,
        dpix=DPIX,
        nsub=NSUB,
        phys_model=phys,
        mask=data_mask,
        source_seed_mask=seed_mask,
        source_support_mask=seed_mask,
        position_likelihood=pos_config,
        solver_type="pcg",
    )
    return model, source


def summarize_stage(stage, case_name, cfg, elapsed):
    names = list(stage.param_names)
    samples = np.asarray(stage.samples, dtype=np.float64)
    weights = np.asarray(stage.weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    quantiles = posterior_quantiles(stage)

    ig = names.index("gamma")
    g = samples[:, ig]
    mg = float(np.sum(weights * g))
    sg = float(np.sqrt(np.sum(weights * (g - mg) ** 2)))

    corr_gl = None
    slope_gl = None
    ll_stats = None
    if "log_lambda_reg" in names:
        il = names.index("log_lambda_reg")
        ll = samples[:, il]
        ml = float(np.sum(weights * ll))
        sl = float(np.sqrt(np.sum(weights * (ll - ml) ** 2)))
        cov_gl = float(np.sum(weights * (g - mg) * (ll - ml)))
        corr_gl = float(cov_gl / np.sqrt(max(sg * sg * sl * sl, 1e-30)))
        slope_gl = float(cov_gl / max(sg * sg, 1e-30))
        lo, hi = cfg["log_lam_bounds"]
        ll_stats = {
            "mean": ml,
            "std": sl,
            "q16": float(quantiles["log_lambda_reg"][0]),
            "median": float(quantiles["log_lambda_reg"][1]),
            "q84": float(quantiles["log_lambda_reg"][2]),
            "dist_to_lower_bound": float(quantiles["log_lambda_reg"][1] - lo),
            "frac_within_0p05_of_lower": float(np.sum(weights[ll < lo + 0.05])),
        }

    return {
        "case": case_name,
        "config": cfg,
        "elapsed_sec": round(elapsed, 2),
        "log_z": float(stage.log_z),
        "n_samples": int(len(samples)),
        "gamma": {
            "mean": mg,
            "std": sg,
            "q16": float(quantiles["gamma"][0]),
            "median": float(quantiles["gamma"][1]),
            "q84": float(quantiles["gamma"][2]),
            "bias_vs_truth": float(mg - 2.3),
            "bias_in_sigma": float((mg - 2.3) / sg) if sg > 0 else 0.0,
        },
        "log_lambda_reg": ll_stats,
        "corr_gamma_loglam": corr_gl,
        "slope_dloglam_dgamma": slope_gl,
        "quantiles": {k: [float(v) for v in vals] for k, vals in quantiles.items()},
    }


def run_case(case_name, *, n_live=150, n_eff=600, n_batch=100, seed=42):
    cfg = dict(CASES[case_name])
    image, noise, psf, data_mask = read_data(DATA_DIR)
    seed_mask = np.asarray(fits.getdata(DATA_DIR / "source_seed_mask.fits"), dtype=bool)
    with (DATA_DIR / "truth.json").open() as f:
        truth = json.load(f)
    positions = truth_positions(truth)

    model, source = build_case_model(image, noise, psf, data_mask, seed_mask, positions, truth, cfg)
    print(f"\n=== Nautilus Case: {case_name} ({cfg['reg_type']}, {cfg['reg_units']}, bounds={cfg['log_lam_bounds']}) ===")
    t0 = time.time()
    stage = run_sampling(
        model,
        SamplingConfig(
            n_live=n_live,
            n_eff=n_eff,
            vectorized=True,
            n_batch=n_batch,
            stabilize_weights=True,
        ),
        tag=case_name,
        sampler_factory=lambda *a, **kw: Sampler(*a, seed=seed, **kw),
    )
    elapsed = time.time() - t0
    summary = summarize_stage(stage, case_name, cfg, elapsed)

    case_dir = OUT_DIR / "nautilus_runs" / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(case_dir / "posterior.pkl.gz", "wb") as f:
        pickle.dump(stage.cache_payload(), f)
    with (case_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    g = summary["gamma"]
    print(
        f"  [{case_name}] DONE in {elapsed:.1f}s | log_z={summary['log_z']:.2f} | "
        f"gamma={g['median']:.4f} [{g['q16']:.4f}, {g['q84']:.4f}] "
        f"(bias={g['bias_vs_truth']:+.4f}, {g['bias_in_sigma']:+.2f} sigma) | "
        f"Corr(g, log_lam)={summary['corr_gamma_loglam']}"
    )
    if summary["log_lambda_reg"] is not None:
        ll = summary["log_lambda_reg"]
        print(
            f"  [{case_name}] log_lam={ll['median']:.4f} [{ll['q16']:.4f}, {ll['q84']:.4f}] "
            f"(dist_to_lo={ll['dist_to_lower_bound']:.3f}, near_lo_frac={ll['frac_within_0p05_of_lower']:.3f})"
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=list(CASES.keys()))
    parser.add_argument("--n-live", type=int, default=150)
    parser.add_argument("--n-eff", type=int, default=600)
    parser.add_argument("--n-batch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_path = OUT_DIR / "exp4_results.json"
    all_res = {}
    if results_path.exists():
        with results_path.open() as f:
            all_res = json.load(f)

    for c in args.cases:
        all_res[c] = run_case(c, n_live=args.n_live, n_eff=args.n_eff, n_batch=args.n_batch, seed=args.seed)
        with results_path.open("w") as f:
            json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
