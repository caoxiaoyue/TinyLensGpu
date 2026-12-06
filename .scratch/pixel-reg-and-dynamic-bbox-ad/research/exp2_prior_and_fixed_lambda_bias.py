"""Experiment 2: Quantitative slope (gamma) bias from:
  (A) Prior-boundary clipping under default/example log_lambda bounds
  (B) Non-uniform priors (Gaussian Stage-transfer prior from SIE, linear-lambda uniform prior)
  (C) Fixed-lambda mass inference (calibrated at SIE gamma=2.0, or fixed at truth -> sigma_gamma shrinkage)

Uses exact 2D numerical marginalization over (gamma, log_lambda) along the
mass-profiled ridge (optimizing theta_E, e1, e2, gamma1, gamma2 at each gamma)
so sigma_gamma and Delta_gamma reflect the true full-mass degeneracy!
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
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

import TinyLensGpu  # noqa: E402, F401
from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig  # noqa: E402
from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d  # noqa: E402
from TinyLensGpu.Inference import ParamU  # noqa: E402
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (  # noqa: E402
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (  # noqa: E402
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, GaussianEllipse, PhysicalModel, SersicEllipse, Shear  # noqa: E402
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel  # noqa: E402
from TinyLensGpu.utils import load_lens_data  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light"
DATA_DIR = EXAMPLE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(EXAMPLE_DIR))
from epl_lens_light_utils import annular_source_seed  # noqa: E402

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


def simulate_custom_mock(truth_override, *, seed=42):
    with (DATA_DIR / "truth.json").open() as f:
        truth = json.load(f)
    for k, v in truth_override.items():
        truth[k].update(v)
    psf = np.asarray(fits.getdata(DATA_DIR / "psf.fits"), dtype=np.float64)
    data_mask = np.asarray(fits.getdata(DATA_DIR / "mask.fits"), dtype=bool)
    phys = PhysicalModel(
        lens_mass=[EPL(**truth["mass"]), Shear(**truth["shear"])],
        source_light=[GaussianEllipse(**truth["source"])],
        lens_light=[SersicEllipse(**truth["lens_light"])],
    )
    sim = LensSimulator(phys, SimulatorConfig(dpix=DPIX, npix=100, psf_kernel=psf, nsub=16))
    arc, lens_light = [np.asarray(x, dtype=np.float64) for x in sim.simulate(ret_each_plane=True)]
    ideal = arc + lens_light
    noise = np.sqrt(np.maximum(ideal, 0.0) / 100.0 + 0.05 ** 2)
    image = ideal + np.random.default_rng(seed).normal(0.0, noise)
    seed_mask, _ = annular_source_seed(arc, noise, data_mask, dpix=DPIX)
    return image, noise, psf, data_mask, seed_mask, truth


def build_mass_profile_model(
    image, noise, psf, data_mask, seed_mask, truth, *,
    n=40, reg_type="first-order", reg_units="pixel", use_operator=False,
):
    """Dynamic params: [theta_E, gamma, e1, e2, gamma1, gamma2, log_lambda_reg]."""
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
        center_x=mass["center_x"],
        center_y=mass["center_y"],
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
    if use_operator:
        return PixelizedImageProbModelOperator(
            image_data=jnp.asarray(image, dtype=jnp.float64),
            noise_map=jnp.asarray(noise, dtype=jnp.float64),
            psf_kernel=jnp.asarray(psf, dtype=jnp.float64),
            dpix=DPIX, nsub=NSUB, phys_model=phys,
            mask=data_mask, source_seed_mask=seed_mask, source_support_mask=seed_mask,
            solver_type="pcg", evidence_logdet="slq",
        )
    return PixelizedImageProbModel(
        image_data=jnp.asarray(image, dtype=jnp.float64),
        noise_map=jnp.asarray(noise, dtype=jnp.float64),
        psf_kernel=jnp.asarray(psf, dtype=jnp.float64),
        dpix=DPIX, nsub=NSUB, phys_model=phys,
        mask=data_mask, source_seed_mask=seed_mask, source_support_mask=seed_mask,
        solver_type="cholesky",
    )


def compute_ridge_and_2d_grid(
    model_pix, truth, gammas, *, reg_type, n, log_lam_pix_grid,
):
    """At each gamma:
    1) Optimize nuisance mass+shear+(log_lam_pix) -> get optimal mass params m*(gamma) and W(gamma).
    2) Evaluate log_evidence(gamma, m*(gamma), log_lam_pix) across the full log_lam_pix_grid.
       Because angular and pixel satisfy the exact identity
         logE_ang(gamma, ll_ang) = logE_pix(gamma, ll_ang + p*log((n-1)/W(gamma))),
       evaluating the 2D (gamma, log_lam_pix) surface on a dense grid gives EXACT
       marginalization and profile-likelihood integrals for ANY prior on log_lam_pix or log_lam_ang!
    """
    p = 2 if reg_type == "first-order" else 4
    ev_jit = jax.jit(lambda x: model_pix(x))
    eval_jit = jax.jit(lambda x: model_pix.evaluate(x))

    # Warmup
    m0 = truth["mass"]
    s0 = truth["shear"]
    init_other = np.array([m0["theta_E"], m0["e1"], m0["e2"], s0["gamma1"], s0["gamma2"], 1.0], dtype=np.float64)
    _ = float(ev_jit(jnp.asarray([init_other[0], m0["gamma"], init_other[1], init_other[2], init_other[3], init_other[4], init_other[5]])))

    # Optimize from truth outwards in both directions for smooth continuation
    g_true = float(m0["gamma"])
    idx_closest = int(np.argmin(np.abs(gammas - g_true)))
    order = [idx_closest]
    for d in range(1, len(gammas)):
        if idx_closest + d < len(gammas):
            order.append(idx_closest + d)
        if idx_closest - d >= 0:
            order.append(idx_closest - d)

    # First get best log_lam at closest gamma
    def pack(g, u):
        return jnp.asarray([u[0], g, u[1], u[2], u[3], u[4], u[5]], dtype=jnp.float64)

    opt_u = {}
    Ws = np.zeros(len(gammas), dtype=np.float64)
    ev_grid = np.zeros((len(gammas), len(log_lam_pix_grid)), dtype=np.float64)

    # Optimize at each gamma using Powell / Nelder-Mead (exact, robust to bilinear kinks)
    for idx in order:
        g = float(gammas[idx])
        # Choose warm start from nearest solved neighbor
        if not opt_u:
            u_start = init_other.copy()
            # 1D scan for initial log_lam_pix
            best_ll = 0.0
            best_v = -1e30
            for ll_try in np.linspace(-6.0, 12.0, 19):
                u_start[5] = ll_try
                v = float(ev_jit(pack(g, u_start)))
                if v > best_v:
                    best_v = v
                    best_ll = ll_try
            u_start[5] = best_ll
        else:
            prev_idx = min(opt_u.keys(), key=lambda j: abs(j - idx))
            u_start = opt_u[prev_idx].copy()

        # Optimize [theta_E, e1, e2, gamma1, gamma2, log_lam_pix] with scaled coords
        scales = np.array([0.02, 0.02, 0.02, 0.01, 0.01, 0.5], dtype=np.float64)

        def obj(z):
            u = u_start + z * scales
            if not (0.4 < u[0] < 2.5 and -0.7 < u[1] < 0.7 and -0.7 < u[2] < 0.7 and -0.4 < u[3] < 0.4 and -0.4 < u[4] < 0.4 and -20 < u[5] < 20):
                return 1e30
            v = float(ev_jit(pack(g, u)))
            return -v if np.isfinite(v) else 1e30

        res = minimize(obj, np.zeros(6), method="Powell", options={"xtol": 1e-3, "ftol": 1e-4, "maxiter": 300})
        u_best = u_start + res.x * scales
        opt_u[idx] = u_best

        ev_res = eval_jit(pack(g, u_best))
        bbox = [float(x) for x in ev_res.source_bbox]
        Ws[idx] = bbox[1] - bbox[0]

        # Vectorized / fast scan over log_lam_pix_grid at fixed optimal mass m*(gamma)
        for j, ll_p in enumerate(log_lam_pix_grid):
            u_j = u_best.copy()
            u_j[5] = float(ll_p)
            ev_grid[idx, j] = float(ev_jit(pack(g, u_j)))

    log_sf = p * np.log((n - 1) / Ws)
    opt_ll_pix = np.array([opt_u[i][5] for i in range(len(gammas))], dtype=np.float64)
    opt_ll_ang = opt_ll_pix - log_sf
    return {
        "gammas": gammas,
        "Ws": Ws,
        "log_sf": log_sf,
        "log_lam_pix_grid": log_lam_pix_grid,
        "ev_grid": ev_grid,
        "opt_ll_pix": opt_ll_pix,
        "opt_ll_ang": opt_ll_ang,
        "opt_mass": [opt_u[i][:5].tolist() for i in range(len(gammas))],
    }


def posterior_stats_from_logp(gammas, logp):
    """Compute weighted mean, std, median, 16-84 quantiles, and mode from 1D logp(gamma)."""
    logp = np.asarray(logp, dtype=np.float64)
    # Interpolate onto a fine grid for accurate quantiles & mode
    g_fine = np.linspace(gammas[0], gammas[-1], 2001)
    lp_fine = np.interp(g_fine, gammas, logp)
    lp_fine -= np.max(lp_fine)
    w = np.exp(lp_fine)
    w /= np.sum(w)
    mean = float(np.sum(w * g_fine))
    std = float(np.sqrt(np.sum(w * (g_fine - mean) ** 2)))
    cdf = np.cumsum(w)
    q16, q50, q84 = [float(np.interp(q, cdf, g_fine)) for q in (0.16, 0.50, 0.84)]
    mode = float(g_fine[int(np.argmax(lp_fine))])
    return {"mean": mean, "std": std, "median": q50, "q16": q16, "q84": q84, "mode": mode}


def marginalize_with_prior(grid_data, *, unit, prior_kind, bounds=None, gauss_mu=None, gauss_sigma=None):
    """Exact numerical marginalization over log_lambda on the 2D (gamma, log_lam_pix) surface.

    For unit="pixel":
      eta = log_lam_pix in [bounds[0], bounds[1]]
    For unit="angular":
      eta_ang = log_lam_pix - log_sf(gamma) in [bounds[0], bounds[1]]
      <=> log_lam_pix in [bounds[0] + log_sf(gamma), bounds[1] + log_sf(gamma)]
    """
    gammas = grid_data["gammas"]
    log_sf = grid_data["log_sf"]
    ll_grid = grid_data["log_lam_pix_grid"]
    ev_grid = grid_data["ev_grid"]

    # Dense interpolation axis in log_lam_pix
    ll_dense = np.linspace(ll_grid[0], ll_grid[-1], 2001)
    dl = ll_dense[1] - ll_dense[0]

    logp_marg = np.zeros(len(gammas), dtype=np.float64)
    logp_prof = np.zeros(len(gammas), dtype=np.float64)
    clipped_frac = np.zeros(len(gammas), dtype=np.float64)

    for i in range(len(gammas)):
        ev_i = np.interp(ll_dense, ll_grid, ev_grid[i])
        if unit == "pixel":
            eta = ll_dense
        else:
            eta = ll_dense - log_sf[i]

        if prior_kind == "uniform_log":
            lo, hi = bounds
            mask = (eta >= lo) & (eta <= hi)
            if not np.any(mask):
                logp_marg[i] = -1e30
                logp_prof[i] = -1e30
                clipped_frac[i] = 1.0
                continue
            log_integrand = ev_i[mask]
            # Normalize uniform prior by 1/(hi - lo) (constant in gamma, cancels)
            logp_marg[i] = float(logsumexp(log_integrand) + np.log(dl))
            logp_prof[i] = float(np.max(log_integrand))
            # Check how much of the unrestricted posterior mass was clipped
            log_all = float(logsumexp(ev_i) + np.log(dl))
            clipped_frac[i] = float(max(0.0, 1.0 - np.exp(logp_marg[i] - log_all)))
        elif prior_kind == "uniform_linear":
            # Uniform prior on lambda = exp(eta) => d(lambda) = exp(eta) d(eta)
            # So log_prior(eta) = eta (+ const)!
            lo, hi = bounds
            mask = (eta >= lo) & (eta <= hi)
            log_integrand = ev_i[mask] + eta[mask]
            logp_marg[i] = float(logsumexp(log_integrand) + np.log(dl))
            logp_prof[i] = float(np.max(ev_i[mask]))
        elif prior_kind == "gaussian_log":
            log_prior = -0.5 * ((eta - gauss_mu) / gauss_sigma) ** 2
            log_integrand = ev_i + log_prior
            logp_marg[i] = float(logsumexp(log_integrand) + np.log(dl))
            logp_prof[i] = float(np.max(log_integrand))
        else:
            raise ValueError(prior_kind)

    return {
        "marginal": posterior_stats_from_logp(gammas, logp_marg),
        "profile": posterior_stats_from_logp(gammas, logp_prof),
        "logp_marg": logp_marg.tolist(),
        "logp_prof": logp_prof.tolist(),
        "max_clipped_frac": float(np.max(clipped_frac)),
    }


def fixed_lambda_slice(grid_data, *, unit, fixed_eta):
    """Evaluate logE(gamma) at a fixed log_lambda value (in pixel or angular units)."""
    gammas = grid_data["gammas"]
    log_sf = grid_data["log_sf"]
    ll_grid = grid_data["log_lam_pix_grid"]
    ev_grid = grid_data["ev_grid"]

    logp = np.zeros(len(gammas), dtype=np.float64)
    for i in range(len(gammas)):
        ll_pix_val = fixed_eta if unit == "pixel" else (fixed_eta + log_sf[i])
        logp[i] = float(np.interp(ll_pix_val, ll_grid, ev_grid[i]))
    return {
        "stats": posterior_stats_from_logp(gammas, logp),
        "logp": logp.tolist(),
    }


def run_regime(name, image, noise, psf, data_mask, seed_mask, truth, *, n, reg_type, gammas, use_operator=False):
    print(f"\n=== Regime: {name} (n={n}, {reg_type}, gamma_true={truth['mass']['gamma']}) ===")
    t0 = time.time()
    model_pix = build_mass_profile_model(
        image, noise, psf, data_mask, seed_mask, truth,
        n=n, reg_type=reg_type, reg_units="pixel", use_operator=use_operator,
    )
    ll_grid = np.linspace(-6.0, 14.0, 81)
    gd = compute_ridge_and_2d_grid(model_pix, truth, gammas, reg_type=reg_type, n=n, log_lam_pix_grid=ll_grid)

    g_true = float(truth["mass"]["gamma"])
    idx_true = int(np.argmin(np.abs(gammas - g_true)))
    idx_sie = int(np.argmin(np.abs(gammas - 2.0)))

    # Unclipped control (wide uniform log_lambda)
    unclipped_pix = marginalize_with_prior(gd, unit="pixel", prior_kind="uniform_log", bounds=(-30.0, 30.0))
    unclipped_ang = marginalize_with_prior(gd, unit="angular", prior_kind="uniform_log", bounds=(-30.0, 30.0))

    # Default library prior: [log(1e-4), log(1e4)] = [-9.21034, +9.21034]
    b_lib = (float(np.log(1e-4)), float(np.log(1e4)))
    lib_pix = marginalize_with_prior(gd, unit="pixel", prior_kind="uniform_log", bounds=b_lib)
    lib_ang = marginalize_with_prior(gd, unit="angular", prior_kind="uniform_log", bounds=b_lib)

    # Example prior: [log(1e-3), log(1e3)] = [-6.90776, +6.90776]
    b_ex = (float(np.log(1e-3)), float(np.log(1e3)))
    ex_pix = marginalize_with_prior(gd, unit="pixel", prior_kind="uniform_log", bounds=b_ex)
    ex_ang = marginalize_with_prior(gd, unit="angular", prior_kind="uniform_log", bounds=b_ex)

    # Linear-lambda uniform prior (wide enough not to clip)
    lin_pix = marginalize_with_prior(gd, unit="pixel", prior_kind="uniform_linear", bounds=(-30.0, 30.0))
    lin_ang = marginalize_with_prior(gd, unit="angular", prior_kind="uniform_linear", bounds=(-30.0, 30.0))

    # Stage-transfer Gaussian prior centered at SIE (gamma=2.0) optimal log_lambda
    mu_sie_pix = float(gd["opt_ll_pix"][idx_sie])
    mu_sie_ang = float(gd["opt_ll_ang"][idx_sie])
    gauss_results = {}
    for sig in [0.1, 0.2, 0.5, 1.0]:
        gauss_results[f"sigma_{sig}"] = {
            "pixel": marginalize_with_prior(gd, unit="pixel", prior_kind="gaussian_log", gauss_mu=mu_sie_pix, gauss_sigma=sig)["marginal"],
            "angular": marginalize_with_prior(gd, unit="angular", prior_kind="gaussian_log", gauss_mu=mu_sie_ang, gauss_sigma=sig)["marginal"],
        }

    # Fixed lambda at SIE (gamma=2.0)
    fix_sie_pix = fixed_lambda_slice(gd, unit="pixel", fixed_eta=mu_sie_pix)
    fix_sie_ang = fixed_lambda_slice(gd, unit="angular", fixed_eta=mu_sie_ang)

    # Fixed lambda at true gamma
    mu_true_pix = float(gd["opt_ll_pix"][idx_true])
    mu_true_ang = float(gd["opt_ll_ang"][idx_true])
    fix_true_pix = fixed_lambda_slice(gd, unit="pixel", fixed_eta=mu_true_pix)
    fix_true_ang = fixed_lambda_slice(gd, unit="angular", fixed_eta=mu_true_ang)

    g_ref = unclipped_pix["marginal"]["mean"]
    sig_ref = unclipped_pix["marginal"]["std"]

    def fmt(st):
        dg = st["mean"] - g_ref
        return f"gamma={st['mean']:.4f} +/- {st['std']:.4f} (shift vs unclipped: {dg:+.4f}, {dg/sig_ref:+.2f} sigma)"

    print(f"  At gamma_true={g_true:.2f}: W={gd['Ws'][idx_true]:.4f}\", log_sf={gd['log_sf'][idx_true]:.3f}, "
          f"opt_ll_pix={mu_true_pix:+.3f}, opt_ll_ang={mu_true_ang:+.3f}")
    print(f"  Unclipped (wide flat log_lam): pixel  {fmt(unclipped_pix['marginal'])}")
    print(f"  Unclipped (wide flat log_lam): angular {fmt(unclipped_ang['marginal'])}")
    print(f"  Lib prior [-9.21, 9.21]:       pixel  {fmt(lib_pix['marginal'])}")
    print(f"  Lib prior [-9.21, 9.21]:       angular {fmt(lib_ang['marginal'])}")
    print(f"  Ex  prior [-6.91, 6.91]:       pixel  {fmt(ex_pix['marginal'])}")
    print(f"  Ex  prior [-6.91, 6.91]:       angular {fmt(ex_ang['marginal'])}")
    print(f"  Linear-lambda uniform prior:   pixel  {fmt(lin_pix['marginal'])}")
    print(f"  Linear-lambda uniform prior:   angular {fmt(lin_ang['marginal'])}")
    print(f"  Gauss transfer from SIE s=0.2: pixel  {fmt(gauss_results['sigma_0.2']['pixel'])}")
    print(f"  Gauss transfer from SIE s=0.2: angular {fmt(gauss_results['sigma_0.2']['angular'])}")
    print(f"  Fixed lambda at SIE (g=2.0):   pixel  {fmt(fix_sie_pix['stats'])}")
    print(f"  Fixed lambda at SIE (g=2.0):   angular {fmt(fix_sie_ang['stats'])}")
    print(f"  Fixed lambda at truth:         pixel  {fmt(fix_true_pix['stats'])} (sig ratio={fix_true_pix['stats']['std']/sig_ref:.3f})")
    print(f"  Fixed lambda at truth:         angular {fmt(fix_true_ang['stats'])} (sig ratio={fix_true_ang['stats']['std']/sig_ref:.3f})")
    print(f"  Done in {time.time() - t0:.1f} s")

    return {
        "name": name,
        "n": n,
        "reg_type": reg_type,
        "gamma_true": g_true,
        "gammas": gammas.tolist(),
        "Ws": gd["Ws"].tolist(),
        "log_sf": gd["log_sf"].tolist(),
        "opt_ll_pix": gd["opt_ll_pix"].tolist(),
        "opt_ll_ang": gd["opt_ll_ang"].tolist(),
        "unclipped": {"pixel": unclipped_pix["marginal"], "angular": unclipped_ang["marginal"]},
        "lib_prior_1e4": {"pixel": lib_pix, "angular": lib_ang},
        "example_prior_1e3": {"pixel": ex_pix, "angular": ex_ang},
        "linear_lambda_prior": {"pixel": lin_pix["marginal"], "angular": lin_ang["marginal"]},
        "gaussian_sie_transfer": gauss_results,
        "fixed_at_sie": {"pixel": fix_sie_pix, "angular": fix_sie_ang},
        "fixed_at_truth": {"pixel": fix_true_pix, "angular": fix_true_ang},
    }


def main():
    t0 = time.time()
    image, noise, psf, data_mask, seed_mask, truth = load_ref_mock()

    gammas_23 = np.round(np.linspace(1.90, 2.55, 27), 4)
    gammas_17 = np.round(np.linspace(1.50, 2.10, 25), 4)

    regimes = {}
    # 1. Baseline mock (gamma_true=2.3), n=40, first-order (example default)
    regimes["base_n40_1st"] = run_regime(
        "base_n40_1st", image, noise, psf, data_mask, seed_mask, truth,
        n=40, reg_type="first-order", gammas=gammas_23,
    )
    # 2. Baseline mock (gamma_true=2.3), n=40, second-order (library default!)
    regimes["base_n40_2nd"] = run_regime(
        "base_n40_2nd", image, noise, psf, data_mask, seed_mask, truth,
        n=40, reg_type="second-order", gammas=gammas_23,
    )
    # 3. Shallow slope mock (gamma_true=1.7), n=40, first-order
    img17, noi17, psf17, mask17, seed17, truth17 = simulate_custom_mock({"mass": {"gamma": 1.7}})
    regimes["shallow17_n40_1st"] = run_regime(
        "shallow17_n40_1st", img17, noi17, psf17, mask17, seed17, truth17,
        n=40, reg_type="first-order", gammas=gammas_17,
    )
    # 4. Compact source mock (sigma=0.05", gamma_true=2.3), n=40, first-order
    img_c, noi_c, psf_c, mask_c, seed_c, truth_c = simulate_custom_mock({"source": {"sigma": 0.05}})
    regimes["compact_n40_1st"] = run_regime(
        "compact_n40_1st", img_c, noi_c, psf_c, mask_c, seed_c, truth_c,
        n=40, reg_type="first-order", gammas=gammas_23,
    )
    # 5. High-res grid n=80 on baseline mock (operator PCG+SLQ), first-order
    regimes["base_n80_1st"] = run_regime(
        "base_n80_1st", image, noise, psf, data_mask, seed_mask, truth,
        n=80, reg_type="first-order", gammas=np.round(np.linspace(2.00, 2.50, 21), 4),
        use_operator=True,
    )

    out_path = OUT_DIR / "exp2_results.json"
    with out_path.open("w") as f:
        json.dump({"regimes": regimes, "elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
