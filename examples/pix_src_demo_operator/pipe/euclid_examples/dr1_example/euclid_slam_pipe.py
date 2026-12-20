"""SLaM-style pipeline for Euclid DR1 VIS cutouts.

DR1 positions constrain Init-Mass, Pix-Src-1 and Refine-Mass by default.
Only --no-dr1-positions uses the automatic position solvers described below.

Stages:

  Init-Mass   : SIE + shear, shared-center 2-MGE lens light and MGE source
                with linear NNLS amplitudes. Exports the lens-light model and
                the lensed source-arc reconstruction used as adapt image.
  Arc-Mask    : Subtract the Init-Mass lens light and build a safeguarded arc
                mask from the residual. Solves the initial image positions.
  Pix-Src-1   : Brightness-adaptive MixCDF pixelized source on the arc mask,
                sampling SIE + shear (priors transferred from Init-Mass) and a
                constant regularization strength. Uses the Init-Mass arc
                reconstruction as adapt image.
  Pix-Src-2   : Fixed Pix-Src-1 SIE + shear. Samples log_lambda_reg and the
                brightness-adaptive regularization strength rho, using the
                lensed source model from Pix-Src-1 as adapt image.
  Lens-Light  : Fixed Pix-Src-1 mass and Pix-Src-2 source hyperparameters on
                the full circular data region. Fits double-Sersic lens light
                jointly with source pixels and lens-light linear amplitudes.
                Reuses the Pix-Src-1 lensed source model as adapt image.
  Refine-Mass : Core-noise rescaling from the Lens-Light residual and image
                positions solved from Pix-Src-1. Samples EPL + shear on the
                full circular region with the arc mask and the Pix-Src-1
                adapt image; log_lambda_reg and rho are fixed to the Pix-Src-2
                posterior medians.
  Mass-Control / Perturber-Search: matched refits from Refine-Mass,
                without / with one Pseudo-Jaffe subhalo in the arc bounding box.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from typing import Any
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import current_process, get_context
from pathlib import Path

if current_process().name.startswith("SpawnPoolWorker-"):
    os.environ["JAX_PLATFORMS"] = "cpu"

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CASKADE_BACKEND", "jax")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Rectangle

import jax

jax.config.update("jax_default_matmul_precision", "float32")

import jax.numpy as jnp
import numpy as np
from astropy.io import fits  # type: ignore[import-untyped]
from nautilus import Sampler  # type: ignore[import-untyped]
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]

from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU, StagePosterior
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds
from TinyLensGpu.ObservationModel import PixelizedImageProbModel, PointSourceProbModel
from TinyLensGpu.ObservationModel.LensImage.parametric_image_model import ImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    EPL as _EPL,
    PhysicalModel,
    PixelizedSourceModel as _PixelizedSourceModel,
    PseudoJaffeSubhalo,
    SIE as _SIE,
    SersicEllipse as _SersicEllipse,
    Shear as _Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import GaussianEllipse as _GaussianEllipse
from TinyLensGpu.example_support import (
    SamplingConfig,
    StageStorageConfig,
    draw_image_panel,
    load_stage,
    matches_pixelized_objective,
    pixelized_objective_provenance,
    require_valid_reconstruction,
    resolve_source_interpolation,
    resolve_stage_source_interpolation,
    run_sampling,
    save_stage,
    stage_from_payload,
)
from TinyLensGpu.example_support.adaptation import array_fingerprint, artifact_fingerprint
from TinyLensGpu.utils import (
    build_lensed_arc_mask, build_position_guided_annular_mask, generate_radial_basis_knots,
)
from TinyLensGpu.utils.lensing import MixtureCDFConfig
from TinyLensGpu.utils.misc import weighted_quantile
from TinyLensGpu.visualizer import overlay_critical_and_caustics, plot_model_results

import caskade as ck

if __package__:
    from .dr1_data import load_lens_data, load_positions, plot_positions  # type: ignore[import-not-found]
else:
    from dr1_data import load_lens_data, load_positions, plot_positions


# Caskade profile constructors accept ParamU objects as well as scalar values.
EPL: Callable[..., _EPL] = _EPL
SIE: Callable[..., _SIE] = _SIE
Shear: Callable[..., _Shear] = _Shear
SersicEllipse: Callable[..., _SersicEllipse] = _SersicEllipse
GaussianEllipse: Callable[..., _GaussianEllipse] = _GaussianEllipse
PixelizedSourceModel: Callable[..., _PixelizedSourceModel] = _PixelizedSourceModel

ROOT = Path(__file__).resolve().parent
STAGE_ORDER = ("init-mass", "arc-mask", "pix-src-1", "pix-src-2", "lens-light",
               "refine-mass", "mass-control", "perturber-search")
STAGE_TAGS = tuple(s.replace("-", "_") for s in STAGE_ORDER if s != "arc-mask")
POSITION_NAMES = ("center_x_subhalo", "center_y_subhalo")
C_LOG_LAMBDA_BOUNDS = (float(np.log(1e-3)), float(np.log(1e4)))
ADAPTIVE_RHO_BOUNDS = (0.0, 20.0)
MIXCDF_CONFIG = MixtureCDFConfig(power=1.0, mixing_fraction=0.85, weighting="brightness")


# The first solver is the default for each backend.
PIXEL_SOLVERS = {"dense": ("cholesky", "nnls"), "operator": ("pcg", "pnpg", "schur_apg")}


@dataclass(frozen=True)
class PipeConfig:
    dpix: float = 0.1
    nsub: int = 4
    nsub_pix: int = 4
    nsrc: int = 30
    n_gaussians_lens: int = 20
    n_gaussians_src: int = 20
    r_out: float = 3.5
    pixel_regularization_type: str = "first-order"
    source_interpolation: str = "bilinear"
    replot: bool = False
    source_zoom: str = "auto"
    source_zoom_box: tuple[float, float, float, float] | None = None
    source_zoom_quantile: float = 0.995
    source_zoom_min_span: float = 0.3
    backend: str = "dense"
    pixel_solver_type: str | None = None
    pixel_preconditioner_type: str = "gmg"
    pixel_block_size: int = 10
    evidence_logdet: str = "block"
    evidence_block_size: int = 10
    vectorized_chunk_size: int = 4
    dr1_positions: dict | None = None
    annular_settings: dict[str, float] | None = field(default_factory=dict)
    pos_thr_pix1: float = 0.25
    pos_thr_refine: float = 0.25
    epl_gamma_range: tuple[float, float] = (1.3, 2.8)
    free_n2: bool = False
    n_live_init: int = 300
    n_eff_init: int = 1500
    n_live_pix1: int = 300
    n_eff_pix1: int = 600
    n_live_pix2: int = 300
    n_eff_pix2: int = 800
    n_live_lens: int = 300
    n_eff_lens: int = 800
    n_live_refine: int = 300
    n_eff_refine: int = 800
    n_live_mass_control: int = 500
    n_eff_mass_control: int = 1500
    n_live_perturber_search: int = 1000
    n_eff_perturber_search: int = 1500
    b_sub_max: float = 0.3
    comparison_gamma_prior: str = "wide"

    @property
    def solver(self) -> str:
        return self.pixel_solver_type or PIXEL_SOLVERS[self.backend][0]

    def __post_init__(self):
        if self.comparison_gamma_prior not in ("wide", "refined"):
            raise ValueError("Comparison gamma prior must be wide or refined")
        if self.source_zoom not in ("auto", "full"):
            raise ValueError("source_zoom must be 'auto' or 'full'")
        if self.source_zoom_box is not None:
            box = tuple(float(v) for v in self.source_zoom_box)
            if (len(box) != 4 or not all(np.isfinite(box))
                    or box[0] >= box[1] or box[2] >= box[3]):
                raise ValueError("source_zoom_box must be finite (xmin, xmax, ymin, ymax) with min < max")
            if self.source_zoom == "full":
                raise ValueError("source_zoom_box cannot be combined with source_zoom='full'")
        if not np.isfinite(self.source_zoom_quantile) or not 0.0 < self.source_zoom_quantile < 1.0:
            raise ValueError("source_zoom_quantile must be in (0, 1)")
        if not np.isfinite(self.source_zoom_min_span) or self.source_zoom_min_span <= 0.0:
            raise ValueError("source_zoom_min_span must be finite and positive")
        if not np.isfinite(self.b_sub_max) or self.b_sub_max <= 0:
            raise ValueError("--b-sub-max must be finite and positive")
        if min(self.n_live_mass_control, self.n_eff_mass_control,
               self.n_live_perturber_search, self.n_eff_perturber_search) < 1:
            raise ValueError("Comparison sampling budgets must be positive")
        if self.backend not in PIXEL_SOLVERS:
            raise ValueError(f"Unknown pixel backend: {self.backend}")
        if self.solver not in PIXEL_SOLVERS[self.backend]:
            raise ValueError(f"--backend {self.backend} requires --pixel-solver in {PIXEL_SOLVERS[self.backend]}")


# ------------------------------------------------------------------ #
# General helpers
# ------------------------------------------------------------------ #
def _storage(out_dir: Path, source_interpolation: str | None = None) -> StageStorageConfig:
    return StageStorageConfig(
        output_dir=out_dir,
        include_schema=True,
        source_interpolation=source_interpolation,
    )


def _sampling_config(n_live, n_eff, cfg, *, vectorized, chunk_size=None):
    if chunk_size is None:
        chunk_size = cfg.vectorized_chunk_size if vectorized else None
    return SamplingConfig(
        n_live=n_live,
        n_eff=n_eff,
        vectorized=vectorized,
        n_batch=200 if vectorized else None,
        vectorized_chunk_size=chunk_size,
        stabilize_weights=True,
    )


def build_pixelized_likelihood(
    cfg: PipeConfig, *, image_data, noise_map, psf_kernel, phys_model, mask,
    arc_mask, adapt_image, position_likelihood=None,
) -> PixelizedImageProbModel | PixelizedImageProbModelOperator:
    if cfg.backend == "dense":
        model: Callable[..., PixelizedImageProbModel | PixelizedImageProbModelOperator] = PixelizedImageProbModel
    else:
        model = partial(
            PixelizedImageProbModelOperator,
            preconditioner_type=cfg.pixel_preconditioner_type,
            block_size=cfg.pixel_block_size,
            evidence_logdet=cfg.evidence_logdet,
            evidence_block_size=cfg.evidence_block_size,
        )
    return model(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=cfg.dpix, nsub=cfg.nsub_pix, phys_model=phys_model, mask=mask,
        arc_mask=arc_mask, adapt_image=adapt_image,
        position_likelihood=position_likelihood, solver_type=cfg.solver,
    )


def _pixelized_objective(likelihood, n_live, n_eff, cfg, *, upstream=None):
    return pixelized_objective_provenance(
        likelihood,
        sampling=_sampling_config(n_live, n_eff, cfg, vectorized=True),
        upstream={**(upstream or {}), "backend": cfg.backend,
                  "position_mode": artifact_fingerprint(cfg.dr1_positions or {"mode": "auto"})},
    )


def _run_sampler(
    likelihood,
    n_live: int,
    n_eff: int,
    tag: str,
    cfg: PipeConfig,
    *,
    vectorized: bool = True,
    chunk_size: int | None = None,
    prior_wrapper=None,
) -> tuple[StagePosterior, dict[str, float]]:
    t0 = time.time()
    scfg = _sampling_config(
        n_live, n_eff, cfg, vectorized=vectorized, chunk_size=chunk_size,
    )
    max_likelihood_values: dict[str, float] = {}

    def _capture_max_likelihood(sampler, stage_obj: StagePosterior) -> None:
        pts, _log_w, log_l = sampler.posterior()
        pts = np.asarray(pts, dtype=np.float64)
        log_l = np.asarray(log_l, dtype=np.float64)
        finite = np.isfinite(log_l)
        if np.any(finite):
            best_idx = int(np.argmax(np.where(finite, log_l, -np.inf)))
            for i, name in enumerate(stage_obj.param_names):
                max_likelihood_values[name] = float(pts[best_idx, i])
        else:
            raise RuntimeError(f"{tag}: no finite sampled likelihood")

    with get_context("spawn").Pool(8) as cpu_pool:
        def factory(prior, loglike, **kwargs):
            if prior_wrapper is not None:
                names = [p.name for p in likelihood.get_dynamic_params()]
                prior = prior_wrapper(prior, names)
            return Sampler(prior, loglike, pool=(None, cpu_pool), **kwargs)

        stage = run_sampling(
            likelihood, scfg, tag=tag,
            sampler_factory=factory,
            after_sample=_capture_max_likelihood,
        )
    print(f"[{tag}] Sampling finished in {time.time() - t0:.2f} s")
    return stage, (max_likelihood_values or stage.medians())


def _print_summary(tag: str, stage: StagePosterior) -> None:
    print(f"\n[{tag}] Posterior summary (weighted 16 / 50 / 84 percentiles):")
    q = np.array([0.16, 0.5, 0.84])
    for i, name in enumerate(stage.param_names):
        q16, q50, q84 = weighted_quantile(np.asarray(stage.samples[:, i]), stage.weights, q)
        print(f"    {name:24s} = {float(q50):+.4f} ({float(q16 - q50):+.4f}, {float(q84 - q50):+.4f})")


def _prior_edge_diagnostics(stage: StagePosterior, tag: str, edge_sigma: float = 3.0, *, exclude=()) -> dict:
    specs = stage.prior_specs
    if not specs:
        return {}
    report = {}
    print(f"\n[{tag}] Prior-edge check (flag if < {edge_sigma:g} posterior sigma from bound):")
    for spec in specs:
        if isinstance(spec, dict):
            raise TypeError('Expected normalized StagePosterior prior specs')
        if spec.name in exclude:
            continue
        bounds = spec.limits
        if bounds is None and spec.prior_type == "uniform":
            bounds = (spec.settings[0], spec.settings[1])
        if bounds is None:
            continue
        lo, hi = float(bounds[0]), float(bounds[1])
        col = stage.param_names.index(spec.name)
        vals = np.asarray(stage.samples[:, col], dtype=np.float64)
        q16, q50, q84 = (
            float(v) for v in weighted_quantile(vals, stage.weights, np.array([0.16, 0.5, 0.84]))
        )
        sigma_post = 0.5 * (q84 - q16)
        n_sigma = min(q50 - lo, hi - q50) / sigma_post if sigma_post > 0 else float("inf")
        flagged = bool(n_sigma < edge_sigma)
        print(
            f"    {spec.name:20s} bounds=[{lo:+.3f}, {hi:+.3f}] "
            f"med={q50:+.4f} +/- {sigma_post:.4f} "
            f"dist={n_sigma:5.2f} sigma{'  <-- PRIOR EDGE' if flagged else ''}"
        )
        report[spec.name] = {
            "lo": lo, "hi": hi, "q16": q16, "q50": q50, "q84": q84,
            "n_sigma_to_edge": float(n_sigma), "flagged": flagged,
        }
    return report


# ------------------------------------------------------------------ #
# Geometry and core-noise helpers
# ------------------------------------------------------------------ #
def coordinate_grids(image_shape, dpix, center_xy=(0.0, 0.0)):
    ny, nx = image_shape
    cx, cy = float(center_xy[0]), float(center_xy[1])
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dpix - cy
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dpix - cx
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return xx, yy, np.hypot(xx, yy)


def make_circular_mask(image_shape, dpix, radius_arcsec):
    """Exclude pixels outside the aperture centered on the image origin."""
    _, _, rr = coordinate_grids(image_shape, dpix)
    return rr > radius_arcsec


def build_core_rescaled_noise_map(
    image_data, noise_map, model_lens, model_source, center_xy, dpix, r_core, *,
    exclude_mask=None, chi2_trigger=1.5, max_sigma_trigger=3.5, f_sys_max=0.20,
    k_cap=1.5, taper_start_frac=0.7, qa_warn_f_sys=0.08,
):
    image_data = np.asarray(image_data, dtype=np.float64)
    noise_map = np.asarray(noise_map, dtype=np.float64)
    model_lens = np.asarray(model_lens, dtype=np.float64)
    model_source = np.asarray(model_source, dtype=np.float64)

    _, _, rr = coordinate_grids(image_data.shape, dpix, center_xy=center_xy)
    core = rr < float(r_core)
    if exclude_mask is not None:
        core = core & (~np.asarray(exclude_mask, dtype=bool))

    res = image_data - model_lens - model_source
    if not np.any(core):
        return noise_map.copy(), {
            "triggered": False, "f_sys": 0.0, "r_core": float(r_core), "n_core": 0,
            "n_outlier_capped": 0, "chi2_core_before": 0.0, "chi2_core_after": 0.0,
            "max_z_before": 0.0, "max_z_after": 0.0, "qa_core_warning": False,
        }

    z0 = np.abs(res[core]) / noise_map[core]
    chi2_before = float(np.mean(z0 ** 2))
    max_z_before = float(np.max(z0))
    if chi2_before <= chi2_trigger and max_z_before <= max_sigma_trigger:
        return noise_map.copy(), {
            "triggered": False, "f_sys": 0.0, "r_core": float(r_core),
            "n_core": int(core.sum()), "n_outlier_capped": 0,
            "chi2_core_before": chi2_before, "chi2_core_after": chi2_before,
            "max_z_before": max_z_before, "max_z_after": max_z_before,
            "qa_core_warning": False,
        }

    r_flat = float(taper_start_frac) * float(r_core)
    t = np.clip((rr - r_flat) / max(float(r_core) - r_flat, 1.0e-6), 0.0, 1.0)
    w = 0.5 * (1.0 + np.cos(np.pi * t))
    w = np.where(core, w, 0.0)

    lens_pos = np.maximum(model_lens, 0.0)
    r_c = res[core]
    s0_c = noise_map[core]
    lw_c = (w * lens_pos)[core]
    if np.any(lw_c > 0.0):
        def neg_log_like(f):
            var = s0_c ** 2 + (f * lw_c) ** 2
            return 0.5 * float(np.sum((r_c ** 2) / var + np.log(var)))

        opt = minimize_scalar(neg_log_like, bounds=(0.0, float(f_sys_max)), method="bounded")
        f_sys = float(getattr(opt, "x", 0.0))
    else:
        f_sys = 0.0

    noise_new = np.sqrt(noise_map ** 2 + (f_sys * w * lens_pos) ** 2)
    outlier = core & (np.abs(res) > float(k_cap) * noise_new)
    noise_new = np.where(outlier, np.abs(res) / float(k_cap), noise_new)

    z_after = np.abs(res[core]) / noise_new[core]
    info = {
        "triggered": True, "f_sys": f_sys, "r_core": float(r_core),
        "n_core": int(core.sum()), "n_outlier_capped": int(outlier.sum()),
        "chi2_core_before": chi2_before, "chi2_core_after": float(np.mean(z_after ** 2)),
        "max_z_before": max_z_before, "max_z_after": float(np.max(z_after)),
        "qa_core_warning": bool(f_sys >= qa_warn_f_sys),
    }
    return noise_new, info


def _plot_core_noise_check(
    image_data, noise_old, noise_new, model_lens, model_source,
    center_xy, r_core, dpix, info, save_path: Path,
):
    ny, nx = image_data.shape
    ext = [-nx * dpix / 2.0, nx * dpix / 2.0, -ny * dpix / 2.0, ny * dpix / 2.0]
    res = image_data - model_lens - model_source
    z_before = res / noise_old
    z_after = res / noise_new
    ratio = noise_new / noise_old
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    draw_image_panel(
        axes[0], z_before, extent=ext,
        title=f"Core norm res BEFORE\nchi2_core={info['chi2_core_before']:.2f}",
        cmap="RdBu_r", vmin=-5, vmax=5,
    )
    draw_image_panel(
        axes[1], z_after, extent=ext,
        title=f"Core norm res AFTER\nchi2_core={info['chi2_core_after']:.2f}",
        cmap="RdBu_r", vmin=-5, vmax=5,
    )
    draw_image_panel(
        axes[2], ratio, extent=ext,
        title=f"noise_new / noise_old\nf_sys={info['f_sys']:.4f}, cap={info['n_outlier_capped']}",
        cmap="magma", vmin=1.0, vmax=max(1.2, float(np.max(ratio))),
    )
    cx, cy = center_xy
    zoom = max(3.0 * r_core, 0.8)
    for ax in axes:
        ax.add_patch(Circle((cx, cy), r_core, fill=False, edgecolor="lime", lw=1.4))
        ax.set_xlim(cx - zoom, cx + zoom)
        ax.set_ylim(cy - zoom, cy + zoom)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage-refine-mass] Core noise diagnostic saved to {save_path}")


# ------------------------------------------------------------------ #
# Data loading
# ------------------------------------------------------------------ #
def position_diagnostic(out_dir, tag, image, cfg, params, constraint):
    # Rebuild the fixed mass so plots can also be regenerated from checkpoints.
    mass_params = dict(theta_E=params['theta_E'], e1=params['e1_mass'], e2=params['e2_mass'],
                       center_x=params['center_x_mass'], center_y=params['center_y_mass'])
    if tag == 'refine_mass':
        host = EPL(gamma=params['gamma'], **mass_params)
        statistic = 'posterior medians'
    else:
        host = SIE(**mass_params)
        statistic = 'maximum likelihood'
    shear = Shear(gamma1=params['gamma1'], gamma2=params['gamma2'])
    mass = PhysicalModel(lens_mass=[host, shear], source_light=[], lens_light=[])
    mode = 'DR1' if cfg.dr1_positions is not None else 'automatic'
    plot_positions(out_dir / f'stage_{tag}_positions.png', image, cfg.dpix, constraint,
                   mass, f'{tag} ({statistic}) — {mode} positions')


# ------------------------------------------------------------------ #
# Shared model builders and position solver
# ------------------------------------------------------------------ #
def _fixed_mass_center(x: float, y: float):
    cx = ParamU("center_x_mass", float(x))
    cy = ParamU("center_y_mass", float(y))
    cx.to_static()
    cy.to_static()
    return cx, cy


def _fixed_sie_mass(medians: dict[str, float]):
    cx, cy = _fixed_mass_center(medians["center_x_mass"], medians["center_y_mass"])
    sie = SIE(
        theta_E=ParamU("theta_E", float(medians["theta_E"])),
        e1=ParamU("e1_mass", float(medians["e1_mass"])),
        e2=ParamU("e2_mass", float(medians["e2_mass"])),
        center_x=cx, center_y=cy,
    )
    for p in (sie.theta_E, sie.e1, sie.e2):
        p.to_static()
    shear = Shear(
        gamma1=ParamU("gamma1", float(medians["gamma1"])),
        gamma2=ParamU("gamma2", float(medians["gamma2"])),
    )
    shear.gamma1.to_static()
    shear.gamma2.to_static()
    return sie, shear


def _build_double_sersic_dynamic(center_xy, *, free_n2: bool = False) -> list[ck.Module]:
    cx0, cy0 = float(center_xy[0]), float(center_xy[1])
    cx = ParamU(
        "center_x_lens", cx0, prior_type="gaussian", prior_settings=[cx0, 0.1],
        limits=[cx0 - 0.5, cx0 + 0.5],
    )
    cy = ParamU(
        "center_y_lens", cy0, prior_type="gaussian", prior_settings=[cy0, 0.1],
        limits=[cy0 - 0.5, cy0 + 0.5],
    )
    cx.to_dynamic()
    cy.to_dynamic()

    r1 = ParamU("R_sersic_1", 1.2, prior_type="uniform", prior_settings=[0.1, 8.0], limits=[0.05, 10.0])
    e1_1 = ParamU("e1_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    e2_1 = ParamU("e2_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    n1 = ParamU("n_sersic_1", 1.0)
    ie1 = ParamU("Ie_lens_1", 1.0)
    for p in (r1, e1_1, e2_1):
        p.to_dynamic()
    n1.to_static(1.0)
    ie1.to_static(1.0)

    r2 = ParamU("R_sersic_2", 0.5, prior_type="uniform", prior_settings=[0.05, 5.0], limits=[0.03, 8.0])
    e1_2 = ParamU("e1_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    e2_2 = ParamU("e2_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.8, 0.8])
    if free_n2:
        n2 = ParamU("n_sersic_2", 4.0, prior_type="uniform", prior_settings=[0.5, 5.0], limits=[0.5, 5.0])
        n2.to_dynamic()
    else:
        n2 = ParamU("n_sersic_2", 4.0)
        n2.to_static(4.0)
    ie2 = ParamU("Ie_lens_2", 1.0)
    for p in (r2, e1_2, e2_2):
        p.to_dynamic()
    ie2.to_static(1.0)

    s1 = SersicEllipse(R_sersic=r1, n_sersic=n1, e1=e1_1, e2=e2_1, center_x=cx, center_y=cy, Ie=ie1)
    s2 = SersicEllipse(R_sersic=r2, n_sersic=n2, e1=e1_2, e2=e2_2, center_x=cx, center_y=cy, Ie=ie2)
    return [s1, s2]


def _build_double_sersic_fixed(params: dict[str, float]) -> list[ck.Module]:
    cx = ParamU("center_x_lens", float(params["center_x_lens"]))
    cy = ParamU("center_y_lens", float(params["center_y_lens"]))
    cx.to_static()
    cy.to_static()

    r1 = ParamU("R_sersic_1", float(params["R_sersic_1"]))
    n1 = ParamU("n_sersic_1", float(params.get("n_sersic_1", 1.0)))
    e1_1 = ParamU("e1_lens_1", float(params["e1_lens_1"]))
    e2_1 = ParamU("e2_lens_1", float(params["e2_lens_1"]))
    ie1 = ParamU("Ie_lens_1", 1.0)

    r2 = ParamU("R_sersic_2", float(params["R_sersic_2"]))
    n2 = ParamU("n_sersic_2", float(params.get("n_sersic_2", 4.0)))
    e1_2 = ParamU("e1_lens_2", float(params["e1_lens_2"]))
    e2_2 = ParamU("e2_lens_2", float(params["e2_lens_2"]))
    ie2 = ParamU("Ie_lens_2", 1.0)
    for p in (r1, n1, e1_1, e2_1, ie1, r2, n2, e1_2, e2_2, ie2):
        p.to_static()
    s1 = SersicEllipse(R_sersic=r1, n_sersic=n1, e1=e1_1, e2=e2_1, center_x=cx, center_y=cy, Ie=ie1)
    s2 = SersicEllipse(R_sersic=r2, n_sersic=n2, e1=e1_2, e2=e2_2, center_x=cx, center_y=cy, Ie=ie2)
    return [s1, s2]


def _solve_position_likelihood(mass_medians, source_xy, *, threshold_arcsec, min_log_like=-1.0e10, tag="pos-like"):
    mass = PhysicalModel(lens_mass=[*_fixed_sie_mass(mass_medians)], source_light=[], lens_light=[])
    solver = PointSourceProbModel(
        phys_model=mass,
        observed_positions=[[0.0, 0.0]],
        position_sigma=[0.01],
        source_x=float(source_xy[0]),
        source_y=float(source_xy[1]),
        source_position_fixed=True,
        solver="optimization",
        solver_config={
            "initial_range": 4.0, "n_x": 400, "n_y": 400, "k_keep": 30,
            "num_iters": 20, "tolerance": 5.0e-4, "cluster_tol": 0.08,
        },
    )
    img_positions, _ = solver.solve_image_positions()
    img_positions = np.asarray(img_positions, dtype=np.float64)
    if img_positions.ndim != 2 or img_positions.shape[1] != 2 or img_positions.shape[0] < 2:
        raise RuntimeError(
            f"[{tag}] Lens-equation solver returned fewer than 2 image positions "
            f"(shape={img_positions.shape})."
        )
    print(f"[{tag}] Solved {img_positions.shape[0]} image positions (thr={threshold_arcsec:.2f}\"):")
    for p in img_positions:
        print(f"    ({p[0]:+.4f}, {p[1]:+.4f})")
    return {
        "positions": img_positions.tolist(),
        "threshold_arcsec": float(threshold_arcsec),
        "min_log_like": float(min_log_like),
    }


def _source_peak_xy(result, n: int):
    pixels = np.asarray(result.source_pixels, dtype=np.float64).reshape(n, n)
    grid = getattr(result, "source_grid", None)
    if grid is not None and getattr(grid, "x_axis", None) is not None:
        x_axis = np.asarray(grid.x_axis, dtype=np.float64)
        y_axis = np.asarray(grid.y_axis, dtype=np.float64)
    else:
        xmin, xmax, ymin, ymax = (float(v) for v in result.source_bbox)
        x_axis = np.linspace(xmin, xmax, n)
        y_axis = np.linspace(ymin, ymax, n)
    iy, ix = np.unravel_index(int(np.argmax(pixels)), pixels.shape)
    return float(x_axis[ix]), float(y_axis[iy])


# ------------------------------------------------------------------ #
# Stage Init-Mass
# ------------------------------------------------------------------ #
def build_init_mass_likelihood(image_data, noise_map, psf_kernel, mask, cfg: PipeConfig):
    sie = SIE(
        theta_E=ParamU("theta_E", 1.0, prior_type="uniform", prior_settings=[0.3, 3.5], limits=[0.1, 5.0]),
        e1=ParamU("e1_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-0.9, 0.9]),
        e2=ParamU("e2_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-0.9, 0.9]),
        center_x=ParamU("center_x_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0]),
        center_y=ParamU("center_y_mass", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=ParamU("gamma1", 0.0, prior_type="uniform", prior_settings=[-0.2, 0.2], limits=[-0.5, 0.5]),
        gamma2=ParamU("gamma2", 0.0, prior_type="uniform", prior_settings=[-0.2, 0.2], limits=[-0.5, 0.5]),
    )
    for p in (sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y, shear.gamma1, shear.gamma2):
        p.to_dynamic()

    cx_s = ParamU("center_x_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.5], limits=[-3.0, 3.0])
    cy_s = ParamU("center_y_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.5], limits=[-3.0, 3.0])
    e1_s = ParamU("e1_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e2_s = ParamU("e2_src", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    for p in (cx_s, cy_s, e1_s, e2_s):
        p.to_dynamic()

    sigma_min_src = max(0.2 * cfg.dpix, 0.02)
    sigma_list_src = generate_radial_basis_knots(
        dpix=cfg.dpix, n_sigmas=cfg.n_gaussians_src,
        log_rmin=np.log10(sigma_min_src), log_rmax=np.log10(1.0), mode="mge",
    )
    source_gaussians = []
    for i, sigma in enumerate(sigma_list_src):
        g = GaussianEllipse(
            sigma=ParamU(f"sigma_src_{i}", float(sigma)),
            center_x=cx_s, center_y=cy_s, e1=e1_s, e2=e2_s,
            flux=ParamU(f"flux_src_{i}", 1.0),
        )
        g.sigma.to_static(float(sigma))
        g.flux.to_static(1.0)
        source_gaussians.append(g)

    cx_l = ParamU("center_x_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0])
    cy_l = ParamU("center_y_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.15], limits=[-1.0, 1.0])
    cx_l.to_dynamic()
    cy_l.to_dynamic()
    e1_l1 = ParamU("e1_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e2_l1 = ParamU("e2_lens_1", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e1_l2 = ParamU("e1_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    e2_l2 = ParamU("e2_lens_2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.3], limits=[-0.9, 0.9])
    for p in (e1_l1, e2_l1, e1_l2, e2_l2):
        p.to_dynamic()

    sigma_min_lens = max(0.25 * cfg.dpix, 0.02)
    sigma_list_lens = generate_radial_basis_knots(
        dpix=cfg.dpix, n_sigmas=cfg.n_gaussians_lens,
        log_rmin=np.log10(sigma_min_lens), log_rmax=np.log10(cfg.r_out), mode="mge",
    )
    lens_gaussians = []
    for gid, (e1_l, e2_l) in ((1, (e1_l1, e2_l1)), (2, (e1_l2, e2_l2))):
        for i, sigma in enumerate(sigma_list_lens):
            g = GaussianEllipse(
                sigma=ParamU(f"sigma_lens_{gid}_{i}", float(sigma)),
                center_x=cx_l, center_y=cy_l, e1=e1_l, e2=e2_l,
                flux=ParamU(f"flux_lens_{gid}_{i}", 1.0),
            )
            g.sigma.to_static(float(sigma))
            g.flux.to_static(1.0)
            lens_gaussians.append(g)

    phys = PhysicalModel(
        lens_mass=[sie, shear], source_light=source_gaussians, lens_light=lens_gaussians,
    )
    return ImageProbModel(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=cfg.dpix, nsub=cfg.nsub, phys_model=phys, use_linear=True,
        solver_type="nnls", mask=mask, position_likelihood=cfg.dr1_positions,
    )


def run_init_mass(image_data, noise_map, psf_kernel, fit_mask, out_dir, cfg, *, skip_done=False):
    print("\n" + "=" * 66)
    print(" Stage Init-Mass : SIE + shear + shared-center 2-MGE lens + MGE source")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_init_mass.pkl"
    objective = artifact_fingerprint(dict(
        image=image_data, noise=noise_map, psf_kernel=psf_kernel, mask=fit_mask, r_out=cfg.r_out,
        dpix=cfg.dpix, nsub=cfg.nsub, n_gaussians_lens=cfg.n_gaussians_lens,
        n_gaussians_src=cfg.n_gaussians_src,
        n_live=cfg.n_live_init, n_eff=cfg.n_eff_init, dr1_positions=cfg.dr1_positions,
    ))
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "init_mass")
        extra = payload["extra"]
        if extra.get("objective") == objective:
            print("[stage-init-mass] Loaded cached checkpoint.")
            return (
                stage_from_payload(payload),
                extra["medians"],
                extra["max_likelihood_values"] if "max_likelihood_values" in extra else extra["map_values"],
                np.asarray(extra["lens_light_model"], dtype=np.float64),
                np.asarray(extra["source_light_model"], dtype=np.float64),
            )

    _require_sampling_allowed(cfg, "init_mass")
    likelihood = build_init_mass_likelihood(
        image_data, noise_map, psf_kernel, fit_mask, cfg,
    )
    stage, max_likelihood_values = _run_sampler(
        likelihood, cfg.n_live_init, cfg.n_eff_init, "stage-init-mass", cfg,
        chunk_size=200,
    )
    _print_summary("stage-init-mass", stage)
    medians = stage.medians()
    q_max_likelihood = [max_likelihood_values[n] for n in stage.param_names]

    likelihood.set_values(q_max_likelihood)
    fwd = likelihood.forward_model(
        use_linear=True, return_intensity=True, ret_each_plane=True,
        image_map=likelihood.image_data, noise_map=likelihood.noise_map,
    )
    source_light_model = np.asarray(fwd[0], dtype=np.float64)
    lens_light_model = np.asarray(fwd[1], dtype=np.float64)

    save_stage(
        storage, "init_mass", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            max_likelihood_values=max_likelihood_values,
            objective=objective,
            position_likelihood=cfg.dr1_positions,
            lens_light_model=lens_light_model,
            source_light_model=source_light_model,
        ),
    )
    try:
        plot_model_results(
            likelihood, jnp.asarray(q_max_likelihood),
            save_path=str(out_dir / "stage_init_mass_model.png"),
            title="Stage Init-Mass : SIE + 2-MGE lens + MGE source (maximum likelihood)",
            show_critical_lines=True, show_caustics=True,
        )
    except Exception as err:
        print(f"[stage-init-mass] Plotting failed (non-fatal): {err}")
    return stage, medians, max_likelihood_values, lens_light_model, source_light_model


# ------------------------------------------------------------------ #
# Stage Arc-Mask
# ------------------------------------------------------------------ #
def run_arc_mask(
    image_data, noise_map, psf_kernel, lens_light_model, stage_init, medians_init,
    source_light_model, fit_mask, out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Arc-Mask : lens-light residual QA and automated arc mask")
    print("=" * 66)
    theta_e = float(medians_init["theta_E"])
    r_out = cfg.r_out
    cx_l = float(medians_init["center_x_lens"])
    cy_l = float(medians_init["center_y_lens"])
    cx_s = float(medians_init["center_x_src"])
    cy_s = float(medians_init["center_y_src"])
    lens_sub = np.asarray(image_data, dtype=np.float64) - np.asarray(lens_light_model, dtype=np.float64)
    psf_for_mask = np.asarray(psf_kernel, dtype=np.float64)
    stage_init_fingerprint = dict(
        samples=np.asarray(stage_init.samples, dtype=np.float64),
        weights=np.asarray(stage_init.weights, dtype=np.float64),
        param_names=list(stage_init.param_names),
    )
    objective = artifact_fingerprint(dict(
        residual=lens_sub, noise=noise_map, fit_mask=fit_mask, medians=medians_init,
        psf_kernel=psf_for_mask, stage_init=stage_init_fingerprint,
        source_model=np.asarray(source_light_model, dtype=np.float64),
        dpix=cfg.dpix, r_out=r_out, positions=cfg.dr1_positions or cfg.pos_thr_pix1,
        **({'position_guided_annular_v1': cfg.annular_settings} if cfg.annular_settings is not None else {}),
    ))
    meta_path = out_dir / "stage_arc_mask_meta.json"
    arc_path = out_dir / "stage_arc_mask.fits"
    if skip_done and meta_path.exists() and arc_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            meta = None
        if isinstance(meta, dict) and meta.get("objective") == objective:
            print("[stage-arc-mask] Loaded cached mask metadata.")
            return meta

    _require_sampling_allowed(cfg, "arc_mask")
    fits.writeto(out_dir / "stage_arc_mask_lens_subtracted.fits", lens_sub.astype(np.float32), overwrite=True)
    pos_like = cfg.dr1_positions or _solve_position_likelihood(
        medians_init, (cx_s, cy_s), threshold_arcsec=cfg.pos_thr_pix1,
        tag="stage arc-mask pos-like",
    )
    img_pos = np.asarray(pos_like['positions'], dtype=np.float64)
    if cfg.annular_settings is not None:
        arc_mask, arc_mask_info = build_position_guided_annular_mask(
            lens_sub, noise_map, img_pos, fit_mask=fit_mask, dpix=cfg.dpix,
            lens_center=(cx_l, cy_l), return_info=True, **cfg.annular_settings,
        )
        diag = arc_mask_info['diagnostics']
        print(f"[stage-arc-mask] Annulus {diag['r_in']:.3f}–{diag['r_out']:.3f} arcsec; "
              f"unmatched position indices: {diag['unmatched_positions']}")
    else:
        arc_mask, arc_mask_info = build_lensed_arc_mask(
            lens_sub, noise_map, psf_for_mask, fit_mask=fit_mask, dpix=cfg.dpix,
            lens_center=(cx_l, cy_l), mass_params=medians_init, posterior_samples=stage_init,
            source_model=np.asarray(source_light_model, dtype=np.float64),
            r_in=0.0, r_out=r_out, return_info=True,
        )
    arc_count = int(np.count_nonzero(~arc_mask))
    if arc_count < 2:
        raise ValueError("The arc mask must include at least two fitted pixels.")
    _, _, rr_b = coordinate_grids(lens_sub.shape, cfg.dpix, center_xy=(cx_l, cy_l))
    arc_inner = float(rr_b[~arc_mask].min())
    arc_outer = float(rr_b[~arc_mask].max())
    diag_b = arc_mask_info["diagnostics"]
    print(
        f"[stage-arc-mask] Auto arc mask: mode={diag_b['mode']}, kept={arc_count} pixels "
        f"(r={arc_inner:.3f}\"–{arc_outer:.3f}\"), runtime={arc_mask_info['runtime_ms']:.1f} ms"
    )

    dists = np.hypot(img_pos[:, 0] - cx_l, img_pos[:, 1] - cy_l)
    min_img_dist = float(np.min(dists))
    print(f"[stage-arc-mask] theta_E={theta_e:.3f}\", r_out={r_out:.2f}\"")
    print(f"[stage-arc-mask] Min image distance from lens center = {min_img_dist:.3f}\"")

    fits.writeto(arc_path, arc_mask.astype(np.uint8), overwrite=True)

    snr_map = lens_sub / np.asarray(noise_map, dtype=np.float64)
    valid = ~fit_mask
    snr_plot = np.where(valid, snr_map, np.nan)
    img_valid = np.asarray(image_data, dtype=np.float64)[valid]
    sub_valid = lens_sub[valid]
    snr_valid = snr_map[valid]
    ny, nx = image_data.shape
    extent = [-nx * cfg.dpix / 2.0, nx * cfg.dpix / 2.0, -ny * cfg.dpix / 2.0, ny * cfg.dpix / 2.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    draw_image_panel(
        axes[0], image_data, extent=extent, title="Data image",
        cmap="viridis", vmin=0.0, vmax=float(np.nanpercentile(img_valid, 99.5)),
    )
    draw_image_panel(
        axes[1], lens_sub, extent=extent, title="Data - Init-Mass lens light",
        cmap="viridis", vmin=float(np.nanpercentile(sub_valid, 1.0)),
        vmax=float(np.nanpercentile(sub_valid, 99.5)),
    )
    draw_image_panel(
        axes[2], snr_plot, extent=extent,
        title=f"S/N map (white: fit, R={r_out:.2f}\")",
        cmap="RdBu_r", vmin=-5.0, vmax=max(5.0, float(np.nanpercentile(snr_valid, 99.5))),
    )
    for ax in axes:
        if np.any(fit_mask):
            ax.contour(valid, levels=[0.5], origin="lower", extent=extent, colors="white", linewidths=1.0)
        ax.plot(img_pos[:, 0], img_pos[:, 1], "kx", markersize=7, markeredgewidth=1.6)
    if np.any(arc_mask):
        axes[2].contour(~arc_mask, levels=[0.5], origin="lower", extent=extent, colors="cyan")
    axes[2].set_title(axes[2].get_title() + "\nCyan: arc mask")
    plt.tight_layout()
    fig_path = out_dir / "stage_arc_mask_check.png"
    plt.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage-arc-mask] Diagnostic check panel saved to {fig_path}")

    meta = dict(
        theta_E_init=theta_e,
        r_out=r_out,
        lens_center=[cx_l, cy_l],
        source_center=[cx_s, cy_s],
        arc_mask_method='annular' if cfg.annular_settings is not None else 'auto',
        arc_mask_info=arc_mask_info,
        arc_radii=[arc_inner, arc_outer],
        arc_pixels=arc_count,
        objective=objective,
        position_likelihood_pix1=pos_like,
        min_predicted_image_dist=min_img_dist,
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


# ------------------------------------------------------------------ #
# Plotting helper for pixelized stages
# ------------------------------------------------------------------ #
def _require_sampling_allowed(cfg, tag):
    if cfg.replot:
        raise SystemExit(f"--replot: missing or incompatible {tag} checkpoint; check output and fit options")


def _cached_stage(payload, tag, likelihood, out_dir, cfg, *, core_center=None):
    stage = stage_from_payload(payload)
    if cfg.replot:
        medians = payload['extra']['medians']
        if tag == 'lens_light':
            core_center = (medians['center_x_lens'], medians['center_y_lens'])
        _plot_pixelized_diagnostics(
            'stage-' + tag.replace('_', '-'), likelihood, medians, stage.param_names,
            cfg.dpix, out_dir / f'stage_{tag}_model.png', core_center=core_center,
            source_zoom=_source_zoom_settings(cfg),
        )
    return stage


def _source_zoom_settings(cfg) -> dict[str, Any]:
    return dict(
        mode=cfg.source_zoom,
        box=cfg.source_zoom_box,
        quantile=cfg.source_zoom_quantile,
        min_span=cfg.source_zoom_min_span,
    )


def _axis_cell_widths(axis: np.ndarray):
    """Return sorted axis, per-cell widths, and sort order for a monotonic axis."""
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim != 1 or axis.size == 0 or not np.isfinite(axis).all():
        return None
    order = np.argsort(axis)
    sorted_axis = axis[order]
    if sorted_axis.size > 1 and np.any(np.diff(sorted_axis) <= 0):
        return None
    if sorted_axis.size == 1:
        widths = np.ones(1, dtype=np.float64)
    else:
        edges = np.empty(sorted_axis.size + 1, dtype=np.float64)
        edges[1:-1] = 0.5 * (sorted_axis[:-1] + sorted_axis[1:])
        edges[0] = sorted_axis[0] - 0.5 * (sorted_axis[1] - sorted_axis[0])
        edges[-1] = sorted_axis[-1] + 0.5 * (sorted_axis[-1] - sorted_axis[-2])
        widths = np.diff(edges)
    return sorted_axis, widths, order


def _clamp_zoom_interval(lo, hi, *, pad, min_span, grid_lo, grid_hi):
    center = 0.5 * (lo + hi)
    width = max(hi - lo, float(min_span)) + 2.0 * pad
    if grid_hi - grid_lo <= 0.0:
        return float(grid_lo), float(grid_hi)
    if width >= grid_hi - grid_lo:
        return float(grid_lo), float(grid_hi)
    lo_z = center - 0.5 * width
    hi_z = center + 0.5 * width
    if lo_z < grid_lo:
        hi_z += grid_lo - lo_z
        lo_z = grid_lo
    if hi_z > grid_hi:
        lo_z -= hi_z - grid_hi
        hi_z = grid_hi
    return max(float(lo_z), float(grid_lo)), min(float(hi_z), float(grid_hi))


def _axis_flux_quantiles(axis, weights, tail):
    cdf = np.cumsum(weights, dtype=np.float64)
    cdf = cdf / cdf[-1]
    lo_idx = int(np.searchsorted(cdf, tail, side="left"))
    hi_idx = int(np.searchsorted(cdf, 1.0 - tail, side="left"))
    lo_idx = min(max(lo_idx, 0), axis.size - 1)
    hi_idx = min(max(hi_idx, lo_idx), axis.size - 1)
    return float(axis[lo_idx]), float(axis[hi_idx])


def _source_zoom_limits(
    x_axis, y_axis, src_plane, *, quantile: float = 0.995,
    min_span: float = 0.3, pad_pixels: float = 2.0,
):
    """Auto-zoom bounds for a pixelized source from flux-weighted quantiles.

    Handles non-uniform grids by weighting each pixel with its cell area.
    The returned box is expanded to at least ``min_span`` and padded by
    ``pad_pixels`` median cell widths, then clamped to the grid bounds.
    Falls back to the full grid when the source has no positive flux.
    """
    x_info = _axis_cell_widths(x_axis)
    y_info = _axis_cell_widths(y_axis)
    if x_info is None or y_info is None:
        raise ValueError("Source zoom axes must be finite, non-empty, and strictly monotonic")
    xs, xw, x_order = x_info
    ys, yw, y_order = y_info
    plane = np.asarray(src_plane, dtype=np.float64)
    if plane.shape != (ys.size, xs.size):
        raise ValueError("src_plane shape must match (len(y_axis), len(x_axis))")
    plane = plane[np.ix_(y_order, x_order)]
    weights = np.clip(np.nan_to_num(plane, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    full_x = (float(xs[0]), float(xs[-1]))
    full_y = (float(ys[0]), float(ys[-1]))
    # Suppress diffuse reconstruction noise before large outer cells amplify it.
    # This copy controls framing only; the plotted surface brightness is unchanged.
    weights[weights < 0.03 * weights.max()] = 0.0
    weighted = weights * (yw[:, None] * xw[None, :])
    total = float(weighted.sum())
    if not np.isfinite(total) or total <= 0.0:
        return full_x, full_y
    marginal_x = weighted.sum(axis=0)
    marginal_y = weighted.sum(axis=1)
    if not np.isfinite(marginal_x.sum()) or marginal_x.sum() <= 0.0 or marginal_y.sum() <= 0.0:
        return full_x, full_y
    xlo, xhi = _axis_flux_quantiles(xs, marginal_x, 0.5 * (1.0 - float(quantile)))
    ylo, yhi = _axis_flux_quantiles(ys, marginal_y, 0.5 * (1.0 - float(quantile)))
    xlim = _clamp_zoom_interval(
        float(xlo), float(xhi), pad=float(pad_pixels) * float(np.median(xw)),
        min_span=min_span, grid_lo=full_x[0], grid_hi=full_x[1],
    )
    ylim = _clamp_zoom_interval(
        float(ylo), float(yhi), pad=float(pad_pixels) * float(np.median(yw)),
        min_span=min_span, grid_lo=full_y[0], grid_hi=full_y[1],
    )
    # Expand the shorter dimension, shifting inward at a grid edge. If the
    # grid itself is narrower than the square, show margins rather than crop.
    side = max(xlim[1] - xlim[0], ylim[1] - ylim[0])

    def expand(limits, bounds):
        start = (sum(limits) - side) / 2
        if side > bounds[1] - bounds[0]:
            start = (sum(bounds) - side) / 2
        else:
            start = np.clip(start, bounds[0], bounds[1] - side)
        return float(start), float(start + side)

    return expand(xlim, full_x), expand(ylim, full_y)


def _source_zoom_vmax(x_axis, y_axis, src_plane, xlim, ylim):
    xs = np.asarray(x_axis, dtype=np.float64)
    ys = np.asarray(y_axis, dtype=np.float64)
    plane = np.asarray(src_plane, dtype=np.float64)
    if xs.ndim == 1 and ys.ndim == 1 and plane.shape == (ys.size, xs.size):
        gx, gy = np.meshgrid(xs, ys)
        sel = (gx >= xlim[0]) & (gx <= xlim[1]) & (gy >= ylim[0]) & (gy <= ylim[1])
        vals = plane[sel] if np.any(sel) else plane.ravel()
    else:
        vals = plane.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    vmax = float(np.percentile(vals, 99.5))
    if not np.isfinite(vmax) or vmax <= 0.0:
        peak = float(np.max(vals))
        vmax = peak if np.isfinite(peak) and peak > 0.0 else 1.0
    return max(vmax, 1.0e-6)


def _pixel_grid_axes_from_bbox(source_bbox, n):
    xmin, xmax, ymin, ymax = (float(v) for v in source_bbox)
    xe = np.linspace(xmin, xmax, n + 1)
    ye = np.linspace(ymin, ymax, n + 1)
    return 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])


def _inset_bounds(x, y, plane, xlim, ylim):
    """Minimize positive flux hidden by the inset, including partial cells."""
    size = 0.30
    corners = [(u, v) for u in (.03, .97 - size) for v in (.03, .97 - size)]

    def overlap(axis, limits, start):
        # Pixel edges in axes fractions, matching pcolormesh(shading='nearest').
        t = (axis - limits[0]) / (limits[1] - limits[0])
        dt = np.diff(t) / 2
        edges = np.r_[t[0] - dt[0], t[:-1] + dt, t[-1] + dt[-1]]
        return np.abs(np.diff(np.clip(edges, start, start + size)))

    positive = np.where(np.isfinite(plane) & (plane > 0), plane, 0.)

    def hidden_flux(corner):
        u, v = corner
        return overlap(y, ylim, v) @ positive @ overlap(x, xlim, u)

    return (*min(corners, key=hidden_flux), size, size)


def _draw_source_panel(ax, result, n, zoom, *, title='Source plane', subtitle='', mixture=True):
    """Draw the native source grid, with a shared normalization for both views."""
    plane = np.asarray(result.source_pixels, dtype=float).reshape(n, n)
    if mixture:
        x, y = (np.asarray(a, dtype=float) for a in (result.source_grid.x_axis, result.source_grid.y_axis))
    else:
        x, y = _pixel_grid_axes_from_bbox(result.source_bbox, n)

    norm = None
    limits = None
    if zoom['mode'] != 'full':
        box = zoom.get('box')
        if box is None:
            xlim, ylim = _source_zoom_limits(x, y, plane, quantile=zoom['quantile'], min_span=zoom['min_span'])
        else:
            xlim, ylim = box[:2], box[2:]
        limits = xlim, ylim
        norm = Normalize(0, _source_zoom_vmax(x, y, plane, xlim, ylim))
        title += ' (zoom)'

    def draw(target):
        target.set_aspect('equal')
        return target.pcolormesh(x, y, plane, shading='nearest', cmap='viridis', norm=norm)

    mesh = draw(ax)
    ax.set(title=title + subtitle, xlabel='arcsec')
    ax.figure.colorbar(mesh, ax=ax, fraction=.046, pad=.04)
    if limits is None:
        return None
    xlim, ylim = limits
    ax.set(xlim=xlim, ylim=ylim)
    inset = ax.inset_axes(_inset_bounds(x, y, plane, xlim, ylim))
    draw(inset)
    inset.autoscale_view()
    inset.set(xticks=[], yticks=[], autoscale_on=False)
    inset.add_patch(Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
                              fill=False, edgecolor='cyan', linewidth=1.2, zorder=4))
    return inset


def _plot_pixelized_diagnostics(
    tag, likelihood, theta_dict, param_names,
    dpix, save_path: Path, *, core_center=None, source_zoom: dict[str, Any] | None = None,
):
    theta = jnp.asarray([theta_dict[n] for n in param_names])
    result, diag = likelihood.evaluate_with_diagnostics(theta, include_components=True)
    require_valid_reconstruction(result, diag, context=f"plotting {tag}")

    img = np.asarray(likelihood.image_data, dtype=np.float64)
    mask = ~np.asarray(likelihood.unmask, dtype=bool)
    model_tot = np.asarray(result.model_image, dtype=np.float64)
    norm_res = np.asarray(diag.normalized_residuals, dtype=np.float64)
    source = likelihood.source_model
    n = int(source.n)

    ny, nx = img.shape
    ext_i = [-nx * dpix / 2.0, nx * dpix / 2.0, -ny * dpix / 2.0, ny * dpix / 2.0]
    vmax = float(np.nanpercentile(img[~mask], 99.5)) if np.any(~mask) else 1.0

    has_lens = likelihood.has_lens_light
    n_panels = 6 if has_lens else 4
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 4.1))
    draw_image_panel(axes[0], img, extent=ext_i, title="Data", cmap="viridis", vmin=0.0, vmax=vmax)
    draw_image_panel(axes[1], model_tot, extent=ext_i, title="Total model", cmap="viridis", vmin=0.0, vmax=vmax)

    idx = 2
    if has_lens:
        lens_img = np.asarray(diag.lens_light_image, dtype=np.float64)
        src_img = np.asarray(diag.source_image, dtype=np.float64)
        title = "Lens light (2-Sersic)"
        draw_image_panel(axes[idx], lens_img, extent=ext_i, title=title, cmap="viridis", vmin=0.0, vmax=vmax)
        idx += 1
        draw_image_panel(
            axes[idx], src_img, extent=ext_i, title="Source model (image plane)",
            cmap="viridis", vmin=0.0,
            vmax=max(1e-6, float(np.nanpercentile(src_img[~mask], 99.5))),
        )
        idx += 1

    draw_image_panel(
        axes[idx], np.where(mask, np.nan, norm_res), extent=ext_i,
        title=f"Norm residual\nchi2={diag.chi2:.1f}", cmap="RdBu_r", vmin=-3.5, vmax=3.5,
    )
    if core_center is not None:
        axes[idx].add_patch(Circle(core_center, 0.2, fill=False, edgecolor="lime", lw=1.2, ls="--"))
    idx += 1

    rho = getattr(diag, "adaptive_reg_rho", None)
    if rho is not None and float(rho) > 1e-10:
        src_info = f"(lam={diag.lambda_reg:.2e}, rho={float(rho):.2f})"
    else:
        src_info = f"(lam={diag.lambda_reg:.2e})"

    inset = _draw_source_panel(
        axes[idx], result, n, source_zoom or _source_zoom_settings(PipeConfig()),
        subtitle=f'\n{src_info}', mixture=source.source_grid_type == 'mixture_cdf',
    )

    with ck.ActiveContext(likelihood):
        if param_names:
            likelihood.fill_params(theta)
        overlay_critical_and_caustics(
            image_axes=[axes[0], axes[1]],
            source_ax=axes[idx],
            lens_mass=likelihood.phys_model,
        )
    if inset is not None:
        # The source panel's lines are the already mapped caustic paths.
        for line in axes[idx].lines:
            inset.plot(*line.get_data(), color=line.get_color(), linestyle=line.get_linestyle(),
                       linewidth=line.get_linewidth(), alpha=line.get_alpha())

    fig.suptitle(f"[{tag}]", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[{tag}] Diagnostic plot saved to {save_path}")
    return result, diag


# ------------------------------------------------------------------ #
# Stage Pix-Src-1
# ------------------------------------------------------------------ #
def run_pix_src_1(
    lens_sub, noise_map, psf_kernel, arc_mask, stage_init, medians_init,
    adapt_image, stage_b_meta, out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Pix-Src-1 : SIE + shear + brightness-adaptive pixel source (constant reg)")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_pix_src_1.pkl"

    sie = SIE(
        theta_E=stage_init.gaussian("theta_E", model="SIE", attr="theta_E", limits=[0.1, 5.0]),
        e1=stage_init.gaussian("e1_mass", model="SIE", attr="e1", limits=[-0.9, 0.9]),
        e2=stage_init.gaussian("e2_mass", model="SIE", attr="e2", limits=[-0.9, 0.9]),
        center_x=stage_init.gaussian("center_x_mass", model="SIE", attr="center_x", limits=[-1.0, 1.0]),
        center_y=stage_init.gaussian("center_y_mass", model="SIE", attr="center_y", limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=stage_init.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_init.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    log_lam = ParamU(
        "log_lambda_reg", float(np.mean(C_LOG_LAMBDA_BOUNDS)),
        prior_type="uniform", prior_settings=C_LOG_LAMBDA_BOUNDS, limits=C_LOG_LAMBDA_BOUNDS,
    )
    log_lam.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
        adaptive_reg_rho=0.0,
    )
    phys = PhysicalModel(lens_mass=[sie, shear], source_light=[pix_src], lens_light=[])
    likelihood = build_pixelized_likelihood(
        cfg, image_data=lens_sub, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=arc_mask, arc_mask=arc_mask, adapt_image=adapt_image,
        position_likelihood=stage_b_meta["position_likelihood_pix1"],
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image),
        init_mass=artifact_fingerprint(medians_init),
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_pix1, cfg.n_eff_pix1, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "pix_src_1")
        extra = payload["extra"]
        if matches_pixelized_objective(extra.get("objective"), objective):
            print("[stage-pix-src-1] Loaded cached checkpoint.")
            return (
                _cached_stage(payload, 'pix_src_1', likelihood, out_dir, cfg),
                extra["medians"],
                np.asarray(extra["arc_model_source"], dtype=np.float64),
                tuple(extra["source_peak_xy"]),
            )

    _require_sampling_allowed(cfg, 'pix_src_1')
    stage, max_likelihood_values = _run_sampler(likelihood, cfg.n_live_pix1, cfg.n_eff_pix1, "stage-pix-src-1", cfg)
    _print_summary("stage-pix-src-1", stage)
    medians = stage.medians()
    result, diag = _plot_pixelized_diagnostics(
        "stage-pix-src-1", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_pix_src_1_model.png",
        source_zoom=_source_zoom_settings(cfg),
    )
    arc_model_source = np.asarray(diag.source_image, dtype=np.float64)
    source_peak_xy = _source_peak_xy(result, cfg.nsrc)
    fits.writeto(
        out_dir / "stage_pix_src_1_arc.fits", arc_model_source.astype(np.float32), overwrite=True,
    )
    save_stage(
        storage, "pix_src_1", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            max_likelihood_values=max_likelihood_values,
            objective=objective,
            arc_model_source=arc_model_source,
            source_peak_xy=list(source_peak_xy),
            log_lambda_best=float(medians["log_lambda_reg"]),
            lambda_best=float(np.exp(medians["log_lambda_reg"])),
        ),
    )
    return stage, medians, arc_model_source, source_peak_xy


# ------------------------------------------------------------------ #
# Stage Pix-Src-2
# ------------------------------------------------------------------ #
def run_pix_src_2(
    lens_sub, noise_map, psf_kernel, arc_mask, medians_pix1, adapt_image_pix1,
    out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Pix-Src-2 : fixed SIE + shear, sample log_lambda and adaptive rho")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_pix_src_2.pkl"
    sie, shear = _fixed_sie_mass(medians_pix1)

    log_lam = ParamU(
        "log_lambda_reg",
        float(np.clip(medians_pix1["log_lambda_reg"], *C_LOG_LAMBDA_BOUNDS)),
        prior_type="uniform", prior_settings=C_LOG_LAMBDA_BOUNDS, limits=C_LOG_LAMBDA_BOUNDS,
    )
    rho = ParamU(
        "adaptive_reg_rho", float(np.mean(ADAPTIVE_RHO_BOUNDS)),
        prior_type="uniform", prior_settings=ADAPTIVE_RHO_BOUNDS, limits=ADAPTIVE_RHO_BOUNDS,
    )
    log_lam.to_dynamic()
    rho.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        adaptive_reg_rho=rho,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    phys = PhysicalModel(lens_mass=[sie, shear], source_light=[pix_src], lens_light=[])
    likelihood = build_pixelized_likelihood(
        cfg, image_data=lens_sub, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=arc_mask, arc_mask=arc_mask, adapt_image=adapt_image_pix1,
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image_pix1),
        pix_src_1=artifact_fingerprint(medians_pix1),
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_pix2, cfg.n_eff_pix2, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "pix_src_2")
        extra = payload["extra"]
        if matches_pixelized_objective(extra.get("objective"), objective):
            print("[stage-pix-src-2] Loaded cached checkpoint.")
            return _cached_stage(payload, 'pix_src_2', likelihood, out_dir, cfg), extra["medians"]

    _require_sampling_allowed(cfg, 'pix_src_2')
    stage, max_likelihood_values = _run_sampler(likelihood, cfg.n_live_pix2, cfg.n_eff_pix2, "stage-pix-src-2", cfg)
    _print_summary("stage-pix-src-2", stage)
    medians = stage.medians()
    _plot_pixelized_diagnostics(
        "stage-pix-src-2", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_pix_src_2_model.png",
        source_zoom=_source_zoom_settings(cfg),
    )
    save_stage(
        storage, "pix_src_2", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(medians=medians, max_likelihood_values=max_likelihood_values, objective=objective),
    )
    return stage, medians


# ------------------------------------------------------------------ #
# Stage Lens-Light
# ------------------------------------------------------------------ #
def run_lens_light(
    image_data, noise_map, psf_kernel, fit_mask, arc_mask,
    medians_init, medians_pix1, medians_pix2, adapt_image_pix1,
    out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Lens-Light : fixed mass + source hyperparams, full-circle double Sersic")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_lens_light.pkl"

    log_lam = ParamU("log_lambda_reg", float(medians_pix2["log_lambda_reg"]))
    rho = ParamU("adaptive_reg_rho", float(medians_pix2["adaptive_reg_rho"]))
    log_lam.to_static()
    rho.to_static()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        adaptive_reg_rho=rho,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    lens_sersics = _build_double_sersic_dynamic(
        (float(medians_init["center_x_lens"]), float(medians_init["center_y_lens"])),
        free_n2=cfg.free_n2,
    )
    sie, shear = _fixed_sie_mass(medians_pix1)
    phys = PhysicalModel(
        lens_mass=[sie, shear], source_light=[pix_src], lens_light=lens_sersics,
    )
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image_pix1,
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image_pix1),
        pix_src_1=artifact_fingerprint(medians_pix1),
        pix_src_2=artifact_fingerprint(medians_pix2),
        init_lens_center=[float(medians_init["center_x_lens"]), float(medians_init["center_y_lens"])],
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_lens, cfg.n_eff_lens, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "lens_light")
        extra = payload["extra"]
        if matches_pixelized_objective(extra.get("objective"), objective):
            print("[stage-lens-light] Loaded cached checkpoint.")
            return (
                _cached_stage(payload, 'lens_light', likelihood, out_dir, cfg),
                extra["medians"],
                np.asarray(extra["model_lens_light"], dtype=np.float64),
                np.asarray(extra["model_source"], dtype=np.float64),
                np.asarray(extra["lens_amplitudes"], dtype=np.float64).tolist(),
            )

    _require_sampling_allowed(cfg, 'lens_light')
    stage, max_likelihood_values = _run_sampler(likelihood, cfg.n_live_lens, cfg.n_eff_lens, "stage-lens-light", cfg)
    _print_summary("stage-lens-light", stage)
    medians = stage.medians()
    result, diag = _plot_pixelized_diagnostics(
        "stage-lens-light", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_lens_light_model.png",
        core_center=(float(medians["center_x_lens"]), float(medians["center_y_lens"])),
        source_zoom=_source_zoom_settings(cfg),
    )
    model_lens = np.asarray(diag.lens_light_image, dtype=np.float64)
    model_source = np.asarray(diag.source_image, dtype=np.float64)
    lens_amps = np.asarray(result.lens_amplitudes, dtype=np.float64).tolist()
    print(f"[stage-lens-light] Solved lens-light amplitudes: {lens_amps}")
    save_stage(
        storage, "lens_light", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage,
        extra=dict(
            medians=medians,
            max_likelihood_values=max_likelihood_values,
            lens_amplitudes=lens_amps,
            model_lens_light=model_lens,
            model_source=model_source,
            objective=objective,
        ),
    )
    return stage, medians, model_lens, model_source, lens_amps


# ------------------------------------------------------------------ #
# Stage Refine-Mass
# ------------------------------------------------------------------ #
def run_refine_mass(
    image_data, noise_map, psf_kernel, fit_mask, arc_mask,
    stage_pix1, medians_pix1, medians_pix2, source_peak_pix1,
    medians_lens, model_lens_lens, model_source_lens, adapt_image_pix1,
    stage_b_meta, out_dir, cfg, *, skip_done=False,
):
    print("\n" + "=" * 66)
    print(" Stage Refine-Mass : core noise + EPL + shear + fixed-source-hyperparams joint fit")
    print("=" * 66)
    storage = _storage(out_dir, cfg.source_interpolation)
    ckpt_path = out_dir / "stage_refine_mass.pkl"

    center_lens = (
        float(medians_lens["center_x_lens"]), float(medians_lens["center_y_lens"]),
    )
    r_core = float(np.clip(0.35 * stage_b_meta["theta_E_init"], 0.15, 0.30))
    noise_map_f, core_info = build_core_rescaled_noise_map(
        image_data, noise_map, model_lens_lens, model_source_lens,
        center_xy=center_lens, dpix=cfg.dpix, r_core=r_core,
        exclude_mask=fit_mask,
    )
    print(
        f"[stage-refine-mass] Core noise rescaling: triggered={core_info['triggered']}, "
        f"f_sys={core_info['f_sys']:.4f}, "
        f"chi2_core={core_info['chi2_core_before']:.2f} -> {core_info['chi2_core_after']:.2f}, "
        f"outliers_capped={core_info['n_outlier_capped']}"
    )
    if core_info["qa_core_warning"]:
        print("[stage-refine-mass] QA WARNING: f_sys >= 8% — inspect core lens-light residuals!")
    if not cfg.replot:
        fits.writeto(out_dir / "stage_refine_mass_noise_map.fits", noise_map_f.astype(np.float32), overwrite=True)
        _plot_core_noise_check(
            image_data, noise_map, noise_map_f, model_lens_lens, model_source_lens,
            center_lens, r_core, cfg.dpix, core_info, out_dir / "stage_refine_mass_core_noise.png",
        )

    try:
        pos_like = cfg.dr1_positions or _solve_position_likelihood(
            medians_pix1, source_peak_pix1, threshold_arcsec=cfg.pos_thr_refine,
            tag="stage refine-mass pos-like",
        )
    except RuntimeError as err:
        print(f"[stage-refine-mass] Pix-Src-1 peak solver fallback ({err}); reusing Arc-Mask positions.")
        pos_like = dict(stage_b_meta["position_likelihood_pix1"])
        pos_like["threshold_arcsec"] = float(cfg.pos_thr_refine)

    gamma_lo, gamma_hi = cfg.epl_gamma_range
    gamma = ParamU(
        "gamma", 2.0,
        prior_type="uniform", prior_settings=[gamma_lo, gamma_hi], limits=[gamma_lo, gamma_hi],
    )
    gamma.to_dynamic()
    epl = EPL(
        theta_E=stage_pix1.gaussian("theta_E", model="EPL", attr="theta_E", limits=[0.1, 5.0]),
        gamma=gamma,
        e1=stage_pix1.gaussian("e1_mass", model="EPL", attr="e1", limits=[-0.9, 0.9]),
        e2=stage_pix1.gaussian("e2_mass", model="EPL", attr="e2", limits=[-0.9, 0.9]),
        center_x=stage_pix1.gaussian("center_x_mass", model="EPL", attr="center_x", limits=[-1.0, 1.0]),
        center_y=stage_pix1.gaussian("center_y_mass", model="EPL", attr="center_y", limits=[-1.0, 1.0]),
    )
    shear = Shear(
        gamma1=stage_pix1.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_pix1.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    lens_sersics = _build_double_sersic_fixed(medians_lens)

    log_lam = ParamU("log_lambda_reg", float(medians_pix2["log_lambda_reg"]))
    rho = ParamU("adaptive_reg_rho", float(medians_pix2["adaptive_reg_rho"]))
    log_lam.to_static()
    rho.to_static()
    pix_src = PixelizedSourceModel(
        n=cfg.nsrc,
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=log_lam,
        adaptive_reg_rho=rho,
        regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy",
        interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    phys = PhysicalModel(
        lens_mass=[epl, shear], source_light=[pix_src], lens_light=lens_sersics,
    )
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map_f, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image_pix1,
        position_likelihood=pos_like,
    )
    upstream = dict(
        adapt_image=array_fingerprint(adapt_image_pix1),
        pix_src_1=artifact_fingerprint(medians_pix1),
        pix_src_2=artifact_fingerprint(medians_pix2),
        lens_light=artifact_fingerprint(medians_lens),
        noise_map=array_fingerprint(noise_map_f),
        position_likelihood=artifact_fingerprint(pos_like),
    )
    objective = _pixelized_objective(likelihood, cfg.n_live_refine, cfg.n_eff_refine, cfg, upstream=upstream)
    if skip_done and ckpt_path.exists():
        payload = load_stage(storage, "refine_mass")
        extra = payload["extra"]
        if (
            matches_pixelized_objective(extra.get("objective"), objective)
            and extra.get("core_noise_info") == core_info
            and extra.get("source_settings") == objective["source"]
        ):
            print("[stage-refine-mass] Loaded cached checkpoint.")
            return _cached_stage(payload, 'refine_mass', likelihood, out_dir, cfg, core_center=center_lens), extra

    _require_sampling_allowed(cfg, 'refine_mass')
    stage, _ = _run_sampler(likelihood, cfg.n_live_refine, cfg.n_eff_refine, "stage-refine-mass", cfg)
    _print_summary("stage-refine-mass", stage)
    medians = stage.medians()
    edge_report = _prior_edge_diagnostics(stage, "stage-refine-mass")
    result, diag = _plot_pixelized_diagnostics(
        "stage-refine-mass", likelihood, medians, stage.param_names, cfg.dpix,
        out_dir / "stage_refine_mass_model.png", core_center=center_lens,
        source_zoom=_source_zoom_settings(cfg),
    )

    pos_penalty = float(diag.position.penalty) if diag.position is not None else 0.0
    pos_max_sep = float(diag.position.max_separation) if diag.position is not None else 0.0
    _, _, rr = coordinate_grids(image_data.shape, cfg.dpix, center_xy=center_lens)
    src_img = np.asarray(diag.source_image, dtype=np.float64)
    core_src_flux = float(np.sum(np.maximum(src_img[(rr < 0.2) & ~fit_mask], 0.0)))
    tot_src_flux = float(np.sum(np.maximum(src_img[~fit_mask], 0.0)))
    core_src_frac = core_src_flux / max(tot_src_flux, 1.0e-12)
    shallow_core_warning = bool(medians["gamma"] < 1.6 and core_src_frac > 0.02)
    print(
        f"[stage-refine-mass] QA: pos_penalty={pos_penalty:.3e} (max_sep={pos_max_sep:.4f}\"), "
        f"core_source_flux_frac={core_src_frac:.3%}, "
        f"lens_amps={np.asarray(result.lens_amplitudes).tolist()}"
    )
    if pos_penalty < 0.0:
        print("[stage-refine-mass] QA WARNING: position_likelihood penalty is active at median!")
    if shallow_core_warning:
        print("[stage-refine-mass] QA WARNING: shallow gamma < 1.6 with >2% source flux inside r<0.2\"!")

    if stage.log_z is None:
        raise RuntimeError('Refine-Mass returned no evidence estimate')
    summary = dict(
        medians=medians,
        log_z=float(stage.log_z),
        chi2=float(diag.chi2),
        position_likelihood=pos_like,
        source_settings=objective["source"],
        regularization_units=objective["regularization_units"],
        source_bbox=[float(bound) for bound in result.source_bbox],
        lens_amplitudes=np.asarray(result.lens_amplitudes, dtype=np.float64).tolist(),
        position_penalty=pos_penalty,
        position_max_sep=pos_max_sep,
        core_source_flux_frac=core_src_frac,
        shallow_core_warning=shallow_core_warning,
        core_noise_info=core_info,
        prior_edge_report=edge_report,
    )
    (out_dir / "stage_refine_mass_summary.json").write_text(json.dumps(summary, indent=2))
    save_stage(
        storage, "refine_mass", stage.samples, stage.weights, stage.param_names, stage.log_z,
        stage=stage, extra={**summary, "objective": objective},
    )
    return stage, summary


class ArcBoundingBox:
    """Independent uniforms over the full pixel-edge rectangle, including gaps."""

    prior_wrapper = None  # Use the standard ParamU transform.

    def __init__(self, arc_mask, fit_mask, dpix):
        allowed = ~(np.asarray(arc_mask, bool) | np.asarray(fit_mask, bool))
        rows, cols = np.nonzero(allowed)
        if not rows.size:
            raise ValueError("Empty perturber search area")
        ny, nx = allowed.shape
        xmin, xmax = (int(cols.min()) - nx / 2) * dpix, (int(cols.max()) + 1 - nx / 2) * dpix
        ymin, ymax = (int(rows.min()) - ny / 2) * dpix, (int(rows.max()) + 1 - ny / 2) * dpix
        self.x_bounds = (xmin, xmax)
        self.y_bounds = (ymin, ymax)
        self.metadata = dict(kind="uniform_arc_bbox_v1", x_arcsec=self.x_bounds,
                             y_arcsec=self.y_bounds, area_arcsec2=(xmax - xmin) * (ymax - ymin))

    def draw(self, ax):
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="orange", linestyle="--", label="Search box"))


def _uniform(name, bounds):
    lo, hi = map(float, bounds)
    if not lo < hi:
        raise ValueError(f"Empty prior for {name}: {bounds}")
    param = ParamU(name, (lo + hi) / 2, prior_type="uniform", prior_settings=[lo, hi], limits=[lo, hi])
    param.to_dynamic()
    return param


def _dynamic_mass(profile: Callable[..., ck.Module], **params: ParamU) -> ck.Module:
    """These profiles accept linked ParamU objects as well as scalar initializers."""
    return profile(**params)


def build_comparison_likelihood(cfg, *, image_data, noise_map, psf_kernel, fit_mask,
                                arc_mask, adapt_image, refined, pix2, lens, with_subhalo,
                                position_factory: Callable[..., Any] = ArcBoundingBox):
    """Both hypotheses use the same reference, never the Control posterior."""
    def shared(name, half_width, bounds):
        center = float(refined[name])
        return _uniform(name, (max(bounds[0], center - half_width), min(bounds[1], center + half_width)))

    theta_e = shared("theta_E", 0.1 * refined["theta_E"], (0.1, 5.0))
    epl = _dynamic_mass(
        EPL, theta_E=theta_e,
        gamma=(shared("gamma", 0.2, cfg.epl_gamma_range)
               if cfg.comparison_gamma_prior == "refined"
               else _uniform("gamma", cfg.epl_gamma_range)),
        e1=shared("e1_mass", 0.1, (-0.9, 0.9)), e2=shared("e2_mass", 0.1, (-0.9, 0.9)),
        center_x=shared("center_x_mass", 0.05, (-1, 1)), center_y=shared("center_y_mass", 0.05, (-1, 1)),
    )
    shear = _dynamic_mass(
        Shear, gamma1=shared("gamma1", 0.05, (-0.5, 0.5)),
        gamma2=shared("gamma2", 0.05, (-0.5, 0.5)),
    )
    mass = [epl, shear]
    positions = None
    if with_subhalo:
        positions = position_factory(arc_mask, fit_mask, cfg.dpix)
        mass.append(_dynamic_mass(
            PseudoJaffeSubhalo, b_sub=_uniform("b_sub", (0, cfg.b_sub_max)), theta_E_host=theta_e,
            center_x=_uniform(POSITION_NAMES[0], positions.x_bounds),
            center_y=_uniform(POSITION_NAMES[1], positions.y_bounds),
        ))
    center = float(pix2["log_lambda_reg"])
    width = 0.5 * np.log(10.0)
    rho = ParamU("adaptive_reg_rho", float(pix2["adaptive_reg_rho"]))
    rho.to_static()
    source = PixelizedSourceModel(
        n=cfg.nsrc, source_grid_type="mixture_cdf", mixture_cdf_config=MIXCDF_CONFIG,
        log_lambda_reg=_uniform("log_lambda_reg", (max(C_LOG_LAMBDA_BOUNDS[0], center - width),
                                                   min(C_LOG_LAMBDA_BOUNDS[1], center + width))),
        adaptive_reg_rho=rho, regularization_type=cfg.pixel_regularization_type,
        regularization_geometry="metric_energy", interpolation=resolve_source_interpolation(cfg.source_interpolation),
    )
    foreground: list[ck.Module] = list(_build_double_sersic_fixed(lens))
    phys = PhysicalModel(lens_mass=mass, source_light=[source], lens_light=foreground)
    likelihood = build_pixelized_likelihood(
        cfg, image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        phys_model=phys, mask=fit_mask, arc_mask=arc_mask, adapt_image=adapt_image,
        position_likelihood=None,
    )
    return likelihood, positions


def recovered_perturbation(likelihood, result, best, names):
    """Replay the Search solution twice, without regridding or re-solving."""
    simulator = PixelizedLensSimulator(likelihood.phys_model, likelihood.sim_obj.sim_config)
    bounds = MixtureCDFBounds(result.source_grid)

    def render(strength):
        point = {**best, "b_sub": strength}
        with ck.ActiveContext(likelihood):
            likelihood.fill_params(jnp.asarray([point[n] for n in names]))
            # Identical foreground cancels, so render only the PSF-blurred arc.
            return np.asarray(simulator.simulate(result.source_pixels, source_bbox=bounds))

    return render(best["b_sub"]) - render(0.0)


def run_comparison_stage(tag, cfg, out_dir, inputs, *, skip_done):
    if tag == "mass_control":
        n_live, n_eff = cfg.n_live_mass_control, cfg.n_eff_mass_control
    elif tag == "perturber_search":
        n_live, n_eff = cfg.n_live_perturber_search, cfg.n_eff_perturber_search
    else:
        raise ValueError(f"Unknown comparison stage: {tag}")
    likelihood, positions = build_comparison_likelihood(cfg, **inputs, with_subhalo=tag == "perturber_search")
    upstream: dict[str, Any] = {"adapt_image": array_fingerprint(inputs["adapt_image"])}
    if positions is not None:
        upstream["joint_position_prior"] = positions.metadata
        print(f"[{tag}] Position prior: {positions.metadata}")
    objective = _pixelized_objective(likelihood, n_live, n_eff, cfg, upstream=upstream)
    storage = _storage(out_dir, cfg.source_interpolation)
    payload = load_stage(storage, tag) if skip_done and (out_dir / f"stage_{tag}.pkl").exists() else None
    cached = payload is not None and matches_pixelized_objective(payload["extra"].get("objective"), objective)
    if cached and payload is not None:
        print(f"[{tag}] Reusing matched posterior.")
        stage = stage_from_payload(payload)
        best = payload["extra"]["best_sample"]
    else:
        _require_sampling_allowed(cfg, tag)
        stage, best = _run_sampler(likelihood, n_live, n_eff, tag, cfg,
                                   prior_wrapper=positions.prior_wrapper if positions else None)
    _print_summary(tag, stage)
    result, diag = _plot_pixelized_diagnostics(tag, likelihood, best, stage.param_names, cfg.dpix,
                                              out_dir / f"stage_{tag}_model.png",
                                              source_zoom=_source_zoom_settings(cfg))
    if stage.log_z is None or not np.isfinite(stage.log_z):
        raise ValueError(f"{tag}: missing or non-finite evidence")
    summary: dict[str, Any] = dict(
        n_live=n_live, n_eff=n_eff,
        log_z=float(stage.log_z), chi2=float(diag.chi2), best_sample=best,
        medians=stage.medians(), prior_edge_report=_prior_edge_diagnostics(
            stage, tag, exclude=POSITION_NAMES if positions and positions.prior_wrapper else ()),
        joint_position_prior=upstream.get("joint_position_prior"),
        objective_fingerprint=objective["fingerprint"],
    )
    if not cached:
        save_stage(storage, tag, stage.samples, stage.weights, stage.param_names, stage.log_z,
                   stage=stage, extra={**summary, "objective": objective})
    delta = None
    if positions is not None:
        delta = recovered_perturbation(likelihood, result, best, stage.param_names)
        if not cfg.replot:
            save_search_diagnostics(out_dir, stage, best, delta, inputs, cfg, positions)
    return summary, result, diag, delta


def save_search_diagnostics(out_dir, stage, best, delta, inputs, cfg, positions):
    mask = inputs["fit_mask"]
    ny, nx = mask.shape
    extent = np.array([-nx, nx, -ny, ny]) * cfg.dpix / 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, name, image in zip(axes, ("perturbation", "perturbation_snr"),
                               (delta, delta / inputs["noise_map"])):
        image = np.where(mask, np.nan, image)
        fits.writeto(out_dir / f"recovered_{name}.fits", image.astype(np.float32), overwrite=True)
        limit = max(float(np.nanmax(np.abs(image))), 1e-10)
        draw_image_panel(ax, image, extent=extent, title=name, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.scatter(*(best[n] for n in POSITION_NAMES), marker="+", color="black")
    fig.savefig(out_dir / "recovered_perturbation.png", dpi=150)
    plt.close(fig)
    x, y, b = (stage.samples[:, stage.param_names.index(n)] for n in (*POSITION_NAMES, "b_sub"))
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax.hist2d(x, y, bins=100, weights=stage.weights, range=extent.reshape(2, 2), cmap="magma")
    ax.contour(~inputs["arc_mask"], levels=[0.5], extent=extent, origin="lower", colors="cyan")
    positions.draw(ax)
    ax.scatter(*(best[n] for n in POSITION_NAMES), marker="+", color="white")
    ax.set(aspect="equal", xlabel="x (arcsec)", ylabel="y (arcsec)", title="Position posterior")
    hist.hist(b, bins=60, range=(0, cfg.b_sub_max), weights=stage.weights)
    hist.axvline(best["b_sub"], color="black", ls="--")
    hist.set(xlabel="b_sub (arcsec)", ylabel="Posterior mass per bin")
    fig.savefig(out_dir / "perturber_posterior.png", dpi=150)
    plt.close(fig)


def save_comparison(out_dir, inputs, cfg, control, search):
    """Compare best sampled reconstructions, not marginal position medians."""
    smooth, r0, d0, _ = control
    perturbed, r1, d1, delta = search
    difference = perturbed["log_z"] - smooth["log_z"]
    data, mask = inputs["image_data"], inputs["fit_mask"]
    ny, nx = mask.shape
    extent = np.array([-nx, nx, -ny, ny]) * cfg.dpix / 2
    fig, axes = plt.subplots(3, 4, figsize=(17, 12), layout="constrained")
    fig.suptitle(f"Best sampled models; conditional Δln Z = {difference:+.2f}")

    def panel(ax, values, title, *, signed=False, limit=None):
        values = np.where(mask, np.nan, values)
        if limit is None:
            limit = max(float(np.nanmax(np.abs(values))), 1e-8)
        draw_image_panel(ax, values, extent=extent, title=title, vmin=-limit if signed else 0,
                         vmax=limit, cmap="RdBu_r" if signed else "viridis")

    vmax = np.percentile(data[~mask], 99.5)
    residual_max = max(np.max(np.abs((data - np.asarray(r.model_image))[~mask])) for r in (r0, r1))
    panel(axes[0, 0], data, "Observed", limit=vmax)
    panel(axes[1, 0], data - np.asarray(d1.lens_light_image), "Search lens light subtracted")
    for i, (label, result, diag) in enumerate((("Control", r0, d0), ("Search", r1, d1))):
        model = np.asarray(result.model_image)
        panel(axes[i, 1], model, label, limit=vmax)
        panel(axes[i, 2], data - model, "Data − model", signed=True, limit=residual_max)
        panel(axes[i, 3], diag.normalized_residuals, "Residual / noise", signed=True, limit=3.5)
        _draw_source_panel(axes[2, i], result, cfg.nsrc, _source_zoom_settings(cfg), title=f'{label} source')
    panel(axes[2, 2], delta, "Fixed-source perturbation", signed=True)
    panel(axes[2, 3], delta / inputs["noise_map"], "Perturbation / noise", signed=True)
    fig.savefig(out_dir / "perturber_comparison.png", dpi=150)
    plt.close(fig)
    if cfg.replot:
        return
    report = dict(mass_control=smooth, perturber_search=perturbed, delta_log_z=difference,
                  comparison_gamma_prior=cfg.comparison_gamma_prior,
                  backend=cfg.backend, solver=cfg.solver, b_sub_max=cfg.b_sub_max,
                  evidence_logdet=cfg.evidence_logdet if cfg.backend == "operator" else "dense")
    (out_dir / "perturber_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[comparison] conditional logZ(Search) - logZ(Control) = {difference:+.3f}")


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Euclid DR1 VIS SLaM pipeline")
    lenses = sorted(d.name for d in (ROOT / 'data').glob('EUCL-DR1-L*') if d.is_dir())
    p.add_argument('--lens', required=True, choices=lenses)
    p.add_argument('--no-dr1-positions', action='store_true',
                   help='Ignore positions.json and solve positions from the fitted models')
    p.add_argument("--backend", choices=PIXEL_SOLVERS, default=PipeConfig.backend,
                   help="Backend for all pixelized stages (default: %(default)s)")
    p.add_argument("--out-dir", type=Path,
                   help="Override output/<lens>/<backend>_<dr1|auto>_positions[_annular]/")
    p.add_argument("--dpix", type=float, default=0.1, help="Pixel scale in arcsec (Euclid VIS = 0.1)")
    p.add_argument("--nsrc", type=int, default=PipeConfig.nsrc, help="Pixelized source grid side length n (n x n)")
    p.add_argument("--nsub", type=int, default=4, help="Subpixel oversampling factor")
    p.add_argument("--r-out", type=float, default=PipeConfig.r_out,
                   help="Image-centered fit radius in arcsec (default: %(default)s)")
    p.add_argument('--arc-mask', choices=('physics', 'annular'), default='annular',
                   help='Arc mask method (default: %(default)s)')
    p.add_argument('--arc-snr-threshold', type=float, default=3.0)
    p.add_argument('--arc-position-tolerance', type=float, default=0.2, help='Arcsec')
    p.add_argument('--arc-padding', type=float, default=0.1, help='Arcsec per annulus edge (default: %(default)s)')
    p.add_argument("--pixel-solver", help="Dense: cholesky (default), nnls; operator: pcg (default), pnpg, schur_apg")
    op = p.add_argument_group("operator only")
    op.add_argument("--pixel-preconditioner", choices=("gmg", "block"), dest="pixel_preconditioner_type")
    op.add_argument("--pixel-block-size", type=int)
    op.add_argument("--evidence-logdet", choices=("block", "overlap"))
    op.add_argument("--evidence-block-size", type=int)
    p.add_argument("--source-interpolation", choices=("bilinear", "cubic_hermite"), default=None)
    p.add_argument("--source-zoom", choices=("auto", "full"), default=PipeConfig.source_zoom,
                   help="Pixelized source-plane panel: auto zoom on the source or full grid (default: %(default)s)")
    p.add_argument("--source-zoom-box", nargs=4, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                   default=None,
                   help="Manual source-plane zoom box in arcsec (overrides auto quantile zoom)")
    p.add_argument("--source-zoom-quantile", type=float, default=PipeConfig.source_zoom_quantile,
                   help="Marginal flux fraction after the 3%% peak brightness cut (default: %(default)s)")
    p.add_argument("--source-zoom-min-span", type=float, default=PipeConfig.source_zoom_min_span,
                   help="Minimum auto zoom box width/height in arcsec (default: %(default)s)")
    p.add_argument("--free-n2", action="store_true",
                   help="Free the inner Sersic index n_2 in [0.5, 5.0] in Lens-Light")
    p.add_argument("--vectorized-chunk-size", type=int, default=4,
                   help="Vectorized chunk size for pixelized sampling (default: 4)")
    p.add_argument("--skip-done", action="store_true", help="Reuse completed stage checkpoints")
    p.add_argument("--comparison-gamma-prior", choices=("wide", "refined"),
                   default=PipeConfig.comparison_gamma_prior,
                   help="Gamma in both final fits: full EPL range or Refine-Mass median +/- 0.2")
    p.add_argument("--b-sub-max", type=float, default=PipeConfig.b_sub_max)
    p.add_argument("--mass-control-n-live", type=int, default=PipeConfig.n_live_mass_control)
    p.add_argument("--mass-control-n-eff", type=int, default=PipeConfig.n_eff_mass_control)
    p.add_argument("--perturber-search-n-live", type=int, default=PipeConfig.n_live_perturber_search)
    p.add_argument("--perturber-search-n-eff", type=int, default=PipeConfig.n_eff_perturber_search)
    p.add_argument("--stop-after", choices=STAGE_ORDER, default="refine-mass",
                   help="Stop after the named stage (default: %(default)s)")
    p.add_argument('--replot', action='store_true',
                   help='Redraw pixelized model PNGs from matching checkpoints only; never sample')
    args = p.parse_args()
    if args.replot:
        args.skip_done = True
        if args.stop_after in ('init-mass', 'arc-mask'):
            p.error('--replot requires --stop-after pix-src-1 or later')
    args.data_dir = ROOT / 'data' / args.lens
    if args.pixel_solver is not None and args.pixel_solver not in PIXEL_SOLVERS[args.backend]:
        p.error(f"--backend {args.backend} requires --pixel-solver in {PIXEL_SOLVERS[args.backend]}")
    for name in ("pixel_preconditioner_type", "pixel_block_size", "evidence_logdet", "evidence_block_size"):
        if getattr(args, name) is None:
            setattr(args, name, getattr(PipeConfig, name))
        elif args.backend != "operator":
            p.error(f"--{name.removesuffix('_type').replace('_', '-')} requires --backend operator")
    if args.source_zoom_box is not None:
        box = tuple(float(v) for v in args.source_zoom_box)
        if (not all(np.isfinite(box)) or box[0] >= box[1] or box[2] >= box[3]):
            p.error("--source-zoom-box requires finite XMIN XMAX YMIN YMAX with XMIN < XMAX and YMIN < YMAX")
        if args.source_zoom == "full":
            p.error("--source-zoom-box cannot be combined with --source-zoom full")
        args.source_zoom_box = box
    if not np.isfinite(args.source_zoom_quantile) or not 0.0 < args.source_zoom_quantile < 1.0:
        p.error("--source-zoom-quantile must be in (0, 1)")
    if not np.isfinite(args.source_zoom_min_span) or args.source_zoom_min_span <= 0.0:
        p.error("--source-zoom-min-span must be finite and positive")
    args.annular_settings = None
    if args.arc_mask == 'annular':
        args.annular_settings = dict(snr_threshold=args.arc_snr_threshold,
                                     position_tolerance=args.arc_position_tolerance,
                                     radial_padding=args.arc_padding)
        if (not all(np.isfinite(v) for v in args.annular_settings.values())
                or args.arc_snr_threshold <= 0 or min(args.arc_position_tolerance, args.arc_padding) < 0):
            p.error('Annular settings must be finite, with positive S/N and nonnegative tolerance and padding')
    if args.out_dir is None:
        mode = 'auto' if args.no_dr1_positions else 'dr1'
        suffix = '_annular' if args.arc_mask == 'annular' else ''
        args.out_dir = ROOT / 'output' / args.lens / f'{args.backend}_{mode}_positions{suffix}'
    return args


def main(*, position_factory: Callable[..., Any] = ArcBoundingBox) -> None:
    args = parse_args()
    if args.pixel_block_size < 1 or args.evidence_block_size < 1:
        raise SystemExit("Block widths must be positive integers.")
    if not np.isfinite(args.dpix) or args.dpix <= 0.0:
        raise SystemExit("--dpix must be finite and positive.")
    if args.vectorized_chunk_size < 1:
        raise SystemExit("--vectorized-chunk-size must be positive.")

    out_dir = args.out_dir
    if args.replot and not out_dir.is_dir():
        raise SystemExit(f'--replot: missing output directory: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    source_interpolation = resolve_stage_source_interpolation(
        out_dir, STAGE_TAGS, requested=args.source_interpolation, resume=args.skip_done,
    )
    cfg = PipeConfig(
        dpix=args.dpix,
        dr1_positions=None if args.no_dr1_positions else load_positions(args.data_dir),
        nsub=args.nsub,
        nsub_pix=args.nsub,
        nsrc=args.nsrc,
        r_out=args.r_out,
        annular_settings=args.annular_settings,
        source_interpolation=source_interpolation,
        replot=args.replot,
        source_zoom=args.source_zoom,
        source_zoom_box=args.source_zoom_box,
        source_zoom_quantile=args.source_zoom_quantile,
        source_zoom_min_span=args.source_zoom_min_span,
        backend=args.backend,
        pixel_solver_type=args.pixel_solver,
        pixel_preconditioner_type=args.pixel_preconditioner_type,
        pixel_block_size=args.pixel_block_size,
        evidence_logdet=args.evidence_logdet,
        evidence_block_size=args.evidence_block_size,
        vectorized_chunk_size=args.vectorized_chunk_size,
        free_n2=args.free_n2, b_sub_max=args.b_sub_max,
        comparison_gamma_prior=args.comparison_gamma_prior,
        n_live_mass_control=args.mass_control_n_live, n_eff_mass_control=args.mass_control_n_eff,
        n_live_perturber_search=args.perturber_search_n_live,
        n_eff_perturber_search=args.perturber_search_n_eff,
    )

    print(f"[pipeline] Pixel backend={cfg.backend}, solver={cfg.solver}, output={out_dir}")
    if not np.isfinite(cfg.r_out) or cfg.r_out <= 0.0:
        raise SystemExit("Outer fit radius must be finite and positive.")
    image_data, noise_map, psf_kernel, contaminant_mask = load_lens_data(args.data_dir, cfg.dpix)
    fit_mask = make_circular_mask(image_data.shape, cfg.dpix, cfg.r_out) | contaminant_mask
    if fit_mask.all():
        raise SystemExit("No fitted pixels remain after aperture and contaminant masking.")
    print(f"[pipeline] Fit radius r_out={cfg.r_out:.3f}\" ({int((~fit_mask).sum())} active pixels)")

    t_start = time.time()
    print('[pipeline] Positions:', cfg.dr1_positions or 'automatic')
    stage_init, medians_init, best_init, lens_light_init, source_light_init = run_init_mass(
        image_data, noise_map, psf_kernel, fit_mask, out_dir, cfg,
        skip_done=args.skip_done,
    )
    if not cfg.replot and cfg.dr1_positions is not None:
        position_diagnostic(out_dir, 'init_mass', image_data, cfg, best_init, cfg.dr1_positions)
    if args.stop_after == "init-mass":
        return

    stage_b_meta = run_arc_mask(
        image_data, noise_map, psf_kernel, lens_light_init, stage_init, medians_init,
        source_light_init, fit_mask, out_dir, cfg, skip_done=args.skip_done,
    )
    if not cfg.replot and cfg.dr1_positions is None:
        position_diagnostic(out_dir, 'init_mass', image_data, cfg, best_init,
                            stage_b_meta['position_likelihood_pix1'])
    if args.stop_after == "arc-mask":
        return

    arc_mask = np.asarray(fits.getdata(out_dir / "stage_arc_mask.fits", 0), dtype=bool)
    lens_sub_init = (
        np.asarray(image_data, dtype=np.float64) - np.asarray(lens_light_init, dtype=np.float64)
    )

    stage_pix1, medians_pix1, arc_model_pix1, source_peak_pix1 = run_pix_src_1(
        lens_sub_init, noise_map, psf_kernel, arc_mask, stage_init, medians_init,
        source_light_init, stage_b_meta, out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "pix-src-1":
        return

    _stage_pix2, medians_pix2 = run_pix_src_2(
        lens_sub_init, noise_map, psf_kernel, arc_mask, medians_pix1,
        arc_model_pix1, out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "pix-src-2":
        return

    _stage_lens, medians_lens, model_lens_lens, model_source_lens, _lens_amps = run_lens_light(
        image_data, noise_map, psf_kernel, fit_mask, arc_mask,
        medians_init, medians_pix1, medians_pix2, arc_model_pix1,
        out_dir, cfg, skip_done=args.skip_done,
    )
    if args.stop_after == "lens-light":
        return

    _stage_refine, summary_refine = run_refine_mass(
        image_data, noise_map, psf_kernel, fit_mask, arc_mask,
        stage_pix1, medians_pix1, medians_pix2, source_peak_pix1,
        medians_lens, model_lens_lens, model_source_lens, arc_model_pix1,
        stage_b_meta, out_dir, cfg, skip_done=args.skip_done,
    )
    if not cfg.replot:
        position_diagnostic(out_dir, 'refine_mass', image_data, cfg, summary_refine['medians'],
                            summary_refine['position_likelihood'])
    if args.stop_after != "refine-mass":
        inputs = dict(image_data=image_data, psf_kernel=psf_kernel, fit_mask=fit_mask,
                      noise_map=np.asarray(fits.getdata(out_dir / "stage_refine_mass_noise_map.fits"), dtype=float),
                      arc_mask=arc_mask, adapt_image=arc_model_pix1, refined=summary_refine["medians"],
                      pix2=medians_pix2, lens=medians_lens)
        control = run_comparison_stage("mass_control", cfg, out_dir, inputs, skip_done=args.skip_done)
        if args.stop_after == "perturber-search":
            search = run_comparison_stage("perturber_search", cfg, out_dir,
                                          dict(inputs, position_factory=position_factory), skip_done=args.skip_done)
            save_comparison(out_dir, inputs, cfg, control, search)
    print("\n" + "=" * 66)
    print(f" Pipeline complete in {time.time() - t_start:.1f} s")
    print(f" Refine-Mass posterior medians: {summary_refine['medians']}")
    print("=" * 66)


if __name__ == "__main__":
    main()
