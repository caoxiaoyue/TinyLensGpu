"""
Adaptive-regularization inference pipeline for the pix_src_pipe demo (Bspline light models).

Stage a  : SIE + shear + Bspline lens light + Bspline source light (uniform priors)
Stage b  : build an arc feature mask from stage-A residuals
Stage l  : arc-masked Bspline lens light refinement (Gaussian priors from stage a)
Stage m0 : SIE + shear + uniform pixelized source — GPU grid search for
            evidence-best lambda_reg on lens-subtracted image
Stage m1 : EPL + shear + non-adaptive pixelized source — Nautilus sampling
            of mass parameters on lens-subtracted image with lambda_reg constrained around stage-M0,
            then exports the S1 reference arc and fitted source grid
Stage m2 : fixed EPL + shear + adaptive pixelized source — Nautilus sampling
            of log_lambda_reg and adaptive_reg_rho only, on lens-subtracted image
Stage m3 : EPL + shear + adaptive pixelized source — Nautilus nested sampling
            with source-reg hyperparameters fixed from stage-M2 medians

Each stage pickles its posterior samples/weights to
``output/stage_{a,l,m0,m1,m2,m3}.pkl`` and is re-runnable via ``--skip-done``.
"""

from __future__ import annotations

import argparse
import os
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

os.chdir(Path(__file__).parent)

import jax
jax.config.update("jax_default_matmul_precision", "float32")

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from nautilus import Sampler

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.example_support import (
    SamplingConfig,
    StageStorageConfig,
    run_sampling,
    save_stage,
    load_stage,
    stage_from_payload,
    draw_image_panel,
    adapt_image_kwargs,
    export_source_package,
    pixelized_objective_provenance,
    require_reference_observation,
    require_valid_reconstruction,
    validate_source_package,
    resolve_source_interpolation,
    resolve_stage_source_interpolation,
)
from TinyLensGpu.example_support.pixelized_stage_cache import (
    load_pixelized_checkpoint,
    matching_pixelized_checkpoint,
    pixelized_stage_identity,
    plot_cached_pixelized_stage,
    recover_pixelized_producer,
)
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.ObservationModel import PointSourceProbModel
from TinyLensGpu.ObservationModel.LensImage.inversion_result import InvalidReconstructionError
from TinyLensGpu.ObservationModel.LensImage.parametric_image_model import ImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import PixelizedImageProbModelOperator
from TinyLensGpu.PhysicalModel import (
    PhysicalModel,
    PixelizedSourceModel,
    Shear,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import build_bspline_multipole_set
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Mass import SIE, EPL
from TinyLensGpu.utils import load_lens_data
from TinyLensGpu.utils.misc import arc_mask_from, weighted_quantile
from TinyLensGpu.visualizer import plot_model_results, overlay_critical_and_caustics

from TinyLensGpu.Inference import StagePosterior

import caskade as ck

# ------------------------------------------------------------------ #
NSRC = 30
DPIX = 0.05
NSUB = 4
NSUB_PIX = 4
MASK_RADIUS = 2.5
ADAPTIVE_REG_RHO = 2.0
ADAPTIVE_REG_RHO_PRIOR_MAX = 8.0
PIXEL_REGULARIZATION_TYPE = "first-order"
SOURCE_BBOX_PADDING = 0.30
PNPG_MAX_ITER = 1000
PNPG_RTOL = 2.0e-2
PNPG_POWER_ITER = 20
SOLVER_TYPE = "pcg"
OUT_DIR = Path("output")
DATA_DIR = Path("data")


# ------------------------------------------------------------------ #
def _run_sampler(likelihood, n_live: int, n_eff: int, tag: str, vectorized: bool = True):
    return run_sampling(
        likelihood,
        SamplingConfig(n_live=n_live, n_eff=n_eff, vectorized=vectorized,
                       n_batch=100 if vectorized else None),
        tag=tag, sampler_factory=Sampler,
    )


def _dump_stage(
    tag: str, samples, weights, param_names, log_z, extra=None, stage=None,
    *, source_interpolation=None,
):
    save_stage(StageStorageConfig(output_dir=OUT_DIR, include_schema=True, source_interpolation=source_interpolation),
               tag, samples, weights, param_names, log_z, extra=extra, stage=stage)


def _load_stage(tag: str, *, source_interpolation=None):
    return load_stage(StageStorageConfig(output_dir=OUT_DIR, include_schema=True, source_interpolation=source_interpolation), tag)


def _stage_from_payload(payload):
    return stage_from_payload(payload)


def _print_summary(tag, samples, weights, param_names):
    print(f"\n[{tag}] Posterior summary:")
    q = np.array([0.16, 0.5, 0.84])
    for i, n in enumerate(param_names):
        qs = weighted_quantile(np.asarray(samples[:, i]), weights, q)
        print(f"    {n:25s} = {float(qs[1]):+.4f} ({float(qs[0])-float(qs[1]):+.4f}, {float(qs[2])-float(qs[1]):+.4f})")


# ------------------------------------------------------------------ #
def _make_circular_mask(image_shape, dpix, radius_arcsec=3.5):
    ny, nx = image_shape; y = (np.arange(ny)-(ny-1)/2)*dpix; x = (np.arange(nx)-(nx-1)/2)*dpix
    yy, xx = np.meshgrid(y, x, indexing="ij"); return (xx**2+yy**2) > radius_arcsec**2






def _validate_source_package(source_package, *, require_regularization=False):
    return validate_source_package(
        source_package, expected_n=NSRC, rho=ADAPTIVE_REG_RHO,
        require_regularization=require_regularization, check_axes=True,
    )


def _pnpg_kwargs():
    return dict(pnpg_max_iter=PNPG_MAX_ITER, pnpg_rtol=PNPG_RTOL, pnpg_power_iter=PNPG_POWER_ITER)


def _fixed_source_kwargs(source_package):
    return adapt_image_kwargs(source_package, expected_n=NSRC)


def _reg_hyperparams_from_payload(sp, tag):
    medians=sp.get("extra",{}).get("medians")
    if not medians: raise KeyError(f"stage-{tag.upper()} payload missing medians")
    required=("log_lambda_reg","adaptive_reg_rho")
    missing=[n for n in required if n not in medians]
    if missing: raise KeyError(f"stage-{tag.upper()} medians missing: "+", ".join(missing))
    return {n:float(medians[n]) for n in required}


def _reg_hyperparams_from_m2_payload(sp): return _reg_hyperparams_from_payload(sp,"m2")


def _format_reg_hyperparams(rh):
    return f"lambda={float(jnp.exp(rh['log_lambda_reg'])):.4e}, rho={rh['adaptive_reg_rho']:.4f}"


def _valid_log_evidence(values) -> np.ndarray:
    v=np.asarray(values,dtype=np.float64); return np.isfinite(v)&(v>-1.0e9)


def _solve_pixel_source_for_package(likelihood, medians, param_names):
    return export_source_package(
        likelihood, medians, param_names, n=NSRC,
        context="exporting the stage source reference",
        record_adapt_image=True,
    )


# ------------------------------------------------------------------ #
# Stage A — SIE + shear + Bspline lens light + Bspline source light
# ------------------------------------------------------------------ #
def build_stage_a_likelihood(image_data, noise_map, psf_kernel, mask=None):
    sie = SIE(
        theta_E=ParamU("theta_E",1.5,prior_type="uniform",prior_settings=[0.5,2.5],limits=[0.0,5.0]),
        e1=ParamU("e1_mass",0.0,prior_type="gaussian",prior_settings=[0.0,0.3],limits=[-1.0,1.0]),
        e2=ParamU("e2_mass",0.0,prior_type="gaussian",prior_settings=[0.0,0.3],limits=[-1.0,1.0]),
        center_x=ParamU("center_x_mass",0.0,prior_type="gaussian",prior_settings=[0.0,0.1],limits=[-1.0,1.0]),
        center_y=ParamU("center_y_mass",0.0,prior_type="gaussian",prior_settings=[0.0,0.1],limits=[-1.0,1.0]),
    )
    shear = Shear(
        gamma1=ParamU("gamma1",0.0,prior_type="uniform",prior_settings=[-0.2,0.2],limits=[-0.5,0.5]),
        gamma2=ParamU("gamma2",0.0,prior_type="uniform",prior_settings=[-0.2,0.2],limits=[-0.5,0.5]),
    )
    for p in (sie.theta_E,sie.e1,sie.e2,sie.center_x,sie.center_y,shear.gamma1,shear.gamma2): p.to_dynamic()

    # Bspline source
    cx_s=ParamU("center_x_src",0.0,prior_type="gaussian",prior_settings=[0.0,0.5],limits=[-3.0,3.0])
    cy_s=ParamU("center_y_src",0.0,prior_type="gaussian",prior_settings=[0.0,0.5],limits=[-3.0,3.0])
    e1_s=ParamU("e1_src",0.0,prior_type="gaussian",prior_settings=[0.0,0.3],limits=[-1.0,1.0])
    e2_s=ParamU("e2_src",0.0,prior_type="gaussian",prior_settings=[0.0,0.3],limits=[-1.0,1.0])
    source_bspline=build_bspline_multipole_set(dpix=DPIX,r_min=0.001,r_max=1.0,n_radial=20,ntheta=[0],degree=3,
                                                center_x=cx_s,center_y=cy_s,e1=e1_s,e2=e2_s,mask=None)
    cx_s.to_dynamic(); cy_s.to_dynamic(); e1_s.to_dynamic(); e2_s.to_dynamic()

    # Bspline lens light
    cx_l=ParamU("center_x_lens",0.0,prior_type="gaussian",prior_settings=[0.0,0.1],limits=[-1.0,1.0])
    cy_l=ParamU("center_y_lens",0.0,prior_type="gaussian",prior_settings=[0.0,0.1],limits=[-1.0,1.0])
    e1_l=ParamU("e1_lens",0.0,prior_type="gaussian",prior_settings=[0.0,0.3],limits=[-1.0,1.0])
    e2_l=ParamU("e2_lens",0.0,prior_type="gaussian",prior_settings=[0.0,0.3],limits=[-1.0,1.0])
    lens_bspline=build_bspline_multipole_set(dpix=DPIX,r_min=0.001,r_max=2.5,n_radial=20,ntheta=[0],degree=3,
                                              center_x=cx_l,center_y=cy_l,e1=e1_l,e2=e2_l,mask=None)
    cx_l.to_dynamic(); cy_l.to_dynamic(); e1_l.to_dynamic(); e2_l.to_dynamic()

    phys=PhysicalModel(lens_mass=[sie,shear],source_light=source_bspline,lens_light=lens_bspline)
    return ImageProbModel(image_data=image_data,noise_map=noise_map,psf_kernel=psf_kernel,
                           dpix=DPIX,nsub=NSUB,phys_model=phys,use_linear=True,solver_type="normal",mask=mask)


def run_stage_a(image_data, noise_map, psf_kernel, circular_mask=None, *, source_interpolation=None):
    OUT_DIR.mkdir(exist_ok=True)
    print("\n"+"="*60); print(" Stage A : SIE + shear + Bspline lens light + Bspline source light"); print("="*60)
    t0=time.time()
    likelihood=build_stage_a_likelihood(image_data,noise_map,psf_kernel,mask=circular_mask)
    stage=_run_sampler(likelihood,n_live=200,n_eff=2000,tag="stage-A",vectorized=True)
    t1=time.time()
    samples,weights,names,logz=stage.samples,stage.weights,stage.param_names,stage.log_z
    _print_summary("stage-A",samples,weights,names); print(f"[stage-A] time taken: {t1-t0:.2f} seconds")
    medians=stage.medians(); q50=[medians[n] for n in names]
    likelihood.set_values(q50)
    fwd=likelihood.forward_model(use_linear=True,return_intensity=True,ret_each_plane=True,
                                  image_map=likelihood.image_data,noise_map=likelihood.noise_map)
    lens_image_model=np.asarray(fwd[1])
    _dump_stage("a",samples,weights,names,logz,
                extra=dict(medians=medians,lens_light_model=lens_image_model,time_taken=t1-t0),stage=stage, source_interpolation=resolve_source_interpolation(source_interpolation))
    try:
        plot_model_results(likelihood,jnp.asarray(q50),save_path=str(OUT_DIR/"stage_a_model.png"),
                          title="Stage A : Bspline lens+source",show_critical_lines=True,show_caustics=True)
    except Exception as err: print(f"[stage-A] plotting failed (non-fatal): {err}")
    return stage,medians,lens_image_model


# ------------------------------------------------------------------ #
# Stage B
# ------------------------------------------------------------------ #
def run_stage_b(image_data, noise_map, lens_light_model, circular_mask=None):
    print("\n"+"="*60); print(" Stage B : build arc feature mask from stage-A residuals"); print("="*60)
    residual=image_data-lens_light_model; snr_map=residual/noise_map
    arc_mask=arc_mask_from(snr_map,threshold=3.0,ignor_size=25,ext_size=5,close_size=3)
    feature_mask=arc_mask
    if circular_mask is not None: feature_mask=feature_mask|circular_mask
    print(f"[stage-B] arc pixels kept = {int((~feature_mask).sum())} / {feature_mask.size}")
    DATA_DIR.mkdir(exist_ok=True); fits.writeto(DATA_DIR/"feature_mask.fits",feature_mask.astype(np.uint8),overwrite=True)
    ny,nx=image_data.shape; ext=[-nx*DPIX/2,nx*DPIX/2,-ny*DPIX/2,ny*DPIX/2]
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    axes[0].imshow(residual,origin="lower",extent=ext,cmap="viridis"); axes[0].set_title("residual = image - stage-A lens light")
    axes[1].imshow(snr_map,origin="lower",extent=ext,cmap="viridis",vmin=-3,vmax=np.nanpercentile(snr_map,99.5))
    axes[1].set_title("S/N map + arc mask boundary")
    axes[1].contour(~feature_mask,levels=[0.5],origin="lower",extent=ext,colors="red",linewidths=1.5)
    plt.tight_layout(); OUT_DIR.mkdir(exist_ok=True)
    plt.savefig(OUT_DIR/"stage_b_mask.png",dpi=120,bbox_inches="tight"); plt.close(fig)
    return feature_mask


# ------------------------------------------------------------------ #
# Stage L — arc-masked Bspline lens light refinement
# ------------------------------------------------------------------ #
def build_stage_l_likelihood(image_data, noise_map, psf_kernel, feature_mask,
                               stage_a: StagePosterior, circular_mask=None):
    cx_l=stage_a.gaussian("center_x_lens",model="Gaussian",attr="center_x",limits=[-1.0,1.0])
    cy_l=stage_a.gaussian("center_y_lens",model="Gaussian",attr="center_y",limits=[-1.0,1.0])
    e1_l=stage_a.gaussian("e1_lens",model="Gaussian",attr="e1",limits=[-1.0,1.0])
    e2_l=stage_a.gaussian("e2_lens",model="Gaussian",attr="e2",limits=[-1.0,1.0])
    lens_bspline=build_bspline_multipole_set(dpix=DPIX,r_min=0.01,r_max=2.5,n_radial=15,ntheta=[0],degree=3,
                                              center_x=cx_l,center_y=cy_l,e1=e1_l,e2=e2_l,mask=None)
    cx_l.to_dynamic(); cy_l.to_dynamic(); e1_l.to_dynamic(); e2_l.to_dynamic()
    noise_map_soft=np.array(noise_map,copy=True); noise_map_soft[~feature_mask]*=1000.0
    phys=PhysicalModel(lens_mass=[],source_light=[],lens_light=lens_bspline)
    return ImageProbModel(image_data=image_data,noise_map=noise_map_soft,psf_kernel=psf_kernel,
                           dpix=DPIX,nsub=NSUB,phys_model=phys,use_linear=True,solver_type="normal",mask=circular_mask)


def run_stage_l(image_data, noise_map, psf_kernel, feature_mask,
                stage_a: StagePosterior, circular_mask=None, *, source_interpolation=None):
    print("\n"+"="*60); print(" Stage L : arc-masked Bspline lens light refinement"); print("="*60)
    t0=time.time()
    na=int((~feature_mask).sum()); nn=feature_mask.size-na
    print(f"[stage-L] arc pixels excluded     = {na}    / {feature_mask.size}")
    print(f"[stage-L] lens-light pixels kept  = {nn} / {feature_mask.size}")
    likelihood=build_stage_l_likelihood(image_data,noise_map,psf_kernel,feature_mask,stage_a,circular_mask=circular_mask)
    stage=_run_sampler(likelihood,n_live=200,n_eff=800,tag="stage-L",vectorized=True)
    t1=time.time()
    samples,weights,names,logz=stage.samples,stage.weights,stage.param_names,stage.log_z
    _print_summary("stage-L",samples,weights,names); print(f"[stage-L] time taken: {t1-t0:.2f} seconds")
    medians=stage.medians(); q50=[medians[n] for n in names]
    likelihood.set_values(q50)
    fwd=likelihood.forward_model(use_linear=True,return_intensity=True,ret_each_plane=True,
                                  image_map=likelihood.image_data,noise_map=likelihood.noise_map)
    lens_image_model=np.asarray(fwd[1])
    _dump_stage("l",samples,weights,names,logz,
                extra=dict(medians=medians,lens_light_model=lens_image_model,time_taken=t1-t0),stage=stage, source_interpolation=resolve_source_interpolation(source_interpolation))
    try:
        plot_model_results(likelihood,jnp.asarray(q50),save_path=str(OUT_DIR/"stage_l_model.png"),
                          title="Stage L : arc-masked Bspline lens light")
    except Exception as err: print(f"[stage-L] plotting failed (non-fatal): {err}")
    try:
        llt=np.asarray(fits.getdata(DATA_DIR/"lens_light_true.fits")); diff=llt-lens_image_model; dn=diff/noise_map
        npix=image_data.shape[0]; ext=[-npix*DPIX/2,npix*DPIX/2,-npix*DPIX/2,npix*DPIX/2]
        fig,axes=plt.subplots(1,4,figsize=(18,4.2))
        for ax,img,title,kw in [
            (axes[0],llt,"True lens light (X)",dict(vmin=0,cmap="viridis")),
            (axes[1],lens_image_model,"Fitted lens light (M)",dict(vmin=0,cmap="viridis")),
            (axes[2],diff,"Residual (X - M)",dict(cmap="RdBu_r")),
            (axes[3],dn,"(X - M) / noise",dict(vmin=-3,vmax=3,cmap="RdBu_r")),
        ]:
            im=ax.imshow(img,origin="lower",extent=ext,**kw); ax.set_title(title,fontsize=11)
            ax.set_xlabel("arcsec"); plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
        axes[0].set_ylabel("arcsec"); plt.suptitle("Stage L : lens light diagnostic",fontsize=11)
        plt.tight_layout(); plt.savefig(OUT_DIR/"stage_l_diagnostic.png",dpi=120,bbox_inches="tight"); plt.close(fig)
        print(f"[stage-L] diagnostic plot saved to {OUT_DIR/'stage_l_diagnostic.png'}")
    except Exception as err: print(f"[stage-L] diagnostic plot failed (non-fatal): {err}")
    return stage,medians,lens_image_model


# ------------------------------------------------------------------ #
# Position likelihood
# ------------------------------------------------------------------ #
def _position_likelihood_from_stage_a(medians_a):
    required=("theta_E","e1_mass","e2_mass","center_x_mass","center_y_mass","gamma1","gamma2","center_x_src","center_y_src")
    missing=[k for k in required if k not in medians_a]
    if missing: raise KeyError("Stage-A medians missing: "+", ".join(missing))
    mass=PhysicalModel(lens_mass=[SIE(theta_E=float(medians_a["theta_E"]),e1=float(medians_a["e1_mass"]),
                                       e2=float(medians_a["e2_mass"]),center_x=float(medians_a["center_x_mass"]),
                                       center_y=float(medians_a["center_y_mass"])),
                                   Shear(gamma1=float(medians_a["gamma1"]),gamma2=float(medians_a["gamma2"]))],
                        source_light=[],lens_light=[])
    solver=PointSourceProbModel(phys_model=mass,observed_positions=[[0.0,0.0]],position_sigma=[0.01],
                                 source_x=float(medians_a["center_x_src"]),source_y=float(medians_a["center_y_src"]),
                                 source_position_fixed=True,solver="optimization",
                                 solver_config={"initial_range":3.0,"n_x":200,"n_y":200,"k_keep":30,"num_iters":20,"tolerance":5.0e-4,"cluster_tol":0.08})
    ip,_=solver.solve_image_positions(); ip=np.asarray(ip,dtype=np.float64)
    if ip.ndim!=2 or ip.shape[1]!=2: raise RuntimeError(f"Invalid image_positions shape={ip.shape}")
    if ip.shape[0]<2: raise RuntimeError("Fewer than 2 lensed image positions")
    print(f"[pos-like] solved {ip.shape[0]} lensed image positions from stage-A medians")
    for p in ip: print(f"    ({p[0]:+.4f}, {p[1]:+.4f})")
    return dict(positions=ip.tolist(),threshold_arcsec=0.3,min_log_like=-1.0e10)


# ------------------------------------------------------------------ #
# Mass helpers
# ------------------------------------------------------------------ #
def _sie_mass_from_stage_a(stage_a):
    return (SIE(theta_E=stage_a.fixed("theta_E"),e1=stage_a.fixed("e1_mass"),e2=stage_a.fixed("e2_mass"),
                center_x=stage_a.fixed("center_x_mass"),center_y=stage_a.fixed("center_y_mass")),
            Shear(gamma1=stage_a.fixed("gamma1"),gamma2=stage_a.fixed("gamma2")))


def _epl_mass_from_stage(stage):
    te=stage.gaussian("theta_E",model="EPL",attr="theta_E",limits=[0.0,5.0])
    e1m=stage.gaussian("e1_mass",model="EPL",attr="e1",limits=[-1.0,1.0])
    e2m=stage.gaussian("e2_mass",model="EPL",attr="e2",limits=[-1.0,1.0])
    cx=stage.gaussian("center_x_mass",model="EPL",attr="center_x",limits=[-1.0,1.0])
    cy=stage.gaussian("center_y_mass",model="EPL",attr="center_y",limits=[-1.0,1.0])
    gamma=ParamU("gamma",2.0,prior_type="uniform",prior_settings=[1.0,3.0],limits=[1.0,3.0])
    epl=EPL(theta_E=te,gamma=gamma,e1=e1m,e2=e2m,center_x=cx,center_y=cy); epl.gamma.to_dynamic()
    return epl,Shear(gamma1=stage.gaussian("gamma1",model="Shear",attr="gamma1",limits=[-0.5,0.5]),
                      gamma2=stage.gaussian("gamma2",model="Shear",attr="gamma2",limits=[-0.5,0.5]))


def _epl_mass_from_medians(medians):
    required=("theta_E","gamma","e1_mass","e2_mass","center_x_mass","center_y_mass","gamma1","gamma2")
    missing=[n for n in required if n not in medians]
    if missing: raise KeyError("EPL medians missing: "+", ".join(missing))
    epl=EPL(theta_E=ParamU("theta_E",float(medians["theta_E"])),gamma=ParamU("gamma",float(medians["gamma"])),
            e1=ParamU("e1_mass",float(medians["e1_mass"])),e2=ParamU("e2_mass",float(medians["e2_mass"])),
            center_x=ParamU("center_x_mass",float(medians["center_x_mass"])),center_y=ParamU("center_y_mass",float(medians["center_y_mass"])))
    for p in (epl.theta_E,epl.gamma,epl.e1,epl.e2,epl.center_x,epl.center_y): p.to_static()
    shear=Shear(gamma1=ParamU("gamma1",float(medians["gamma1"])),gamma2=ParamU("gamma2",float(medians["gamma2"])))
    shear.gamma1.to_static(); shear.gamma2.to_static()
    return epl,shear


# ------------------------------------------------------------------ #
# _plot_pix_stage
# ------------------------------------------------------------------ #
def _plot_pix_stage(tag,likelihood,medians,param_names,save_path):
    q50=[medians[n] for n in param_names]
    result, diagnostics = likelihood.evaluate_with_diagnostics(
        jnp.asarray(q50), include_effective_dof=True,
    )
    require_valid_reconstruction(result, diagnostics, context=f"plotting {tag}")
    idata = np.asarray(likelihood.image_data)
    mask = ~np.asarray(likelihood.unmask, dtype=bool)
    xmin, xmax, ymin, ymax = result.source_bbox
    mi = np.asarray(result.model_image)
    rn = np.asarray(diagnostics.normalized_residuals)
    chi2 = diagnostics.chi2
    Neff = diagnostics.effective_parameters
    dof = diagnostics.residual_dof
    chi2_nu = diagnostics.reduced_chi2
    lv = diagnostics.lambda_reg
    rv = diagnostics.adaptive_reg_rho
    n = likelihood.phys_model.source_light[0].n
    si = np.asarray(result.source_pixels).reshape(n, n)
    sci = np.asarray(diagnostics.regularization_scale)
    hpp = diagnostics.position is not None
    if hpp:
        position = diagnostics.position
        print(f"[{tag}] Position likelihood penalty: {position.penalty:.4e}")
        print(f"[{tag}] Maximum source-plane separation of marked images: {position.max_separation:.4e} arcsec")
        bXn, bYn = np.asarray(position.source_positions).T
        pxn, pyn = np.asarray(position.image_positions).T
    npix=idata.shape[0]
    ext_i=[-npix*DPIX/2,npix*DPIX/2,-npix*DPIX/2,npix*DPIX/2]
    ext_s=[float(xmin),float(xmax),float(ymin),float(ymax)]
    vmax=np.nanpercentile(idata[~mask],99.5)
    fig,axes=plt.subplots(1,5,figsize=(21,4.2))
    ru,cu=np.where(~mask); pad=3
    rmin=max(ru.min()-pad,0); rmax=min(ru.max()+pad,npix-1); cmin=max(cu.min()-pad,0); cmax=min(cu.max()+pad,npix-1)
    xl=(-npix*DPIX/2+cmin*DPIX,-npix*DPIX/2+(cmax+1)*DPIX); yl=(-npix*DPIX/2+rmin*DPIX,-npix*DPIX/2+(rmax+1)*DPIX)
    for ax,img,title,kw in [
        (axes[0],idata,"Data (lens-subtracted)",dict(vmin=0,vmax=vmax,cmap="viridis")),
        (axes[1],mi,"Model image",dict(vmin=0,vmax=vmax,cmap="viridis")),
        (axes[2],np.where(mask,np.nan,rn),f"Norm. residual\nχ²/ν={chi2_nu:.3f}",dict(vmin=-3,vmax=3,cmap="RdBu_r")),
    ]:
        draw_image_panel(ax, img, title=title, extent=ext_i, **kw)
        if ax==axes[0] and hpp: ax.plot(pxn,pyn,'rx',markersize=8,label='Marked pos'); ax.legend(loc='upper right',fontsize=8)
    draw_image_panel(axes[3], si, title=f"Source reconstruction\n(λ={float(lv):.2e})", extent=ext_s, cmap='viridis')
    if hpp: axes[3].plot(bXn,bYn,'rx',markersize=8,label='Traced pos'); axes[3].legend(loc='upper right',fontsize=8)
    draw_image_panel(axes[4], sci, title=f"Reg precision scale\n(rho={rv:.2f})", extent=ext_s, cmap='plasma', vmin=1.0, vmax=max(1.0, float(np.nanmax(sci))), colorbar_kwargs={"label": '$\\lambda_i / \\lambda_{\\rm global}$'})
    axes[0].set_ylabel("arcsec")
    for ax in axes[:3]: ax.set_xlim(*xl); ax.set_ylim(*yl)
    lbl="  ".join(f"{n}={medians[n]:+.4f}" for n in ("theta_E","gamma","e1_mass","e2_mass") if n in medians)
    plt.suptitle(f"[{tag}]  {lbl}",fontsize=10)
    with ck.ActiveContext(likelihood):
        likelihood.fill_params(jnp.asarray(q50))
        overlay_critical_and_caustics(image_axes=[axes[0],axes[1]],source_ax=axes[3],lens_mass=likelihood.phys_model)
    plt.tight_layout(); plt.savefig(save_path,dpi=120,bbox_inches="tight"); plt.close(fig)
    print(f"[{tag}] diagnostic plot saved to {save_path}")


# ------------------------------------------------------------------ #
# Stage M0-M3
# ------------------------------------------------------------------ #
def build_stage_m0_likelihood(
    ls_img, nmap, psk, fmask,
    stage_a, pl, cmask=None,
    *, source_interpolation=None, evidence_logdet="overlap", evidence_block_size=10,
):
    sie,shear=_sie_mass_from_stage_a(stage_a)
    ll=ParamU("log_lambda_reg",0.0,prior_type="uniform",prior_settings=[-13.815510557964274,13.815510557964274],limits=[-13.815510557964274,13.815510557964274]); ll.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=NSRC,
        log_lambda_reg=ll,
        regularization_type=PIXEL_REGULARIZATION_TYPE,
        interpolation=resolve_source_interpolation(source_interpolation),
    )
    phys=PhysicalModel(lens_mass=[sie,shear],source_light=[pix_src],lens_light=[])
    cm = fmask
    if cmask is not None:
        cm = cm | cmask
    return PixelizedImageProbModelOperator(
        image_data=ls_img, noise_map=nmap, psf_kernel=psk,
        dpix=DPIX, nsub=NSUB_PIX, phys_model=phys, mask=cm,
        position_likelihood=pl, solver_type=SOLVER_TYPE,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
        source_bbox_padding=SOURCE_BBOX_PADDING, **_pnpg_kwargs(),
    )


def run_stage_m0(
    idata, nmap, psk, fmask, llm,
    stage_a, pl, cmask=None,
    *, source_interpolation=None, cached=None, upstream=None,
    evidence_logdet="overlap", evidence_block_size=10,
):
    print("\n"+"="*60); print(" Stage M0 : fixed SIE + shear + uniform pix source "); print("="*60)
    t0=time.time(); ls=idata-llm
    lkl = build_stage_m0_likelihood(
        ls, nmap, psk, fmask,
        stage_a, pl, cmask,
        source_interpolation=source_interpolation,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
    )
    ng = 200
    objective = pixelized_objective_provenance(
        lkl, upstream=upstream,
        sampling=dict(
            method="grid_search", vectorized=True, grid_size=ng,
            coarse_lambda_bounds=[1e-8, 1e8], fine_width_decades=1,
        ),
    )
    checkpoint = matching_pixelized_checkpoint(cached, objective, "m0")
    if checkpoint is not None:
        log_lambda = checkpoint["extra"]["log_lambda_best"]
        try:
            s0 = _validate_source_package(checkpoint["extra"]["s0"], require_regularization=True)
            if float(s0["log_lambda_best"]) != float(log_lambda):
                raise ValueError("Saved S0 regularization differs from the M0 calibration.")
        except (KeyError, TypeError, ValueError) as err:
            print(f"[stage-M0] cannot verify cached S0 ({err}); recomputing.")
        else:
            medians = {**stage_a.medians(), "log_lambda_reg": log_lambda}
            plot_cached_pixelized_stage(
                _plot_pix_stage, OUT_DIR, "m0", lkl, medians, ["log_lambda_reg"],
            )
            return s0, log_lambda

    llb = make_likelihood(lkl, vectorized=True)
    lmin,lmax=jnp.log(1e-8),jnp.log(1e8)
    lgc=jnp.linspace(lmin,lmax,ng); lec=jnp.asarray(llb(lgc.reshape(-1,1)))
    vc=_valid_log_evidence(lec)
    if not np.any(vc): raise RuntimeError("[stage-M0] All coarse grid values failed.")
    bi=int(np.argmax(np.where(vc,np.asarray(lec),-np.inf))); lbc=float(lgc[bi])
    print(f"[stage-M0] Coarse best: λ = {float(jnp.exp(lbc)):.4e}")
    hw=0.5*jnp.log(10); lgf=jnp.linspace(lbc-hw,lbc+hw,ng); lef=jnp.asarray(llb(lgf.reshape(-1,1)))
    vf=_valid_log_evidence(lef)
    if not np.any(vf): raise RuntimeError("[stage-M0] All refinement grid values failed.")
    bif=int(np.argmax(np.where(vf,np.asarray(lef),-np.inf))); llb_f=float(lgf[bif]); leb=float(lef[bif])
    print(f"[stage-M0] Refined best: λ = {float(jnp.exp(llb_f)):.4e}")
    ma=stage_a.medians()
    s0 = export_source_package(
        lkl, {**ma, "log_lambda_reg": llb_f}, ["log_lambda_reg"], n=NSRC,
        record_source_interpolation=True,
    )
    s0.update(lambda_best=float(jnp.exp(llb_f)),log_lambda_best=llb_f,evidence_lambda_best=float(jnp.exp(llb_f)),
              evidence_log_lambda_best=llb_f,stage_a_medians=dict(ma))
    _validate_source_package(s0, require_regularization=True)
    t1=time.time(); print(f"[stage-M0] time taken: {t1-t0:.2f} seconds")
    _dump_stage("m0",None,None,["log_lambda_reg"],leb,
                extra=dict(objective=objective, log_lambda_best=llb_f,evidence_lambda_best=float(jnp.exp(llb_f)),evidence_log_lambda_best=llb_f,
                           s0=s0,time_taken=t1-t0,
                           lambda_grid_coarse=np.asarray(lgc,dtype=np.float64),log_ev_coarse=np.asarray(lec,dtype=np.float64),
                           lambda_grid_fine=np.asarray(lgf,dtype=np.float64),log_ev_fine=np.asarray(lef,dtype=np.float64)), source_interpolation=lkl.source_model.interpolation)
    try: _plot_pix_stage("stage-M0",lkl,{**ma,"log_lambda_reg":llb_f},["log_lambda_reg"],str(OUT_DIR/"stage_m0_model.png"))
    except Exception as err:
        if isinstance(err, InvalidReconstructionError):
            raise
        print(f"[stage-M0] plot failed: {err}")
    return s0,llb_f

def build_stage_m1_likelihood(
    ls_img, nmap, psk, fmask,
    stage_a, pl, ll_fixed, cmask=None,
    *, source_interpolation=None, evidence_logdet="overlap", evidence_block_size=10,
    **evidence_kwargs,
):
    epl,shear=_epl_mass_from_stage(stage_a)
    ll=ParamU("log_lambda_reg",float(ll_fixed),prior_type="truncated_gaussian",
              prior_settings=[float(ll_fixed),0.15],limits=[float(ll_fixed)-0.5,float(ll_fixed)+0.5]); ll.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=NSRC,
        log_lambda_reg=ll,
        regularization_type=PIXEL_REGULARIZATION_TYPE,
        interpolation=resolve_source_interpolation(source_interpolation),
    )
    phys=PhysicalModel(lens_mass=[epl,shear],source_light=[pix_src],lens_light=[])
    cm = fmask
    if cmask is not None:
        cm = cm | cmask
    return PixelizedImageProbModelOperator(
        image_data=ls_img, noise_map=nmap, psf_kernel=psk,
        dpix=DPIX, nsub=NSUB_PIX, phys_model=phys, mask=cm,
        position_likelihood=pl, solver_type=SOLVER_TYPE,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
        source_bbox_padding=SOURCE_BBOX_PADDING, **_pnpg_kwargs(), **evidence_kwargs,
    )


def run_stage_m1(
    idata, nmap, psk, fmask, llm,
    stage_a, pl, ll_fixed, cmask=None,
    *, source_interpolation=None, cached=None, upstream=None,
    evidence_logdet="overlap", evidence_block_size=10,
):
    print("\n"+"="*60); print(" Stage M1 : EPL + shear + non-adaptive pix source (mass fit)"); print("="*60)
    t0=time.time(); ls=idata-llm
    build = partial(
        build_stage_m1_likelihood,
        ls, nmap, psk, fmask,
        stage_a, pl, ll_fixed, cmask,
        source_interpolation=source_interpolation,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
    )
    lkl = build()
    sampling = SamplingConfig(n_live=300, n_eff=600, vectorized=True, n_batch=100)
    objective = pixelized_objective_provenance(
        lkl, sampling=sampling, upstream=upstream,
    )
    checkpoint = matching_pixelized_checkpoint(cached, objective, "m1", producer=True)
    if checkpoint is not None:
        try:
            stage = _stage_from_payload(checkpoint)
            medians = checkpoint["extra"]["medians"]
            package = recover_pixelized_producer(
                lkl, checkpoint, "s1", medians, stage.param_names,
            )
        except (KeyError, TypeError, ValueError) as err:
            print(f"[stage-M1] cannot verify cached source reference ({err}); recomputing.")
        else:
            print("[stage-M1] reusing verified source reference")
            extra = checkpoint["extra"]
            if package is not extra["s1"]:
                _dump_stage(
                    "m1", stage.samples, stage.weights, stage.param_names, stage.log_z,
                    stage=stage, extra={**extra, "s1": package},
                    source_interpolation=lkl.source_model.interpolation,
                )
            plot_cached_pixelized_stage(
                _plot_pix_stage, OUT_DIR, "m1", lkl, medians, stage.param_names,
                producer=(package, build),
            )
            return stage, medians, package

    stage = run_sampling(lkl, sampling, tag="stage-M1", sampler_factory=Sampler)
    t1=time.time(); s,w,n,lz=stage.samples,stage.weights,stage.param_names,stage.log_z
    _print_summary("stage-M1",s,w,n); print(f"[stage-M1] time taken: {t1-t0:.2f} seconds")
    med=stage.medians(); sm=dict(med); llm1=float(med["log_lambda_reg"])
    s1=_solve_pixel_source_for_package(lkl,sm,n)
    s1.update(lambda_best=float(jnp.exp(llm1)),log_lambda_best=llm1,stage_m1_medians=dict(med))
    _validate_source_package(s1)
    _dump_stage("m1",s,w,n,lz,extra=dict(objective=objective, medians=med,m1_mass_model="EPL+Shear",
                lambda_prior_center=float(ll_fixed),lambda_prior_sigma=0.15,
                lambda_prior_limits=[float(ll_fixed)-0.5,float(ll_fixed)+0.5],
                s1=s1,time_taken=t1-t0),stage=stage, source_interpolation=lkl.source_model.interpolation)
    try: _plot_pix_stage("stage-M1",lkl,med,n,str(OUT_DIR/"stage_m1_model.png"))
    except Exception as err:
        if isinstance(err, InvalidReconstructionError):
            raise
        print(f"[stage-M1] plot failed: {err}")
    return stage,med,s1

def build_stage_m2_likelihood(
    ls_img, nmap, psk, fmask,
    med_m1, pl, s1_pkg, cmask=None,
    *, source_interpolation=None, evidence_logdet="overlap", evidence_block_size=10,
):
    source_interpolation = resolve_source_interpolation(
        source_interpolation, metadata=s1_pkg, context="S1 source package"
    )
    epl,shear=_epl_mass_from_medians(med_m1)
    ll=ParamU("log_lambda_reg",float(s1_pkg["log_lambda_best"]),prior_type="uniform",
              prior_settings=[-13.815510557964274,13.815510557964274],limits=[-13.815510557964274,13.815510557964274]); ll.to_dynamic()
    rho=ParamU("adaptive_reg_rho",ADAPTIVE_REG_RHO,prior_type="uniform",
               prior_settings=[0.0,ADAPTIVE_REG_RHO_PRIOR_MAX],limits=[0.0,ADAPTIVE_REG_RHO_PRIOR_MAX]); rho.to_dynamic()
    pix_src = PixelizedSourceModel(
        n=NSRC,
        log_lambda_reg=ll,
        regularization_type=PIXEL_REGULARIZATION_TYPE,
        adaptive_reg_rho=rho,
        interpolation=source_interpolation,
    )
    phys=PhysicalModel(lens_mass=[epl,shear],
                       source_light=[pix_src],
                       lens_light=[])
    cm = fmask
    if cmask is not None:
        cm = cm | cmask
    likelihood = PixelizedImageProbModelOperator(
        image_data=ls_img, noise_map=nmap, psf_kernel=psk,
        dpix=DPIX, nsub=NSUB_PIX, phys_model=phys, mask=cm,
        position_likelihood=pl, solver_type=SOLVER_TYPE,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
        source_bbox_padding=SOURCE_BBOX_PADDING,
        **_pnpg_kwargs(), **_fixed_source_kwargs(s1_pkg),
    )
    require_reference_observation(likelihood, s1_pkg)
    return likelihood


def run_stage_m2(
    idata, nmap, psk, fmask, llm,
    med_m1, pl, s1_pkg, cmask=None,
    *, source_interpolation=None, cached=None, upstream=None,
    evidence_logdet="overlap", evidence_block_size=10,
):
    print("\n"+"="*60); print(" Stage M2 : fixed EPL + shear + adaptive pix source (fit λ, rho)"); print("="*60)
    t0=time.time(); ls=idata-llm
    lkl = build_stage_m2_likelihood(
        ls, nmap, psk, fmask,
        med_m1, pl, s1_pkg, cmask,
        source_interpolation=source_interpolation,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
    )
    sampling = SamplingConfig(n_live=250, n_eff=600, vectorized=True, n_batch=100)
    objective = pixelized_objective_provenance(
        lkl, reference=s1_pkg, sampling=sampling, upstream=upstream,
    )
    checkpoint = matching_pixelized_checkpoint(cached, objective, "m2")
    if checkpoint is not None:
        stage = _stage_from_payload(checkpoint)
        medians = checkpoint["extra"]["medians"]
        plot_cached_pixelized_stage(
            _plot_pix_stage, OUT_DIR, "m2", lkl, medians, stage.param_names,
        )
        return stage, medians, _reg_hyperparams_from_m2_payload(checkpoint)

    stage = run_sampling(lkl, sampling, tag="stage-M2", sampler_factory=Sampler)
    t1=time.time(); s,w,n,lz=stage.samples,stage.weights,stage.param_names,stage.log_z
    _print_summary("stage-M2",s,w,n); print(f"[stage-M2] time taken: {t1-t0:.2f} seconds")
    med=stage.medians(); rhm2={"log_lambda_reg":float(med["log_lambda_reg"]),"adaptive_reg_rho":float(med["adaptive_reg_rho"])}
    print(f"[stage-M2] median source reg: {_format_reg_hyperparams(rhm2)}")
    _dump_stage("m2",s,w,n,lz,extra=dict(objective=objective, medians=med,m2_mass_model="fixed-EPL+Shear",mass_medians_fixed=dict(med_m1),
                reg_hyperparams=rhm2,time_taken=t1-t0),stage=stage, source_interpolation=lkl.source_model.interpolation)
    try: _plot_pix_stage("stage-M2",lkl,med,n,str(OUT_DIR/"stage_m2_model.png"))
    except Exception as err:
        if isinstance(err, InvalidReconstructionError):
            raise
        print(f"[stage-M2] plot failed: {err}")
    return stage,med,rhm2

def build_stage_m3_likelihood(
    ls_img, nmap, psk, fmask,
    stage_m1, pl, rh_fixed, s1_pkg, cmask=None,
    *, source_interpolation=None, evidence_logdet="overlap", evidence_block_size=10,
):
    source_interpolation = resolve_source_interpolation(
        source_interpolation, metadata=s1_pkg, context="S1 source package"
    )
    epl,shear=_epl_mass_from_stage(stage_m1)
    ll=ParamU("log_lambda_reg",float(rh_fixed["log_lambda_reg"])); ll.to_static()
    rho=ParamU("adaptive_reg_rho",float(rh_fixed["adaptive_reg_rho"])); rho.to_static()
    pix_src = PixelizedSourceModel(
        n=NSRC,
        log_lambda_reg=ll,
        regularization_type=PIXEL_REGULARIZATION_TYPE,
        adaptive_reg_rho=rho,
        interpolation=source_interpolation,
    )
    phys=PhysicalModel(lens_mass=[epl,shear],
                       source_light=[pix_src],
                       lens_light=[])
    cm = fmask
    if cmask is not None:
        cm = cm | cmask
    likelihood = PixelizedImageProbModelOperator(
        image_data=ls_img, noise_map=nmap, psf_kernel=psk,
        dpix=DPIX, nsub=NSUB_PIX, phys_model=phys, mask=cm,
        position_likelihood=pl, solver_type=SOLVER_TYPE,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
        source_bbox_padding=SOURCE_BBOX_PADDING,
        **_pnpg_kwargs(), **_fixed_source_kwargs(s1_pkg),
    )
    require_reference_observation(likelihood, s1_pkg)
    return likelihood


def run_stage_m3(
    idata, nmap, psk, fmask, llm,
    stage_m1, pl, rh_fixed, s1_pkg, cmask=None,
    *, source_interpolation=None, cached=None, upstream=None,
    evidence_logdet="overlap", evidence_block_size=10,
):
    print("\n"+"="*60); print(" Stage M3 : EPL + shear + adaptive pix source (final mass fit)"); print("="*60)
    print(f"[stage-M3] fixed source reg: {_format_reg_hyperparams(rh_fixed)}")
    t0=time.time(); ls=idata-llm
    lkl = build_stage_m3_likelihood(
        ls, nmap, psk, fmask,
        stage_m1, pl, rh_fixed, s1_pkg, cmask,
        source_interpolation=source_interpolation,
        evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
    )
    sampling = SamplingConfig(n_live=300, n_eff=600, vectorized=True, n_batch=100)
    objective = pixelized_objective_provenance(
        lkl, reference=s1_pkg, sampling=sampling, upstream=upstream,
    )
    checkpoint = matching_pixelized_checkpoint(cached, objective, "m3")
    if checkpoint is not None:
        stage = _stage_from_payload(checkpoint)
        medians = checkpoint["extra"]["medians"]
        plot_cached_pixelized_stage(
            _plot_pix_stage, OUT_DIR, "m3", lkl, medians, stage.param_names,
        )
        return stage, medians

    stage = run_sampling(lkl, sampling, tag="stage-M3", sampler_factory=Sampler)
    t1=time.time(); s,w,n,lz=stage.samples,stage.weights,stage.param_names,stage.log_z
    _print_summary("stage-M3",s,w,n); print(f"[stage-M3] time taken: {t1-t0:.2f} seconds")
    med=stage.medians()
    _dump_stage("m3",s,w,n,lz,extra=dict(objective=objective, medians=med,m3_mass_model="EPL+Shear",reg_hyperparams_fixed=dict(rh_fixed),time_taken=t1-t0),stage=stage, source_interpolation=lkl.source_model.interpolation)
    try: _plot_pix_stage("stage-M3",lkl,med,n,str(OUT_DIR/"stage_m3_model.png"))
    except Exception as err:
        if isinstance(err, InvalidReconstructionError):
            raise
        print(f"[stage-M3] plot failed: {err}")
    return stage,med


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
def main(
    skip_done=False, out_dir=None, *,
    source_interpolation=None, evidence_logdet="overlap", evidence_block_size=10,
):
    global OUT_DIR
    if out_dir is not None: OUT_DIR=Path(out_dir)
    source_interpolation = resolve_stage_source_interpolation(
        OUT_DIR, ("a", "l", "m0", "m1", "m2", "m3"),
        requested=source_interpolation, resume=skip_done,
    )
    source_options = dict(source_interpolation=source_interpolation)
    idata,nmap,psk,_=load_lens_data(image_path=str(DATA_DIR/"image.fits"),noise_path=str(DATA_DIR/"noise.fits"),psf_path=str(DATA_DIR/"psf.fits"))
    cmask=_make_circular_mask(idata.shape,DPIX,radius_arcsec=MASK_RADIUS)
    print(f"[circular mask] excluded {int(cmask.sum())} / {cmask.size} pixels (> {MASK_RADIUS} arcsec)")

    ta=0.0
    if skip_done and (OUT_DIR/"stage_a.pkl").exists():
        print(f"[stage-A] loading cached {OUT_DIR}/stage_a.pkl"); d=_load_stage("a", **source_options)
        stage_a=_stage_from_payload(d); ma=d["extra"]["medians"]; llm=d["extra"]["lens_light_model"]; ta=d["extra"].get("time_taken",0.0)
    else: stage_a,ma,llm=run_stage_a(idata,nmap,psk,cmask, **source_options); ta=_load_stage("a", **source_options)["extra"].get("time_taken",0.0)

    fmask=run_stage_b(idata,nmap,llm,cmask)

    tl=0.0
    if skip_done and (OUT_DIR/"stage_l.pkl").exists():
        print(f"[stage-L] loading cached {OUT_DIR}/stage_l.pkl"); d=_load_stage("l", **source_options)
        stage_l=_stage_from_payload(d); ml=d["extra"]["medians"]; llm=d["extra"]["lens_light_model"]; tl=d["extra"].get("time_taken",0.0)
    else: stage_l,ml,llm=run_stage_l(idata,nmap,psk,fmask,stage_a,cmask, **source_options); tl=_load_stage("l", **source_options)["extra"].get("time_taken",0.0)

    pl = _position_likelihood_from_stage_a(ma)

    def checkpoint(tag):
        return load_pixelized_checkpoint(_load_stage, OUT_DIR, tag, resume=skip_done)

    data = (idata, nmap, psk, fmask, llm)
    options = dict(
        **source_options, evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
    )
    upstream = {tag: pixelized_stage_identity(_load_stage(tag)) for tag in ("a", "l")}
    _, llm0 = run_stage_m0(
        *data, stage_a, pl, cmask,
        cached=checkpoint("m0"), upstream=upstream, **options,
    )
    stage_m1, mm1, s1 = run_stage_m1(
        *data, stage_a, pl, llm0, cmask,
        cached=checkpoint("m1"),
        upstream={**upstream, "m0": pixelized_stage_identity(_load_stage("m0"))},
        **options,
    )
    m1_id = pixelized_stage_identity(_load_stage("m1"))
    _, _, rhm2 = run_stage_m2(
        *data, mm1, pl, s1, cmask,
        cached=checkpoint("m2"), upstream={"m1": m1_id}, **options,
    )
    _, mm3 = run_stage_m3(
        *data, stage_m1, pl, rhm2, s1, cmask,
        cached=checkpoint("m3"),
        upstream={"m1": m1_id, "m2": pixelized_stage_identity(_load_stage("m2"))},
        **options,
    )
    tm0, tm1, tm2, tm3 = (
        _load_stage(tag)["extra"].get("time_taken", 0.0)
        for tag in ("m0", "m1", "m2", "m3")
    )

    print("\n"+"="*60); print(" Pipeline complete"); print("="*60)
    print(" Time summary:"); print(f"    Stage A:  {ta/60:.2f} min"); print(f"    Stage L:  {tl/60:.2f} min")
    print(f"    Stage M0: {tm0/60:.2f} min"); print(f"    Stage M1: {tm1/60:.2f} min")
    print(f"    Stage M2: {tm2/60:.2f} min"); print(f"    Stage M3: {tm3/60:.2f} min")
    print(f"    Total:    {(ta+tl+tm0+tm1+tm2+tm3)/60:.2f} min\n")
    print(f"    M0 best lambda_reg     = {float(jnp.exp(llm0)):.4e}")
    print(f"    M1 median gamma        = {mm1.get('gamma',np.nan):+.4f}")
    print(f"    M2 median source reg   = {_format_reg_hyperparams(rhm2)}")
    for k in ("theta_E","gamma","e1_mass","e2_mass","center_x_mass","center_y_mass","gamma1","gamma2"):
        if k in mm3: print(f"    final  {k:15s} = {mm3[k]:+.4f}")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--skip-done",action="store_true"); parser.add_argument("--out-dir",default=None)
    parser.add_argument("--source-interpolation", choices=("bilinear", "cubic_hermite"))
    parser.add_argument("--evidence-logdet", choices=("overlap", "block"), default="overlap")
    parser.add_argument("--evidence-block-size", type=int, default=10, help="Overlap tile width.")
    main(**vars(parser.parse_args()))
