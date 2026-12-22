"""
Fit lens mass + pixelized source + lens light with Nautilus nested sampling.

Joint model: SIE mass + MGE lens light (linear amplitudes) + pixelized source
Dual masking: data_mask for likelihood, arc_mask for pre-PSF light and bounding box
Set TINYLENS_SOURCE_INTERPOLATION=cubic_hermite to opt in to Hermite.
"""

import os
import gzip
import pickle
import time
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

os.chdir(Path(__file__).parent)

import numpy as np
import jax

# Keep sampled parameters in FP32; the CUDA joint solver widens locally.
jax.config.update("jax_enable_x64", False)

import jax.numpy as jnp
import matplotlib.pyplot as plt
from astropy.io import fits
from nautilus import Sampler

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.PhysicalModel import PhysicalModel, SIE, GaussianEllipse
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.ObservationModel.LensImage import PixelizedImageProbModel
from TinyLensGpu.ObservationModel import PointSourceProbModel
from TinyLensGpu.example_support import (
    SamplingConfig,
    draw_image_panel,
    posterior_quantiles,
    run_sampling,
    require_valid_reconstruction,
    save_source_record,
    source_interpolation_metadata,
)
from TinyLensGpu.utils import load_lens_data, generate_radial_basis_knots
from TinyLensGpu.visualizer import overlay_critical_and_caustics

# ------------------------------------------------------------------ #
# True parameters (for reference)
# ------------------------------------------------------------------ #
SIE_TRUE = dict(theta_E=1.0, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
LENS_LIGHT_TRUE = dict(R_sersic=1.0, n_sersic=4.0, Ie=1.0, e1=0.1, e2=0.0)
SRC_TRUE = dict(center_x=0.1, center_y=0.1)
DPIX = 0.05

# ------------------------------------------------------------------ #
# Solve true lensed image positions for position likelihood
# ------------------------------------------------------------------ #
print("[0] Solving true lensed image positions ...")
_true_mass = PhysicalModel(
    lens_mass=[SIE(**SIE_TRUE)],
    source_light=[],
    lens_light=[],
)
_solver = PointSourceProbModel(
    phys_model=_true_mass,
    observed_positions=[[0.0, 0.0]],   # placeholder, not used for solving
    position_sigma=[0.01],
    source_x=SRC_TRUE["center_x"],
    source_y=SRC_TRUE["center_y"],
    source_position_fixed=True,
    solver="optimization",
    solver_config={
        "initial_range": 3.0,
        "n_x": 200,
        "n_y": 200,
        "k_keep": 30,
        "num_iters": 20,
        "tolerance": 5.0e-4,
        "cluster_tol": 0.08,
    },
)
_img_positions, _ = _solver.solve_image_positions()
_img_positions = np.asarray(_img_positions)
print(f"  Found {len(_img_positions)} lensed image positions:")
for pos in _img_positions:
    print(f"    ({pos[0]:.4f}, {pos[1]:.4f})")

# ------------------------------------------------------------------ #
# Data
# ------------------------------------------------------------------ #
print("[1] Loading data ...")
image_data, noise_map, psf_kernel, mask = load_lens_data(
    image_path="data/image.fits",
    noise_path="data/noise.fits",
    psf_path="data/psf.fits",
    mask_path="data/mask.fits",
)

# Load source arc mask
arc_mask = np.asarray(fits.getdata("data/arc_mask.fits"), dtype=bool)

# ------------------------------------------------------------------ #
# Physical model
# ------------------------------------------------------------------ #
print("[2] Building model ...")

sie = SIE(
    theta_E=ParamU("theta_E",  SIE_TRUE["theta_E"],
                   prior_type="gaussian", prior_settings=[1.0, 0.1],
                   limits=[0.3, 3.0]),
    e1=ParamU("e1",  SIE_TRUE["e1"],
              prior_type="gaussian", prior_settings=[0.1, 0.1],
              limits=[-0.9, 0.9]),
    e2=ParamU("e2",  SIE_TRUE["e2"],
              prior_type="gaussian", prior_settings=[0.0, 0.1],
              limits=[-0.9, 0.9]),
    center_x=ParamU("center_x", 0.0,
                    prior_type="gaussian", prior_settings=[0.0, 0.05],
                    limits=[-0.5, 0.5]),
    center_y=ParamU("center_y", 0.0,
                    prior_type="gaussian", prior_settings=[0.0, 0.05],
                    limits=[-0.5, 0.5]),
)

# Lens light: MGE (GaussianEllipse components) with linear intensity solving
# Shared geometric parameters, each Gaussian has fixed sigma and unit flux
N_gaussians_lens = 20
print(f"  Building {N_gaussians_lens} MGE lens light components ...")
sigma_list_lens = generate_radial_basis_knots(
    dpix=DPIX, n_sigmas=N_gaussians_lens,
    log_rmin=-2.0, log_rmax=np.log10(3.0), mode='mge'
)

center_x_lens = ParamU("center_x_lens", 0.0,
                        prior_type="gaussian", prior_settings=[0.0, 0.05],
                        limits=[-0.5, 0.5])
center_y_lens = ParamU("center_y_lens", 0.0,
                        prior_type="gaussian", prior_settings=[0.0, 0.05],
                        limits=[-0.5, 0.5])
e1_lens = ParamU("e1_lens", LENS_LIGHT_TRUE["e1"],
                  prior_type="gaussian", prior_settings=[0.1, 0.1],
                  limits=[-0.9, 0.9])
e2_lens = ParamU("e2_lens", LENS_LIGHT_TRUE["e2"],
                  prior_type="gaussian", prior_settings=[0.0, 0.1],
                  limits=[-0.9, 0.9])

lens_light = []
for i, sigma in enumerate(sigma_list_lens):
    gauss = GaussianEllipse(
        sigma=ParamU(f"sigma_lens_{i}", float(sigma)),
        center_x=center_x_lens,
        center_y=center_y_lens,
        e1=e1_lens,
        e2=e2_lens,
        flux=ParamU(f"flux_lens_{i}", 1.0),
    )
    gauss.sigma.to_static(float(sigma))
    gauss.flux.to_static(1.0)
    lens_light.append(gauss)

pix_src = PixelizedSourceModel(n=40,
    regularization_type="first-order",
    interpolation=os.environ.get("TINYLENS_SOURCE_INTERPOLATION", "bilinear"),
    log_lambda_reg=ParamU("log_lambda_reg", 0.0,
                      prior_type="uniform", prior_settings=[jnp.log(1e-3), jnp.log(1e4)],
                      limits=[-13.815510557964274, 13.815510557964274]),
)

phys_model = PhysicalModel(
    lens_mass=[sie],
    source_light=[pix_src],
    lens_light=lens_light,
)

# Mark dynamic parameters
sie.theta_E.to_dynamic()
sie.e1.to_dynamic()
sie.e2.to_dynamic()
sie.center_x.to_dynamic()
sie.center_y.to_dynamic()
center_x_lens.to_dynamic()
center_y_lens.to_dynamic()
e1_lens.to_dynamic()
e2_lens.to_dynamic()
pix_src.log_lambda_reg.to_dynamic()

# ------------------------------------------------------------------ #
# Position likelihood: penalize lens mass models whose deflections
# are inconsistent with the observed multiply-imaged positions.
# ------------------------------------------------------------------ #
position_likelihood = {
    'positions': _img_positions.tolist(),
    'threshold_arcsec': 0.3,
    'min_log_like': -1.0e10,
}

# ------------------------------------------------------------------ #
# Probability model (Bayesian evidence)
# ------------------------------------------------------------------ #
print("[3] Building probability model ...")
prob_model = PixelizedImageProbModel(
    image_data=np.asarray(image_data, np.float32),
    noise_map=np.asarray(noise_map, np.float32),
    psf_kernel=np.asarray(psf_kernel, np.float32),
    dpix=DPIX,
    phys_model=phys_model,
    mask=mask,
    arc_mask=arc_mask,
    nsub=2,
    position_likelihood=position_likelihood,
    solver_type="nnls",
)

# ------------------------------------------------------------------ #
# Prior transformation and likelihood
# ------------------------------------------------------------------ #
print("[4] Building prior and likelihood ...")
t0 = time.time()
seed = 40719
routes = np.zeros(4, dtype=int)
failures = np.zeros(2, dtype=int)


def record(words):
    routes[:] += np.bincount(np.ravel(words.retry), minlength=4)
    failures[0] += np.count_nonzero(~words.converged)
    failures[1] += np.count_nonzero(words.converged & ~np.isfinite(words.combine()))


def save_scores(sampler, stage):
    _, _, scores = sampler.posterior()
    Path('output').mkdir(exist_ok=True)
    np.savez('output/fit_scores.npz', samples=stage.samples, scores=scores,
             weights=stage.weights, names=stage.param_names, log_z=stage.log_z,
             routes=routes, failures=failures, seed=seed)
    print('calls', sampler.n_like, 'routes', routes, 'solver/other failures', failures)
    if routes.sum():
        assert routes.sum() == sampler.n_like
        replay = make_likelihood(prob_model, vectorized=True, vectorized_chunk_size=8,
                                 dtype=jnp.float32)
        with np.load('output/fit_scores.npz') as saved:
            ids = np.argsort(stage.weights)[-8:]
            diff = np.abs(replay(saved['samples'][ids]) - saved['scores'][ids])
            print('Maximum posterior replay discrepancy:', diff.max())
            assert np.max(diff) < 0.004
    else:
        print('Standard backend: no block-Schur diagnostics')


stage = run_sampling(
    prob_model,
    SamplingConfig(n_live=int(os.getenv('TINYLENS_NLIVE', '200')),
                   n_eff=int(os.getenv('TINYLENS_NEFF', '800')),
                   vectorized=True, n_batch=64, vectorized_chunk_size=8,
                   sampler_kwargs={'seed': seed}, dtype=np.dtype('float32'),
                   stabilize_weights=True),
    tag="fit", sampler_factory=Sampler, sampling_callback=record, after_sample=save_scores,
)
print(f"  Sampling done in {time.time() - t0:.1f} s")
samples, weights = stage.samples, stage.weights
param_names, log_z = stage.param_names, stage.log_z
quantiles = posterior_quantiles(stage)
q16_list = [float(qs[0]) for qs in quantiles.values()]
q50_list = [float(qs[1]) for qs in quantiles.values()]
q84_list = [float(qs[2]) for qs in quantiles.values()]

# ------------------------------------------------------------------ #
# Save
# ------------------------------------------------------------------ #
print("[7] Saving results ...")
os.makedirs("output", exist_ok=True)

np.savetxt("output/fit_samples.csv", samples,
           delimiter=",", header=",".join(param_names))

with open("output/fit_summary.csv", "w") as f:
    f.write("parameter,median,lower,upper\n")
    for i, name in enumerate(param_names):
        f.write(f"{name},{q50_list[i]:.6f},{q16_list[i]:.6f},{q84_list[i]:.6f}\n")

with gzip.open("output/fit_results.pkl.gz", "wb") as f:
    pickle.dump(
        dict(
            samples=samples, weights=weights, log_z=log_z, param_names=param_names,
            **source_interpolation_metadata(pix_src.interpolation),
        ),
        f,
    )

# ------------------------------------------------------------------ #
# Visualization: MAP source reconstruction and separated components
# ------------------------------------------------------------------ #
print("[8] Generating MAP visualization ...")

import caskade as ck

best_params = jnp.asarray(q50_list, dtype=jnp.float32)
result, diagnostics = prob_model.evaluate_with_diagnostics(
    best_params, include_components=True,
)
require_valid_reconstruction(result, diagnostics, context="plotting reconstruction")
save_source_record("output/source_record.pkl", diagnostics)
np.savez('output/fit_components.npz', source=diagnostics.source_image,
         foreground=diagnostics.lens_light_image, total=result.model_image,
         residual=diagnostics.normalized_residuals, amplitudes=result.lens_amplitudes)

# Build 2D images
npix = image_data.shape[0]
source_bbox = result.source_bbox
source_pixels = result.source_pixels
lens_amplitudes = result.lens_amplitudes
model_image = np.asarray(result.model_image)
source_image_2d = np.asarray(diagnostics.source_image)
lens_image_2d = np.asarray(diagnostics.lens_light_image)
resid_norm = np.asarray(diagnostics.normalized_residuals)

# Preserve this example's raw parameter-count denominator, not curvature DOF.
chi2 = diagnostics.chi2
n_lens = len(result.lens_amplitudes) if result.lens_amplitudes is not None else 0
dof = int((~mask).sum()) - result.source_pixels.size - n_lens
chi2_nu = chi2 / dof if dof > 0 else 0.0

# Source reconstruction on source plane
source_pixels_np = np.array(source_pixels)
source_image = source_pixels_np.reshape(prob_model.sim_obj.source_n, prob_model.sim_obj.source_n)

ext_i = [-npix * DPIX / 2,  npix * DPIX / 2,
         -npix * DPIX / 2,  npix * DPIX / 2]
ext_s = [float(source_bbox[0]), float(source_bbox[1]),
         float(source_bbox[2]), float(source_bbox[3])]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
vmax = np.nanpercentile(image_data[~mask], 99.5)

# Row 1: Data, Model, Residual, Source
im0 = draw_image_panel(
    axes[0, 0],
    image_data,
    extent=ext_i,
    cmap="viridis",
    vmin=0,
    vmax=vmax,
    title="Observed image",
    title_size=11,
    xlabel=None,
)
axes[0, 0].set_xlabel("arcsec"); axes[0, 0].set_ylabel("arcsec")

im1 = draw_image_panel(
    axes[0, 1],
    model_image,
    extent=ext_i,
    cmap="viridis",
    vmin=0,
    vmax=vmax,
    title="Joint model (source + lens light)",
    title_size=11,
    xlabel=None,
)
axes[0, 1].set_xlabel("arcsec")

resid_display = np.where(mask, np.nan, resid_norm)
im2 = draw_image_panel(
    axes[0, 2],
    resid_display,
    extent=ext_i,
    cmap="RdBu_r",
    vmin=-3,
    vmax=3,
    title=f"Norm. residual (sigma)\nchi^2/ν = {chi2_nu:.3f}",
    title_size=11,
    xlabel=None,
)
axes[0, 2].set_xlabel("arcsec")

lam_val = diagnostics.lambda_reg
im3 = draw_image_panel(
    axes[0, 3],
    source_image,
    extent=ext_s,
    cmap="viridis",
    title=f"Source reconstruction\n(lambda={lam_val:.2e})",
    title_size=11,
    xlabel=None,
)
axes[0, 3].set_xlabel("arcsec"); axes[0, 3].set_ylabel("arcsec")

# Row 2: Separated components
im4 = draw_image_panel(
    axes[1, 0],
    source_image_2d,
    extent=ext_i,
    cmap="viridis",
    vmin=0,
    vmax=vmax,
    title="Lensed source only",
    title_size=11,
    xlabel=None,
)
axes[1, 0].set_xlabel("arcsec"); axes[1, 0].set_ylabel("arcsec")

im5 = draw_image_panel(
    axes[1, 1],
    lens_image_2d,
    extent=ext_i,
    cmap="viridis",
    vmin=0,
    vmax=vmax,
    title=f"Lens light only (MGE, N={N_gaussians_lens})\n(total flux={float(jnp.sum(lens_amplitudes)):.3f})",
    title_size=11,
    xlabel=None,
)
axes[1, 1].set_xlabel("arcsec")

im6 = draw_image_panel(
    axes[1, 2],
    image_data - lens_image_2d,
    extent=ext_i,
    cmap="viridis",
    vmin=0,
    vmax=vmax,
    title="Data - lens light",
    title_size=11,
    xlabel=None,
)
axes[1, 2].set_xlabel("arcsec")

# Mask overlay
mask_overlay = np.zeros((*mask.shape, 3))
mask_overlay[mask] = [0.5, 0.5, 0.5]  # Grey for masked
im7 = axes[1, 3].imshow(mask_overlay, origin="lower", extent=ext_i)
axes[1, 3].set_title("Masks (grey=masked)", fontsize=11)
axes[1, 3].set_xlabel("arcsec")

plt.suptitle(
    f"Joint Fit: SIE + MGE lens light + pix src  "
    f"(theta_E={q50_list[0]:.3f}\")",
    fontsize=12,
)
# Use the same sampled parameters as the reconstruction for critical curves.
with ck.ActiveContext(prob_model):
    prob_model.fill_params(best_params)
    overlay_critical_and_caustics(
        image_axes=[axes[0, 0], axes[0, 1], axes[0, 2]],
        source_ax=axes[0, 3],
        lens_mass=prob_model.phys_model,
    )

plt.tight_layout()
plt.savefig("output/fit_map_visualization.png", dpi=150, bbox_inches="tight")
print("  Saved output/fit_map_visualization.png")
plt.show()

print("\n" + "="*60)
print("Done.")
print("="*60)
