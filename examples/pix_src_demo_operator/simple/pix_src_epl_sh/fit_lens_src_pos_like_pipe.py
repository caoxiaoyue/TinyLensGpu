"""Fit the mock in two stages: SIE+MGE, then EPL+pixelized source.

Stage B uses broadened Gaussian priors and model-predicted image positions
derived from stage A, which fits the same image. These data-informed priors
and positions are not independent data for a strict Bayesian analysis.
"""

import os
import gzip
import pickle
import tempfile
import time
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt

from TinyLensGpu.example_support import (
    SamplingConfig,
    draw_image_panel,
    posterior_quantiles,
    require_valid_reconstruction,
    save_source_record,
    source_interpolation_metadata,
    run_sampling,
)
from nautilus import Sampler

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.PhysicalModel import PhysicalModel, EPL, SIE, Shear, GaussianEllipse
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import PixelizedImageProbModelOperator
from TinyLensGpu.ObservationModel import ImageProbModel, PointSourceProbModel
from TinyLensGpu.utils import generate_radial_basis_knots, load_lens_data
from TinyLensGpu.visualizer import overlay_critical_and_caustics, plot_model_results


import caskade as ck


ROOT = Path(__file__).resolve().parent
DPIX = 0.05


def uniform_param(name, low, high):
    param = ParamU(
        name, (low + high) / 2, prior_type="uniform",
        prior_settings=[low, high], limits=[low, high],
    )
    param.to_dynamic()
    return param


def build_stage_a(image_data, noise_map, psf_kernel, mask):
    """Use broad priors and solve MGE intensities with non-negative LS."""
    sie = SIE(
        theta_E=uniform_param("theta_E", 0.3, 3.0),
        e1=uniform_param("e1_mass", -0.5, 0.5),
        e2=uniform_param("e2_mass", -0.5, 0.5),
        center_x=uniform_param("center_x_mass", -0.5, 0.5),
        center_y=uniform_param("center_y_mass", -0.5, 0.5),
    )
    shear = Shear(
        gamma1=uniform_param("gamma1", -0.3, 0.3),
        gamma2=uniform_param("gamma2", -0.3, 0.3),
    )
    geometry = dict(
        center_x=uniform_param("center_x_src", -1.0, 1.0),
        center_y=uniform_param("center_y_src", -1.0, 1.0),
        e1=uniform_param("e1_src", -0.5, 0.5),
        e2=uniform_param("e2_src", -0.5, 0.5),
    )
    widths = generate_radial_basis_knots(
        dpix=DPIX, n_sigmas=12, log_rmin=-2.0, log_rmax=0.0, mode="mge",
    )
    source = [
        GaussianEllipse(sigma=float(width), flux=1.0, **geometry)
        for width in widths
    ]
    return ImageProbModel(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=DPIX, nsub=4, mask=mask,
        phys_model=PhysicalModel(lens_mass=[sie, shear], source_light=source, lens_light=[]),
        use_linear=True, solver_type="nnls",
    )


def positions_from_stage_a(stage):
    """Predict image positions from the SIE and shared MGE-source medians."""
    med = stage.medians()
    mass = PhysicalModel(
        lens_mass=[
            SIE(
                theta_E=med["theta_E"], e1=med["e1_mass"], e2=med["e2_mass"],
                center_x=med["center_x_mass"], center_y=med["center_y_mass"],
            ),
            Shear(gamma1=med["gamma1"], gamma2=med["gamma2"]),
        ],
        source_light=[], lens_light=[],
    )
    solver = PointSourceProbModel(
        phys_model=mass, observed_positions=[[0.0, 0.0]], position_sigma=[0.01],
        source_x=med["center_x_src"], source_y=med["center_y_src"],
        source_position_fixed=True, solver="optimization",
        solver_config={
            "initial_range": 3.0, "n_x": 200, "n_y": 200, "k_keep": 30,
            "num_iters": 20, "tolerance": 5.0e-4, "cluster_tol": 0.08,
        },
    )
    positions, _ = solver.solve_image_positions()
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 2:
        raise RuntimeError(
            "Stage A must predict at least two image positions; "
            f"the position solver returned shape {positions.shape}."
        )
    if not np.all(np.isfinite(positions)):
        raise RuntimeError("Stage A predicted non-finite image positions.")
    return positions


def build_stage_b(stage_a, image_data, noise_map, psf_kernel, mask, positions):
    """Transfer broadened stage-A marginal Gaussians, keeping gamma broad."""
    epl = EPL(
        theta_E=stage_a.gaussian("theta_E", model="EPL", attr="theta_E", limits=[0.3, 3.0]),
        gamma=uniform_param("gamma", 1.2, 2.8),
        e1=stage_a.gaussian("e1_mass", model="EPL", attr="e1", target="e1", limits=[-0.9, 0.9]),
        e2=stage_a.gaussian("e2_mass", model="EPL", attr="e2", target="e2", limits=[-0.9, 0.9]),
        center_x=stage_a.gaussian(
            "center_x_mass", model="EPL", attr="center_x", target="center_x", limits=[-0.5, 0.5],
        ),
        center_y=stage_a.gaussian(
            "center_y_mass", model="EPL", attr="center_y", target="center_y", limits=[-0.5, 0.5],
        ),
    )
    shear = Shear(
        gamma1=stage_a.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage_a.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    pix_src = PixelizedSourceModel(
        n=40, interpolation=os.environ.get("TINYLENS_SOURCE_INTERPOLATION", "bilinear"),
        regularization_type="first-order",
        log_lambda_reg=uniform_param("log_lambda_reg", float(np.log(1e-3)), float(np.log(1e4))),
    )
    phys_model = PhysicalModel(lens_mass=[epl, shear], source_light=[pix_src], lens_light=[])
    position_likelihood = {
        "positions": np.asarray(positions).tolist(),
        "threshold_arcsec": 0.3,
        "min_log_like": -1.0e10,
    }
    model = PixelizedImageProbModelOperator(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=DPIX, phys_model=phys_model, mask=mask, nsub=4,
        position_likelihood=position_likelihood,
    )
    return model, pix_src, position_likelihood

def save_stage(stage, path, *, extra=None):
    """Persist weighted samples and their prior schema for reproducibility."""
    payload = stage.cache_payload()
    payload["extra"] = extra or {}
    with gzip.open(path, "wb") as stream:
        pickle.dump(payload, stream)
    quantiles = posterior_quantiles(stage)
    with path.with_suffix("").with_suffix(".csv").open("w") as stream:
        stream.write("parameter,median,lower,upper\n")
        for name, (lower, median, upper) in quantiles.items():
            stream.write(f"{name},{median:.6f},{lower:.6f},{upper:.6f}\n")
    return quantiles


def plot_stage_b(model, pix_src, stage, image_data, mask, path):
    """Plot the reconstruction at the marginal posterior medians."""
    medians = stage.medians()
    params = jnp.array([medians[name] for name in stage.param_names])
    result, diagnostics = model.evaluate_with_diagnostics(params, include_effective_dof=True)
    require_valid_reconstruction(result, diagnostics, context="plotting stage B")
    save_source_record(Path(path).with_suffix(".source.pkl"), diagnostics)

    xmin, xmax, ymin, ymax = result.source_bbox
    image_extent = [-image_data.shape[0] * DPIX / 2, image_data.shape[0] * DPIX / 2] * 2
    source_extent = [float(xmin), float(xmax), float(ymin), float(ymax)]
    dof = int((~mask).sum()) - float(diagnostics.effective_parameters)
    chi2_nu = float(diagnostics.chi2) / dof if dof > 0 else float("nan")
    lam = float(np.exp(medians["log_lambda_reg"]))
    vmax = np.nanpercentile(image_data[~mask], 99.5)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    draw_image_panel(
        axes[0], image_data, title="Lensed arc (data)", xlabel=None,
        extent=image_extent, cmap="viridis", vmin=0, vmax=vmax,
    )
    draw_image_panel(
        axes[1], np.asarray(result.model_image), title="Pix-src model image", xlabel=None,
        extent=image_extent, cmap="viridis", vmin=0, vmax=vmax,
    )
    draw_image_panel(
        axes[2], np.where(mask, np.nan, np.asarray(diagnostics.normalized_residuals)),
        title=f"Norm. residual (sigma)\nchi2/nu = {chi2_nu:.3f}", xlabel=None,
        extent=image_extent, cmap="RdBu_r", vmin=-3, vmax=3,
    )
    draw_image_panel(
        axes[3], np.asarray(result.source_pixels).reshape(pix_src.n, pix_src.n),
        title=f"Source reconstruction\n(lambda={lam:.2e})", xlabel=None,
        extent=source_extent, cmap="viridis",
    )
    for ax in axes:
        ax.set_xlabel("arcsec")
    axes[0].set_ylabel("arcsec")
    axes[3].set_ylabel("arcsec")
    fig.suptitle(
        f"Stage B: EPL+Shear + pix src + pos-like "
        f"(theta_E={medians['theta_E']:.3f}, gamma={medians['gamma']:.3f})"
    )
    with ck.ActiveContext(model):
        model.fill_params(params)
        overlay_critical_and_caustics(
            image_axes=axes[:3], source_ax=axes[3], lens_mass=model.phys_model,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return chi2_nu


def main():
    data_dir = ROOT / "data"
    image_data, noise_map, psf_kernel, mask = load_lens_data(
        image_path=data_dir / "image.fits", noise_path=data_dir / "noise.fits",
        psf_path=data_dir / "psf.fits", mask_path=data_dir / "mask.fits",
    )
    output_root = ROOT / "output_pos_like_pipe"
    output_root.mkdir(exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(prefix="run_", dir=output_root))
    print(f"Results will be saved to {output_dir}")

    print("\n[Stage A] SIE + shear + MGE source")
    model_a = build_stage_a(image_data, noise_map, psf_kernel, mask)
    start = time.time()
    stage_a = run_sampling(
        model_a,
        SamplingConfig(
            n_live=200, n_eff=800, vectorized=True, n_batch=100,
            vectorized_chunk_size=4, stabilize_weights=True,
        ),
        tag="stage-A", sampler_factory=Sampler,
    )
    print(f"[Stage A] Sampling done in {time.time() - start:.1f} s")
    save_stage(stage_a, output_dir / "stage_a.pkl.gz")
    try:
        params_a = jnp.array([stage_a.median(name) for name in stage_a.param_names])
        fig_a, _ = plot_model_results(
            model_a, params_a, save_path=str(output_dir / "stage_a_model.png"),
            title="Stage A: SIE+Shear + MGE source",
            show_critical_lines=True, show_caustics=True,
        )
        plt.close(fig_a)
    except Exception as exc:
        print(f"[Stage A] Plotting failed: {exc}")

    positions = positions_from_stage_a(stage_a)
    print(f"[Stage A] Predicted {len(positions)} image positions:\n{positions}")
    print("\n[Stage B] EPL + shear + pixelized source")
    model_b, pix_src, position_likelihood = build_stage_b(
        stage_a, image_data, noise_map, psf_kernel, mask, positions,
    )
    start = time.time()
    stage_b = run_sampling(
        model_b,
        SamplingConfig(
            n_live=200, n_eff=800, vectorized=True, n_batch=100,
            stabilize_weights=True,
        ),
        tag="stage-B", sampler_factory=Sampler,
    )
    print(f"[Stage B] Sampling done in {time.time() - start:.1f} s")
    quantiles = save_stage(
        stage_b, output_dir / "stage_b.pkl.gz",
        extra={
            "position_likelihood": position_likelihood,
            "position_origin": "stage_a_posterior_medians",
            "stage_a_medians": stage_a.medians(),
            **source_interpolation_metadata(pix_src.interpolation),
        },
    )
    gamma = quantiles["gamma"]
    print(f"[Stage B] gamma = {gamma[1]:.4f} [{gamma[0]:.4f}, {gamma[2]:.4f}]")
    chi2_nu = plot_stage_b(
        model_b, pix_src, stage_b, image_data, mask, output_dir / "stage_b_model.png",
    )
    print(f"[Stage B] chi2/nu = {chi2_nu:.3f}")
    print(f"Results saved to {output_dir}")
    return output_dir


if __name__ == "__main__":
    main()
