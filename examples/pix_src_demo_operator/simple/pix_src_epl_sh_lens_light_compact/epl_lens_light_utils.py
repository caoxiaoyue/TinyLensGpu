"""Shared model assembly and diagnostics for the EPL/Sersic examples."""

import gzip
import os
import pickle
import tempfile
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import caskade as ck
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation, label

from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import ImageProbModel, PointSourceProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, SIE, GaussianEllipse, PhysicalModel, SersicEllipse, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.example_support import (
    draw_image_panel,
    posterior_quantiles,
    require_valid_reconstruction,
    save_source_record,
    source_interpolation_metadata,
)
from TinyLensGpu.utils import generate_radial_basis_knots, load_lens_data
from TinyLensGpu.visualizer import overlay_critical_and_caustics


ROOT = Path(__file__).resolve().parent
DPIX = 0.05
NSUB = 4
SINGLE_STAGE_SOURCE_N = 100
PIPELINE_SOURCE_N = 100

# Shared supports for the Stage A and Stage B Sersic shape parameters.
SERSIC_PARAMS = (
    ("R_sersic_lens", "R_sersic", 0.1, 3.0),
    ("n_sersic_lens", "n_sersic", 0.5, 6.0),
    ("e1_lens", "e1", -0.5, 0.5),
    ("e2_lens", "e2", -0.5, 0.5),
    ("center_x_lens", "center_x", -0.5, 0.5),
    ("center_y_lens", "center_y", -0.5, 0.5),
)


def uniform_param(name, low, high):
    param = ParamU(
        name, (low + high) / 2, prior_type="uniform",
        prior_settings=[low, high], limits=[low, high],
    )
    param.to_dynamic()
    return param


def gaussian_param(name, mean, sigma, limits):
    param = ParamU(
        name, mean, prior_type="gaussian", prior_settings=[mean, sigma], limits=limits,
    )
    param.to_dynamic()
    return param


def sersic_lens(stage=None):
    """Build a unit-Ie Sersic; Stage B uses broadened truncated Gaussians."""
    params = {}
    for name, attr, low, high in SERSIC_PARAMS:
        if stage is None:
            param = uniform_param(name, low, high)
        else:
            mean, sigma = stage.conservative_sigma(name, model="Sersic", attr=attr)
            param = ParamU(
                name, mean, prior_type="truncated_gaussian",
                prior_settings=[mean, sigma], limits=[low, high],
            )
            param.to_dynamic()
        params[attr] = param
    return SersicEllipse(Ie=1.0, **params)


def annular_source_seed(signal, noise_map, data_mask, *, dpix=DPIX):
    """Construct a padded arc annulus from SNR; True means excluded."""
    signal = np.asarray(signal)
    noise_map = np.asarray(noise_map)
    data_mask = np.asarray(data_mask, dtype=bool)
    if signal.shape != noise_map.shape or signal.shape != data_mask.shape or signal.ndim != 2:
        raise ValueError("signal, noise_map and data_mask must be same-shaped 2D arrays")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(noise_map)) or np.any(noise_map <= 0):
        raise ValueError("signal and noise must be finite and noise must be positive")
    labels, _ = label((signal / noise_map > 3.0) & ~data_mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    seed = (labels > 0) & (sizes[labels] >= 5)
    if not np.any(seed):
        raise ValueError("No arc seed remains above SNR 3 after removing small components")
    seed = binary_dilation(seed, iterations=1) & ~data_mask
    ny, nx = signal.shape
    x = (np.arange(nx) - (nx - 1) / 2) * dpix
    y = (np.arange(ny) - (ny - 1) / 2) * dpix
    xx, yy = np.meshgrid(x, y)
    radius = np.hypot(xx, yy)
    r_inner = max(0.0, float(np.min(radius[seed])) - 2 * dpix)
    r_outer = float(np.max(radius[seed])) + 2 * dpix
    source_seed_mask = data_mask | (radius < r_inner) | (radius > r_outer)
    return source_seed_mask, (r_inner, r_outer)


def read_data(data_dir):
    data_dir = Path(data_dir)
    return load_lens_data(
        image_path=data_dir / "image.fits",
        noise_path=data_dir / "noise.fits",
        psf_path=data_dir / "psf.fits",
        mask_path=data_dir / "mask.fits",
    )


def build_stage_a(image_data, noise_map, psf_kernel, mask):
    """SIE+shear, an MGE source and a Sersic lens light with joint NNLS."""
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
    source = [GaussianEllipse(sigma=float(width), flux=1.0, **geometry) for width in widths]
    phys = PhysicalModel(lens_mass=[sie, shear], source_light=source, lens_light=[sersic_lens()])
    return ImageProbModel(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel, dpix=DPIX,
        nsub=NSUB, mask=mask, phys_model=phys, use_linear=True, solver_type="nnls",
    )


def _mass_from_stage(stage):
    epl = EPL(
        theta_E=stage.gaussian("theta_E", model="EPL", attr="theta_E", limits=[0.3, 3.0]),
        gamma=uniform_param("gamma", 1.2, 2.8),
        e1=stage.gaussian("e1_mass", model="EPL", attr="e1", target="e1", limits=[-0.9, 0.9]),
        e2=stage.gaussian("e2_mass", model="EPL", attr="e2", target="e2", limits=[-0.9, 0.9]),
        center_x=stage.gaussian(
            "center_x_mass", model="EPL", attr="center_x", target="center_x", limits=[-0.5, 0.5],
        ),
        center_y=stage.gaussian(
            "center_y_mass", model="EPL", attr="center_y", target="center_y", limits=[-0.5, 0.5],
        ),
    )
    shear = Shear(
        gamma1=stage.gaussian("gamma1", model="Shear", attr="gamma1", limits=[-0.5, 0.5]),
        gamma2=stage.gaussian("gamma2", model="Shear", attr="gamma2", limits=[-0.5, 0.5]),
    )
    return epl, shear


def _mass_from_truth(truth):
    """Reproduce the original single-stage mock's truth-centered priors."""
    mass, shear = truth["mass"], truth["shear"]
    epl = EPL(
        theta_E=gaussian_param("theta_E", mass["theta_E"], 0.1, [0.3, 3.0]),
        gamma=uniform_param("gamma", 1.2, 2.8),
        e1=gaussian_param("e1", mass["e1"], 0.1, [-0.9, 0.9]),
        e2=gaussian_param("e2", mass["e2"], 0.1, [-0.9, 0.9]),
        center_x=gaussian_param("center_x", mass["center_x"], 0.05, [-0.5, 0.5]),
        center_y=gaussian_param("center_y", mass["center_y"], 0.05, [-0.5, 0.5]),
    )
    return epl, Shear(
        gamma1=gaussian_param("gamma1", shear["gamma1"], 0.05, [-0.5, 0.5]),
        gamma2=gaussian_param("gamma2", shear["gamma2"], 0.05, [-0.5, 0.5]),
    )


def build_joint(
    image_data,
    noise_map,
    psf_kernel,
    data_mask,
    seed_mask,
    positions,
    *,
    stage=None,
    truth=None,
    adaptive_reg_rho=0.0,
    adapt_image=None,
    source_grid_type="mixture_cdf",
):
    """Build a PCG joint inversion, using either Stage A or mock truth priors."""
    if (stage is None) == (truth is None):
        raise ValueError("Provide exactly one of stage or truth")
    epl, shear = _mass_from_stage(stage) if stage is not None else _mass_from_truth(truth)
    source = PixelizedSourceModel(
        n=SINGLE_STAGE_SOURCE_N if truth is not None else PIPELINE_SOURCE_N,
        source_grid_type=source_grid_type,
        interpolation=os.environ.get("TINYLENS_SOURCE_INTERPOLATION", "bilinear"),
        regularization_type="first-order",
        log_lambda_reg=uniform_param("log_lambda_reg", float(np.log(1e-3)), float(np.log(1e4))),
        adaptive_reg_rho=adaptive_reg_rho,
    )
    phys = PhysicalModel(
        lens_mass=[epl, shear], source_light=[source], lens_light=[sersic_lens(stage)],
    )
    pos_config = {
        "positions": np.asarray(positions, dtype=float).tolist(),
        "threshold_arcsec": 0.3,
        "min_log_like": -1.0e10,
    }
    model = PixelizedImageProbModelOperator(
        image_data=image_data, noise_map=noise_map, psf_kernel=psf_kernel,
        dpix=DPIX, nsub=NSUB, phys_model=phys, mask=data_mask, source_seed_mask=seed_mask,
        source_support_mask=seed_mask,
        adapt_image=adapt_image,
        position_likelihood=pos_config, solver_type="pcg",
        evidence_logdet="block", block_size=10,
    )
    return model, source, pos_config


def solve_positions(mass, source_x, source_y):
    solver = PointSourceProbModel(
        phys_model=mass, observed_positions=[[0.0, 0.0]], position_sigma=[0.01],
        source_x=source_x, source_y=source_y, source_position_fixed=True,
        solver="optimization",
        solver_config={
            "initial_range": 3.0, "n_x": 200, "n_y": 200, "k_keep": 30,
            "num_iters": 20, "tolerance": 5.0e-4, "cluster_tol": 0.08,
        },
    )
    positions, _ = solver.solve_image_positions()
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 2:
        raise RuntimeError(f"Expected at least two image positions, got shape {positions.shape}")
    if not np.isfinite(positions).all():
        raise RuntimeError("The position solver returned non-finite positions")
    return positions


def stage_a_positions(stage):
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
    return solve_positions(mass, med["center_x_src"], med["center_y_src"])


def truth_positions(truth):
    mass = PhysicalModel(
        lens_mass=[EPL(**truth["mass"]), Shear(**truth["shear"])],
        source_light=[], lens_light=[],
    )
    return solve_positions(mass, truth["source"]["center_x"], truth["source"]["center_y"])


def stage_a_components(model, stage):
    """Evaluate the joint NNLS model at the Stage A marginal medians."""
    params = [stage.median(name) for name in stage.param_names]
    model.set_values(params)
    source_image, lens_image, amplitudes = model.forward_model(
        use_linear=True, return_intensity=True, ret_each_plane=True,
        image_map=model.image_data, noise_map=model.noise_map,
    )
    source_image, lens_image, amplitudes = map(np.asarray, (source_image, lens_image, amplitudes))
    if not all(np.isfinite(x).all() for x in (source_image, lens_image, amplitudes)):
        raise RuntimeError("Stage A median model returned non-finite components")
    if np.any(amplitudes < 0):
        raise RuntimeError("Stage A median NNLS intensities are negative")
    return source_image, lens_image, amplitudes


def new_output_dir(name):
    root = ROOT / name
    root.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run_", dir=root))


def save_stage(stage, path, *, extra=None):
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


def save_seed(path, seed_mask):
    fits.writeto(path, np.asarray(seed_mask, dtype=np.uint8), overwrite=False)


def _core_aperture_fluxes(source, result, truth):
    """Compare source-plane flux in apertures centered on the injected Sersic."""
    core = truth.get("compact_source", truth["source"])
    radius = core["R_sersic"]
    n = 128
    step = 2 * radius / n
    dx, dy = make_grid_2d(n, step)
    x, y = dx + core["center_x"], dy + core["center_y"]
    weights, indices, _ = result.source_grid.stencil(
        x, y, interpolation=source.interpolation,
    )
    fitted = jnp.sum(weights * result.source_pixels[indices], axis=1).reshape(x.shape)
    sersic = SersicEllipse(**core).light(x=x, y=y)
    injected = sersic
    if "compact_source" in truth:
        injected = injected + GaussianEllipse(**truth["source"]).light(x=x, y=y)
    radius_squared = dx**2 + dy**2

    fluxes = []
    for aperture_radius in (radius / 2, radius):
        aperture = radius_squared <= aperture_radius**2
        truth_flux = float(jnp.sum(jnp.where(aperture, injected, 0))) * step**2
        fitted_flux = float(jnp.sum(jnp.where(aperture, fitted, 0))) * step**2
        fluxes.append({
            "radius_arcsec": aperture_radius,
            "truth_flux": truth_flux,
            "sersic_truth_flux": float(jnp.sum(jnp.where(aperture, sersic, 0))) * step**2,
            "fitted_flux": fitted_flux,
            "fractional_flux_error": (fitted_flux - truth_flux) / truth_flux,
        })
    return fluxes


def plot_joint(model, source, stage, image_data, noise_map, mask, path, *, truth=None):
    """Plot the median reconstruction and separate image-plane components."""
    med = stage.medians()
    params = jnp.asarray([med[name] for name in stage.param_names])
    result, diag = model.evaluate_with_diagnostics(params, include_components=True)
    require_valid_reconstruction(result, diag, context="plotting joint reconstruction")
    save_source_record(Path(path).with_suffix(".source.pkl"), diag)
    if diag.evidence_valid is False:
        raise RuntimeError(f"Invalid joint evidence: {diag.evidence_invalid_reason}")
    n_data = int((~mask).sum())
    chi2_per_data = float(diag.chi2) / n_data
    image_extent = [-image_data.shape[1] * DPIX / 2, image_data.shape[1] * DPIX / 2,
                    -image_data.shape[0] * DPIX / 2, image_data.shape[0] * DPIX / 2]
    grid = result.source_grid
    vmax = np.nanpercentile(image_data[~mask], 99.5)
    source_title = f"Source (lambda={diag.lambda_reg:.2e}, rho={diag.adaptive_reg_rho:.2f})"
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    panels = (
        (image_data, "Data", image_extent, "viridis", 0, vmax),
        (np.asarray(result.model_image), "Joint model", image_extent, "viridis", 0, vmax),
        (np.where(mask, np.nan, np.asarray(diag.normalized_residuals)),
         f"Residual (sigma), chi2/N={chi2_per_data:.3f}", image_extent, "RdBu_r", -3, 3),
        (np.asarray(diag.lens_light_image), "Lens light", image_extent, "viridis", 0, vmax),
        (np.asarray(diag.source_image), "Lensed source", image_extent, "viridis", 0, vmax),
    )
    for ax, (image, title, extent, cmap, vmin, vmax_panel) in zip(axes.flat, panels):
        draw_image_panel(ax, image, title=title, xlabel="arcsec", extent=extent,
                         cmap=cmap, vmin=vmin, vmax=vmax_panel)
    # Source nodes are not evenly spaced in physical coordinates.
    source_ax = axes[1, 2]
    mesh = source_ax.pcolormesh(
        np.asarray(grid.x_axis), np.asarray(grid.y_axis),
        np.asarray(result.source_pixels).reshape(source.n, source.n),
        shading="nearest", cmap="viridis",
    )
    source_ax.set(title=source_title, xlabel="arcsec", aspect="equal")
    fig.colorbar(mesh, ax=source_ax, fraction=0.046, pad=0.04)
    axes[0, 0].set_ylabel("arcsec")
    axes[1, 0].set_ylabel("arcsec")
    with ck.ActiveContext(model):
        model.fill_params(params)
        overlay_critical_and_caustics(
            image_axes=[axes[0, 0], axes[0, 1], axes[1, 1]],
            source_ax=axes[1, 2], lens_mass=model.phys_model,
        )
    fig.suptitle(f"EPL+Shear, Sersic lens light, pixelized source (gamma={med['gamma']:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    metrics = {
        "source_grid_type": source.source_grid_type,
        "source_x_arcsec": np.asarray(grid.x_axis).tolist(),
        "source_y_arcsec": np.asarray(grid.y_axis).tolist(),
        "chi2": float(diag.chi2),
        "n_data": n_data,
        "chi2_per_data": chi2_per_data,
        "lens_light_intensity": np.asarray(result.lens_amplitudes).tolist(),
        "adaptive_reg_rho": float(diag.adaptive_reg_rho),
        "solver_converged": bool(result.solver_info.converged),
        "solver_iterations": int(result.solver_info.n_iter),
        "source_interpolation": source_interpolation_metadata(source.interpolation),
        "position_max_separation": None if diag.position is None else diag.position.max_separation,
        "position_penalty": None if diag.position is None else diag.position.penalty,
    }
    if truth is not None and (
        "compact_source" in truth or "R_sersic" in truth.get("source", {})
    ):
        metrics["core_apertures"] = _core_aperture_fluxes(source, result, truth)
    return metrics
