"""Two-stage joint EPL/Sersic fit with Stage-A-derived priors and arc seed.

Stage B uses the Stage A lens-light residual for the default MixCDF grid
and, independently, for luminosity weighting with --adaptive-reg.

Stage A fits the same data used by Stage B, so the transferred priors and
model-derived image positions are not independent observations.
"""

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from nautilus import Sampler

from TinyLensGpu.example_support import SamplingConfig, run_sampling, source_interpolation_metadata

ROOT = Path(__file__).resolve().parent


def save_stage_a_mask_preview(image, lens_light, noise, seed_mask, data_mask, path):
    from epl_lens_light_utils import DPIX

    residual = image - lens_light
    extent = [-image.shape[1] * DPIX / 2, image.shape[1] * DPIX / 2,
              -image.shape[0] * DPIX / 2, image.shape[0] * DPIX / 2]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, data, title, cmap, vmin, vmax in (
        (axes[0], lens_light, "Stage A lens light", "viridis", 0, None),
        (axes[1], np.where(data_mask, np.nan, residual / noise), "Residual / noise", "RdBu_r", -5, 5),
        (axes[2], seed_mask, "Arc seed mask (white = excluded)", "gray", 0, 1),
    ):
        im = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("arcsec")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(
    data_dir=ROOT / "data", *, n_live=200, n_eff=800, adaptive_reg=False,
    source_grid="mixture_cdf",
):
    # These imports initialize JAX and belong in the fitting process.
    import jax.numpy as jnp
    from TinyLensGpu.visualizer import plot_model_results

    from epl_lens_light_utils import (
        annular_source_seed, build_joint, build_stage_a, new_output_dir, plot_joint,
        read_data, save_seed, save_stage, stage_a_components, stage_a_positions, uniform_param,
    )

    data_dir = Path(data_dir)
    image, noise, psf, data_mask = read_data(data_dir)
    out = new_output_dir("output_pipeline")
    print(f"Results: {out}")

    model_a = build_stage_a(image, noise, psf, data_mask)
    print("\n[Stage A] SIE + shear + MGE source + Sersic lens light")
    start = time.time()
    stage_a = run_sampling(
        model_a,
        SamplingConfig(
            n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
            vectorized_chunk_size=4, stabilize_weights=True,
            sampler_kwargs={"pool": (None, 4)},
        ),
        tag="stage-A", sampler_factory=Sampler,
    )
    print(f"[Stage A] Sampling done in {time.time() - start:.1f} s")
    save_stage(stage_a, out / "stage_a.pkl.gz", extra={"data_dir": str(data_dir.resolve())})

    source_a, lens_light_a, amplitudes_a = stage_a_components(model_a, stage_a)
    fits.writeto(out / "stage_a_lens_light.fits", lens_light_a.astype(np.float32), overwrite=False)
    fits.writeto(out / "stage_a_lensed_source.fits", source_a.astype(np.float32), overwrite=False)
    residual = image - lens_light_a
    seed_mask, (inner, outer) = annular_source_seed(residual, noise, data_mask)
    save_seed(out / "stage_b_source_seed_mask.fits", seed_mask)
    save_stage_a_mask_preview(image, lens_light_a, noise, seed_mask, data_mask, out / "stage_a_seed.png")
    print(f"[Stage A] Residual arc seed: {inner:.3f}-{outer:.3f} arcsec, {(~seed_mask).sum()} pixels")
    print(f"[Stage A] NNLS intensities: {amplitudes_a}")
    try:
        params_a = jnp.asarray([stage_a.median(name) for name in stage_a.param_names])
        fig, _ = plot_model_results(
            model_a, params_a, save_path=str(out / "stage_a_model.png"),
            title="Stage A: SIE+Shear + MGE source + Sersic lens light",
            show_critical_lines=True, show_caustics=True,
        )
        plt.close(fig)
    except Exception as exc:
        print(f"[Stage A] Plotting failed: {exc}")

    positions = stage_a_positions(stage_a)
    print(f"[Stage A] Predicted image positions:\n{positions}")
    regularization = "adaptive" if adaptive_reg else "constant"
    rho = uniform_param("adaptive_reg_rho", 0.0, 20.0) if adaptive_reg else 0.0
    adapt_image = residual if source_grid == "mixture_cdf" or adaptive_reg else None
    model_b, source, pos_config = build_joint(
        image, noise, psf, data_mask, seed_mask, positions, stage=stage_a,
        adaptive_reg_rho=rho, adapt_image=adapt_image, source_grid_type=source_grid,
    )
    reg_metadata = {"regularization": regularization}
    if adapt_image is not None:
        reference_path = out / "stage_b_adapt_image.fits"
        fits.writeto(reference_path, adapt_image, overwrite=False)
        reg_metadata.update(
            adapt_image_origin="stage_a_lens_light_subtracted_data",
            adapt_image_file=reference_path.name,
            adaptive_reg_envelope=source.adaptive_reg_envelope,
        )
        print(f"[Stage B] Arc reference saved to {reference_path}")
    print("\n[Stage B] EPL + shear + pixelized source + Sersic lens light")
    print(f"[Stage B] Source grid: {source_grid}")
    print(f"[Stage B] Source regularization: {regularization}")
    start = time.time()
    stage_b = run_sampling(
        model_b,
        SamplingConfig(
            n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
            vectorized_chunk_size=4 if source_grid == "mixture_cdf" else None,
            stabilize_weights=True,
            sampler_kwargs={"pool": (None, 4)},
        ),
        tag="stage-B", sampler_factory=Sampler,
    )
    print(f"[Stage B] Sampling done in {time.time() - start:.1f} s")
    quantiles = save_stage(
        stage_b, out / "stage_b.pkl.gz",
        extra={
            "data_dir": str(data_dir.resolve()),
            "position_likelihood": pos_config,
            "position_origin": "stage_a_posterior_medians",
            "source_seed_origin": "stage_a_lens_light_residual_snr",
            "stage_a_medians": stage_a.medians(),
            "source_grid_n": source.n,
            "source_grid_type": source.source_grid_type,
            **reg_metadata,
            **source_interpolation_metadata(source.interpolation),
        },
    )
    # The mock truth is used after fitting to measure reconstruction errors.
    truth_path = data_dir / "truth.json"
    truth = json.loads(truth_path.read_text()) if truth_path.is_file() else None
    metrics = plot_joint(
        model_b, source, stage_b, image, noise, data_mask, out / "stage_b_model.png", truth=truth,
    )
    lower, median, upper = quantiles["gamma"]
    gamma = {"lower": lower, "median": median, "upper": upper}
    if truth is not None:
        gamma["truth"] = truth["mass"]["gamma"]
    metrics.update(reg_metadata, gamma=gamma)
    with (out / "stage_b_diagnostics.json").open("x") as stream:
        json.dump(metrics, stream, indent=2)
    print(f"[Stage B] gamma = {median:.4f} [{lower:.4f}, {upper:.4f}]")
    print(f"[Stage B] chi2/Ndata = {metrics['chi2_per_data']:.4f}; results: {out}")
    return out


if __name__ == "__main__":
    # Nautilus starts its CPU workers after JAX has initialized.
    multiprocessing.set_start_method("spawn")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--n-live", type=int, default=200)
    parser.add_argument("--n-eff", type=int, default=800)
    parser.add_argument(
        "--adaptive-reg", action="store_true",
        help="Use the Stage A lens-light-subtracted image for Stage B adaptive regularization.",
    )
    parser.add_argument(
        "--source-grid", choices=("mixture_cdf", "uniform"), default="mixture_cdf",
        help="Dynamic source node placement, independent of --adaptive-reg.",
    )
    main(**vars(parser.parse_args()))
