"""Single-stage joint mock fit with constant or adaptive source regularization.

This idealized control uses truth-based image positions, an ideal arc seed,
and truth-centered mass priors. The ideal arc guides the default MixCDF
grid and optional luminosity weighting independently.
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

import numpy as np
from astropy.io import fits
from nautilus import Sampler

from TinyLensGpu.example_support import SamplingConfig, run_sampling, source_interpolation_metadata

ROOT = Path(__file__).resolve().parent


def main(
    data_dir=ROOT / "data", *, n_live=200, n_eff=800, adaptive_reg=False,
    source_grid="mixture_cdf",
):
    # These imports initialize JAX and belong in the fitting process.
    from epl_lens_light_utils import (
        build_joint, new_output_dir, plot_joint, read_data, save_stage, truth_positions,
        uniform_param,
    )

    data_dir = Path(data_dir)
    image, noise, psf, data_mask = read_data(data_dir)
    seed_mask = np.asarray(fits.getdata(data_dir / "source_seed_mask.fits"), dtype=bool)
    with (data_dir / "truth.json").open() as stream:
        truth = json.load(stream)
    positions = truth_positions(truth)
    tag = "single-adpt" if adaptive_reg else "single"
    print(f"[{tag}] Truth-predicted image positions:\n{positions}")
    print(f"[{tag}] Source grid: {source_grid}")
    rho, adapt_image = 0.0, None
    regularization_metadata = {"regularization": "adaptive" if adaptive_reg else "constant"}
    if adaptive_reg:
        rho = uniform_param("adaptive_reg_rho", 0.0, 20.0)
    if source_grid == "mixture_cdf" or adaptive_reg:
        adapt_image = np.asarray(fits.getdata(data_dir / "arc_ideal.fits"), dtype=np.float32)
    model, source, pos_config = build_joint(
        image, noise, psf, data_mask, seed_mask, positions, truth=truth,
        adaptive_reg_rho=rho, adapt_image=adapt_image, source_grid_type=source_grid,
    )
    if adapt_image is not None:
        regularization_metadata.update(
            adapt_image_origin="ideal_mock_arc", adaptive_reg_envelope=source.adaptive_reg_envelope,
        )
    out = new_output_dir("output_single_adpt_reg" if adaptive_reg else "output_single")
    print(f"[{tag}] Results: {out}")
    start = time.time()
    stage = run_sampling(
        model,
        SamplingConfig(
            n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
            vectorized_chunk_size=4 if source_grid == "mixture_cdf" else None,
            stabilize_weights=True,
            sampler_kwargs={"pool": (None, 4)},
        ),
        tag=tag, sampler_factory=Sampler,
    )
    print(f"[{tag}] Sampling done in {time.time() - start:.1f} s")
    quantiles = save_stage(
        stage, out / "posterior.pkl.gz",
        extra={
            "position_likelihood": pos_config,
            "position_origin": "mock_truth",
            "source_seed_origin": "ideal_mock_arc_snr",
            "source_grid_n": source.n,
            "source_grid_type": source.source_grid_type,
            "data_dir": str(data_dir.resolve()),
            **regularization_metadata,
            **source_interpolation_metadata(source.interpolation),
        },
    )
    metrics = plot_joint(model, source, stage, image, noise, data_mask, out / "fit_model.png", truth=truth)
    lower, median, upper = quantiles["gamma"]
    metrics.update(
        **regularization_metadata,
        gamma={"truth": truth["mass"]["gamma"], "lower": lower, "median": median, "upper": upper},
        log_z=float(stage.log_z),
    )
    with (out / "diagnostics.json").open("x") as stream:
        json.dump(metrics, stream, indent=2)
    print(f"[{tag}] gamma = {median:.4f} [{lower:.4f}, {upper:.4f}] (truth {truth['mass']['gamma']:.4f})")
    print(f"[{tag}] chi2/Ndata = {metrics['chi2_per_data']:.4f}; results: {out}")
    return out


if __name__ == "__main__":
    # Nautilus starts its CPU workers after JAX has initialized.
    multiprocessing.set_start_method("spawn")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--n-live", type=int, default=200)
    parser.add_argument("--n-eff", type=int, default=800)
    parser.add_argument("--adaptive-reg", action="store_true", help="Fit luminosity-weighted regularization.")
    parser.add_argument(
        "--source-grid", choices=("mixture_cdf", "uniform"), default="mixture_cdf",
        help="Dynamic source node placement, independent of --adaptive-reg.",
    )
    main(**vars(parser.parse_args()))
