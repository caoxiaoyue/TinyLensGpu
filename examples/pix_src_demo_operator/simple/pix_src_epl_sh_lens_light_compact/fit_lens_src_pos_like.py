"""Single-stage joint mock fit using ideal arc seed and truth-based positions.

This is an idealized control: its image positions, seed mask and mass-prior
centers use simulated truth. Linear lens/source intensities use joint PCG.
"""

import argparse
import json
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

from epl_lens_light_utils import (
    ROOT, build_joint, new_output_dir, plot_joint, read_data, save_stage, truth_positions,
)


def main(data_dir=ROOT / "data", *, n_live=200, n_eff=800):
    data_dir = Path(data_dir)
    image, noise, psf, data_mask = read_data(data_dir)
    seed_mask = np.asarray(fits.getdata(data_dir / "source_seed_mask.fits"), dtype=bool)
    with (data_dir / "truth.json").open() as stream:
        truth = json.load(stream)
    positions = truth_positions(truth)
    print(f"[single] Truth-predicted image positions:\n{positions}")
    model, source, pos_config = build_joint(
        image, noise, psf, data_mask, seed_mask, positions, truth=truth,
    )
    out = new_output_dir("output_single")
    print(f"[single] Results: {out}")
    start = time.time()
    stage = run_sampling(
        model,
        SamplingConfig(
            n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
            stabilize_weights=True,
        ),
        tag="single", sampler_factory=Sampler,
    )
    print(f"[single] Sampling done in {time.time() - start:.1f} s")
    quantiles = save_stage(
        stage, out / "posterior.pkl.gz",
        extra={
            "position_likelihood": pos_config,
            "position_origin": "mock_truth",
            "source_seed_origin": "ideal_mock_arc_snr",
            "source_grid_n": source.n,
            "data_dir": str(data_dir.resolve()),
            **source_interpolation_metadata(source.interpolation),
        },
    )
    metrics = plot_joint(model, source, stage, image, noise, data_mask, out / "fit_model.png")
    with (out / "diagnostics.json").open("x") as stream:
        json.dump(metrics, stream, indent=2)
    lower, median, upper = quantiles["gamma"]
    print(f"[single] gamma = {median:.4f} [{lower:.4f}, {upper:.4f}]")
    print(f"[single] chi2/Ndata = {metrics['chi2_per_data']:.4f}; results: {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--n-live", type=int, default=200)
    parser.add_argument("--n-eff", type=int, default=800)
    main(**vars(parser.parse_args()))
