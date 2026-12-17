"""Joint mock fit with a dynamic 30x30 MixCDF source grid using the dense Cholesky backend.

The pure lensed arc sets grid weights only. The first-order metric prior
has no luminosity weighting. Positions and mass priors use mock truth.
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from astropy.io import fits
from nautilus import Sampler

from TinyLensGpu.example_support import SamplingConfig, run_sampling, source_interpolation_metadata

from epl_sh_utils import (
    ROOT, annular_source_seed, build_joint, new_output_dir, plot_joint, read_data,
    save_stage, truth_positions,
)


def main(data_dir=ROOT / "data", *, n_live=200, n_eff=800, chunk_size=4):
    data_dir = Path(data_dir)
    image, noise, psf, data_mask = read_data(data_dir)
    arc = np.asarray(fits.getdata(data_dir / "arc_ideal.fits"), dtype=np.float32)
    mask_path = data_dir / "arc_mask.fits"
    if mask_path.exists():
        arc_mask = np.asarray(fits.getdata(mask_path), dtype=bool)
    else:
        # Older mock datasets omit the current simulator's arc mask.
        arc_mask, _ = annular_source_seed(arc, noise, data_mask)
    with (data_dir / "truth.json").open() as stream:
        try:
            truth = json.load(stream)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid truth file in {data_dir}") from exc
    positions = truth_positions(truth)
    print(f"[single-mixcdf-dense] Truth-predicted image positions:\n{positions}")
    model, source, pos_config = build_joint(
        image, noise, psf, data_mask, arc_mask, positions, truth=truth,
        source_n=30, source_grid_type="mixture_cdf", adapt_image=arc,
        backend="dense",
    )
    out = new_output_dir("output_single_mixcdf_dense")
    print(f"[single-mixcdf-dense] Results: {out}")
    start = time.time()
    stage = run_sampling(
        model,
        SamplingConfig(
            n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
            vectorized_chunk_size=chunk_size,
            stabilize_weights=True,
        ),
        tag="single-mixcdf-dense", sampler_factory=Sampler,
    )
    print(f"[single-mixcdf-dense] Sampling done in {time.time() - start:.1f} s")
    quantiles = save_stage(
        stage, out / "posterior.pkl.gz",
        extra={
            "backend": "dense",
            "solver_type": getattr(model, "solver_type"),
            "evidence_logdet": "exact",
            "vectorized_chunk_size": chunk_size,
            "position_likelihood": pos_config,
            "position_origin": "mock_truth",
            "source_seed_origin": "arc_ideal.fits",
            "source_grid_type": getattr(source, "source_grid_type"),
            "mixture_cdf_config": asdict(getattr(source, "mixture_cdf_config")),
            "regularization_geometry": getattr(source, "regularization_geometry"),
            "source_grid_n": getattr(source, "n"),
            "data_dir": str(data_dir.resolve()),
            **source_interpolation_metadata(source.interpolation),
        },
    )
    metrics = plot_joint(model, source, stage, image, noise, data_mask, out / "fit_model.png")
    with (out / "diagnostics.json").open("x") as stream:
        json.dump(metrics, stream, indent=2)
    lower, median, upper = quantiles["gamma"]
    print(f"[single-mixcdf-dense] gamma = {median:.4f} [{lower:.4f}, {upper:.4f}]")
    print(f"[single-mixcdf-dense] chi2/Ndata = {metrics['chi2_per_data']:.4f}; results: {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--n-live", type=int, default=200)
    parser.add_argument("--n-eff", type=int, default=800)
    parser.add_argument("--chunk-size", type=int, default=4)
    main(**vars(parser.parse_args()))
