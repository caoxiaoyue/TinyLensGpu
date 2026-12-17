"""Single-stage joint mock fit using luminosity-weighted adaptive source regularization.

Idealized control paired with ``fit_lens_src_pos_like.py``: uses the same
truth-derived image positions, ideal arc mask, and mass priors,
while sampling ``adaptive_reg_rho`` jointly with ``arc_ideal.fits`` as the
reference ``adapt_image``.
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

from epl_sh_utils import (
    ROOT, build_joint, new_output_dir, plot_joint, read_data, save_stage,
    truth_positions, uniform_param,
)


def main(data_dir=ROOT / "data", *, n_live=200, n_eff=800):
    data_dir = Path(data_dir)
    image, noise, psf, data_mask = read_data(data_dir)
    arc_mask = np.asarray(fits.getdata(data_dir / "arc_mask.fits"), dtype=bool)
    adapt_image = np.asarray(fits.getdata(data_dir / "arc_ideal.fits"), dtype=np.float32)
    with (data_dir / "truth.json").open() as stream:
        truth = json.load(stream)
    positions = truth_positions(truth)
    print(f"[single-adpt] Truth-predicted image positions:\n{positions}")

    rho = uniform_param("adaptive_reg_rho", 0.0, 20.0)
    model, source, pos_config = build_joint(
        image, noise, psf, data_mask, arc_mask, positions,
        truth=truth, adaptive_reg_rho=rho, adapt_image=adapt_image,
    )
    out = new_output_dir("output_single_adpt_reg")
    print(f"[single-adpt] Results: {out}")
    start = time.time()
    stage = run_sampling(
        model,
        SamplingConfig(
            n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
            stabilize_weights=True,
        ),
        tag="single-adpt", sampler_factory=Sampler,
    )
    print(f"[single-adpt] Sampling done in {time.time() - start:.1f} s")
    quantiles = save_stage(
        stage, out / "posterior.pkl.gz",
        extra={
            "position_likelihood": pos_config,
            "position_origin": "mock_truth",
            "source_seed_origin": "ideal_mock_arc_snr",
            "adapt_image_origin": "ideal_mock_arc",
            "adaptive_reg_envelope": source.adaptive_reg_envelope,
            "source_grid_n": getattr(source, "n"),
            "data_dir": str(data_dir.resolve()),
            **source_interpolation_metadata(source.interpolation),
        },
    )
    metrics = plot_joint(model, source, stage, image, noise, data_mask, out / "fit_model.png")
    assert stage.log_z is not None
    metrics["log_z"] = float(stage.log_z)
    with (out / "diagnostics.json").open("x") as stream:
        json.dump(metrics, stream, indent=2)
    g_lo, g_med, g_hi = quantiles["gamma"]
    r_lo, r_med, r_hi = quantiles["adaptive_reg_rho"]
    print(f"[single-adpt] gamma = {g_med:.4f} [{g_lo:.4f}, {g_hi:.4f}]")
    print(f"[single-adpt] adaptive_reg_rho = {r_med:.4f} [{r_lo:.4f}, {r_hi:.4f}]")
    print(f"[single-adpt] log_z = {stage.log_z:.3f}, chi2/Ndata = {metrics['chi2_per_data']:.4f}; results: {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--n-live", type=int, default=200)
    parser.add_argument("--n-eff", type=int, default=800)
    main(**vars(parser.parse_args()))
