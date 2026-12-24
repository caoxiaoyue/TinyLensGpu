"""Fit the high-resolution EPL mock with two MGE foregrounds and a 30x30 MixCDF source.

Each group has its own centre and ellipticity. All 40 Gaussian fluxes and
900 source intensities are solved together. The ideal arc, positions and
mass priors follow the single-stage Sérsic control. Use --noiseless to
remove the random noise realization while retaining the same noise map.
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from astropy.io import fits
from epl_lens_light_utils import (
    DPIX,
    ROOT,
    annular_source_seed,
    build_joint,
    gaussian_param,
    new_output_dir,
    plot_joint,
    read_data,
    save_stage,
    truth_positions,
    uniform_param,
)

from TinyLensGpu.example_support import (
    SamplingConfig,
    run_sampling,
    source_interpolation_metadata,
)
from TinyLensGpu.example_support.mge import dense_mge_inputs, pixelized_mge_precision
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.PhysicalModel import GaussianEllipse
from TinyLensGpu.utils import generate_radial_basis_knots
from TinyLensGpu.utils.fast_nnls.precision import enable_x64

CONFIG = SimpleNamespace(backend="dense", nsrc=30, n_gaussians_lens=20)


def lens_widths():
    """Apply the Euclid SLAM knot rule to this mock's 0.05 arcsec pixels and 2 arcsec aperture."""
    return generate_radial_basis_knots(
        dpix=DPIX, n_sigmas=CONFIG.n_gaussians_lens, mode="mge",
        log_rmin=np.log10(max(0.25 * DPIX, 0.02)), log_rmax=np.log10(2.0),
    )


def double_mge():
    """Use independent geometry priors and shared geometry within each SLAM MGE group."""
    bases = []
    for group in (1, 2):
        geometry = {}
        for name in ("center_x", "center_y"):
            center = ParamU(
                f"{name}_lens_{group}", 0.0, prior_type="truncated_gaussian",
                prior_settings=[0.0, 0.1], limits=[-0.3, 0.3],
            )
            center.to_dynamic()
            geometry[name] = center
        for name in ("e1", "e2"):
            geometry[name] = gaussian_param(f"{name}_lens_{group}", 0.0, 0.3, [-0.9, 0.9])
        for i, sigma in enumerate(lens_widths()):
            bases.append(GaussianEllipse(
                sigma=ParamU(f"sigma_lens_{group}_{i}", float(sigma)),
                flux=ParamU(f"flux_lens_{group}_{i}", 1.0), **geometry,
            ))
    return bases


def mock_inputs(data_dir, noiseless):
    image, noise, psf, mask = read_data(data_dir)
    arc = np.asarray(fits.getdata(data_dir / "arc_ideal.fits"), dtype=np.float32)
    if noiseless:
        image = arc + np.asarray(fits.getdata(data_dir / "lens_light_ideal.fits"), dtype=np.float32)
    mask_path = data_dir / "arc_mask.fits"
    if mask_path.exists():
        arc_mask = np.asarray(fits.getdata(mask_path), dtype=bool)
    else:
        arc_mask, _ = annular_source_seed(arc, noise, mask)
    truth = json.loads((data_dir / "truth.json").read_text())
    return image, noise, psf, mask, arc, arc_mask, truth


def main(
    data_dir=ROOT / "data", *, output_dir=None, noiseless=False, solver="nnls",
    adaptive_reg=True, n_live=200, n_eff=800, chunk_size=4, seed=726091,
):
    data_dir = Path(data_dir)
    image, noise, psf, mask, arc, arc_mask, truth = mock_inputs(data_dir, noiseless)
    positions = truth_positions(truth)
    if output_dir is None:
        out = new_output_dir("output_single_mixcdf_dense_mge")
    else:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=False)

    # The two groups can have nearly coincident columns. Match the SLAM
    # precision policy throughout construction, JIT lowering and replay.
    precision = pixelized_mge_precision(CONFIG, mask) if solver == "nnls" else enable_x64()
    with precision:
        image, noise, psf = dense_mge_inputs(image, noise, psf)
        rho = uniform_param("adaptive_reg_rho", 0.0, 20.0) if adaptive_reg else 0.0
        model, source, pos = build_joint(
            image, noise, psf, mask, arc_mask, positions, truth=truth,
            source_n=CONFIG.nsrc, source_grid_type="mixture_cdf", adapt_image=arc,
            backend=CONFIG.backend, dense_solver=solver, adaptive_reg_rho=rho,
            lens_light=double_mge(),
        )
        print(f"Output {out} | {solver} | {image.dtype} | noiseless={noiseless}")
        print(f"Fit pixels {model.data_1d.size} | arc pixels {np.count_nonzero(~arc_mask)}")
        # The MGE groups are exchangeable. Use a single actual sample for
        # the reconstructed image to avoid mixing their marginal medians.
        best = {}

        def record_best(sampler, stage):
            points, _, log_l = sampler.posterior()
            best.update(zip(stage.param_names, points[np.argmax(log_l)].tolist()))

        stage = run_sampling(
            model,
            SamplingConfig(
                n_live=n_live, n_eff=n_eff, vectorized=True, n_batch=100,
                vectorized_chunk_size=chunk_size, stabilize_weights=True,
                sampler_kwargs={"seed": seed},
            ),
            tag="double-mge", after_sample=record_best,
        )
        quantiles = save_stage(
            stage, out / "posterior.pkl.gz",
            extra={
                "backend": CONFIG.backend, "solver_type": solver, "seed": seed,
                "n_live": n_live, "n_eff": n_eff, "vectorized_chunk_size": chunk_size,
                "evidence_mode": model.evidence_mode, "evidence_logdet": "exact",
                "evidence_approximation": "unconstrained_curvature" if solver == "nnls" else None,
                "lens_light_model": "2-mge-decoupled", "sigmas_per_group": lens_widths().tolist(),
                "lens_light_regularization": float(model.eps_reg), "max_likelihood_values": best,
                "position_likelihood": pos, "position_origin": "mock_truth",
                "source_seed_origin": "arc_ideal.fits", "source_grid_type": source.source_grid_type,
                "mixture_cdf_config": asdict(source.mixture_cdf_config),
                "regularization_geometry": source.regularization_geometry,
                "adaptive_reg_sampled": adaptive_reg, "source_grid_n": source.n,
                "data_dir": str(data_dir.resolve()), "noiseless": noiseless,
                **source_interpolation_metadata(source.interpolation),
            },
        )
        metrics = plot_joint(
            model, source, stage, image, noise, mask, out / "fit_model.png",
            parameters=best, lens_label="2-MGE (maximum likelihood)",
        )
    metrics["reconstruction"] = "maximum_likelihood"
    (out / "diagnostics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    lo, med, hi = quantiles["gamma"]
    print(f"Posterior gamma = {med:.5f} [{lo:.5f}, {hi:.5f}]")
    return out


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run.")
    parser.add_argument("--noiseless", action="store_true", help="Sum the ideal arc and lens light.")
    parser.add_argument("--solver", choices=("nnls", "cholesky"), default="nnls")
    parser.add_argument("--adaptive-reg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-live", type=int, default=200)
    parser.add_argument("--n-eff", type=int, default=800)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=726091, help="Nautilus sampling seed.")
    return main(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    cli()
