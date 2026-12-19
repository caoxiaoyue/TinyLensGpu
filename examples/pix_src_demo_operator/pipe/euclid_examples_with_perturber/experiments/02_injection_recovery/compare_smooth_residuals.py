"""Compare saved dense Mass-Control best samples; never rerun inference."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import euclid_slam_pipe as pipe
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.patches import Circle

CASES = ('Original', 'A_arc_center', 'B_arc_peak', 'C_max_snr')
RADIUS = 0.4  # arcsec


def local_stats(residual, template, local):
    """Pearson correlations with the injection and between adjacent pixels."""
    r, t = residual[local], template[local]
    left, right = [], []
    for axis in (0, 1):
        m = np.moveaxis(local, axis, 0)
        z = np.moveaxis(residual, axis, 0)
        pairs = m[:-1] & m[1:]
        left.extend(z[:-1][pairs])
        right.extend(z[1:][pairs])
    return dict(pixels=r.size, rms=np.sqrt(np.mean(r**2)), peak=np.max(np.abs(r)),
                above_3=np.count_nonzero(np.abs(r) > 3),
                neighbor_corr=np.corrcoef(left, right)[0, 1],
                template_corr=np.corrcoef(r, t)[0, 1],
                template_projection=r @ t / np.linalg.norm(t))


def reconstruct(case):
    data, out = case / 'data', case / 'output_slam_dense'
    interpolation = pipe.resolve_stage_source_interpolation(
        out, pipe.STAGE_TAGS, requested=None, resume=True)
    cfg = pipe.PipeConfig(source_interpolation=interpolation, comparison_gamma_prior='refined')
    storage = pipe._storage(out, interpolation)

    def load(tag):
        return pipe.load_stage(storage, tag)

    image, _, psf, bad = pipe.load_lens_data(data, cfg.dpix)
    mask = pipe.make_circular_mask(image.shape, cfg.dpix, cfg.r_out) | bad
    noise = np.asarray(fits.getdata(out / 'stage_refine_mass_noise_map.fits'), dtype=float)
    arc_mask = np.asarray(fits.getdata(out / 'stage_arc_mask.fits'), dtype=bool)
    likelihood: Any  # Caskade injects the parameter vector at runtime.
    likelihood, _ = pipe.build_comparison_likelihood(
        cfg, image_data=image, noise_map=noise, psf_kernel=psf, fit_mask=mask,
        arc_mask=arc_mask, adapt_image=load('pix_src_1')['extra']['arc_model_source'],
        refined=load('refine_mass')['extra']['medians'], pix2=load('pix_src_2')['extra']['medians'],
        lens=load('lens_light')['extra']['medians'], with_subhalo=False)
    control = load('mass_control')
    best = control['extra']['best_sample']
    theta = jnp.asarray([best[n] for n in control['param_names']])
    result, diag = likelihood.evaluate_with_diagnostics(theta, include_components=True)
    pipe.require_valid_reconstruction(result, diag, context='Mass-Control replay')
    model = np.asarray(result.model_image, dtype=float)
    residual = (image - model) / noise
    chi2 = np.sum(residual[~mask]**2)
    np.testing.assert_allclose(chi2, control['extra']['chi2'], rtol=1e-5)

    # Only now read injection truth, for overlays and local measurements.
    try:
        with (data / 'truth.json').open() as stream:
            truth = json.load(stream)['subhalo']
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f'Missing or invalid injection metadata in {data}') from exc
    x, y = truth['center_x'], truth['center_y']
    iy, ix = np.indices(image.shape)
    dx = (ix - (image.shape[1] - 1) / 2) * cfg.dpix - x
    dy = (iy - (image.shape[0] - 1) / 2) * cfg.dpix - y
    # Original coordinates were recorded from a float32 pixel grid.
    local = (~mask) & (np.hypot(dx, dy) <= RADIUS + 1e-6)
    delta = np.asarray(fits.getdata(data / 'perturbation_ideal.fits'), dtype=float)
    stats = dict(case=case.name, x=x, y=y, chi2=chi2,
                 in_arc_mask=not arc_mask.flat[np.argmin(dx**2 + dy**2)],
                 **local_stats(residual, delta / noise, local))
    panels = [image - np.asarray(diag.lens_light_image), delta,
              fits.getdata(data / 'perturbation_snr.fits'), model, residual]
    return stats, np.stack([np.where(mask, np.nan, p) for p in panels])


def main(run_dir):
    rows, panels = zip(*(reconstruct(run_dir / case) for case in CASES))
    out = run_dir / 'comparison'
    out.mkdir(exist_ok=True)
    with (out / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    images = np.stack(panels)
    fig, axes = plt.subplots(4, 5, figsize=(16, 13), layout='constrained')
    titles = ['Data − fitted lens light', 'Injected ΔI', 'Injected ΔI / σ',
              'Mass-Control total', '(Data − model) / σ fit']
    half = images.shape[-1] * pipe.PipeConfig.dpix / 2
    for j, title in enumerate(titles):
        signed = j in (1, 2, 4)
        vmax = np.nanmax(np.abs(images[:, j]))
        if j == 3:
            vmax = np.nanpercentile(images[:, j], 99.5)
        if j == 4:
            vmax = 3.5
        axes[0, j].set_title(title)
        for i, row in enumerate(rows):
            ax = axes[i, j]
            ax.imshow(images[i, j], origin='lower', extent=[-half, half] * 2,
                           cmap='RdBu_r' if signed else 'viridis',
                           vmin=-vmax if signed else 0, vmax=vmax)
            ax.scatter(row['x'], row['y'], facecolors='none', edgecolors='black' if signed else 'white', s=48)
            ax.set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6))
            if j == 0:
                ax.set_ylabel(f"{row['case']}\n({row['x']:.2f}, {row['y']:.2f})")
            if j == 4:
                ax.add_patch(Circle((row['x'], row['y']), RADIUS, fill=False, ls='--', lw=1))
        fig.colorbar(axes[0, j].images[0], ax=axes[:, j], location='bottom', shrink=0.85, extend='both' if j == 4 else 'neither')
    fig.suptitle('Mass-Control best samples | arcsec | dashed aperture: 0.4 arcsec')
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    main(parser.parse_args().run_dir)
