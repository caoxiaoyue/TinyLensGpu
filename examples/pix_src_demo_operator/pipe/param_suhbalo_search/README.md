# Euclid-like subhalo search

This example maintains its own pipeline. The smooth stages follow the Euclid
DR1 workflow, and the matched comparison follows the J0946 null/alternative
design. Neither other example is needed to run this one.

## Inputs and runs

Run `pipeline.py` on a directory with `data.fits`, `noise_map.fits`, `psf.fits`
and optionally a binary `contamination_mask.fits` (`1` means excluded).
The mock's `image.fits` and `noise.fits` are accepted as alternative names
for the same inputs. The pipeline does not load `truth.json`, the simulated
arc or light, or the simulator's fit and source-seed masks.

Stage A needs positions for at least two counterimages of one source
feature, in arcseconds relative to the cutout center (x increases with
column; y with row). Supply `stage_a_predicted_image_family.json` in the
data directory, `--position-file`, or repeated `--stage-a-position X Y`.
Use identified positions or predictions from an earlier fit, not injection
truth. The following positions for the default, seed-42 mock come from the
two strongest distinct peaks at radii 0.5 to 1.6 arcsec in the noisy image
after subtracting its azimuthal median radial profile. They constrain the
smooth initialization, not the search area.

```bash
# Generate the mock only if data/ has not already been populated.
python sim.py --data-dir data

python pipeline.py --data-dir data --out-dir output_injection \
    --stage-a-position -0.85 -0.25 --stage-a-position 0.85 0.85

# For a real cutout using its own position sidecar:
python pipeline.py --data-dir /path/to/lens_fits --out-dir output_real
```

The default run uses the original smooth-stage sampling budgets, four
subpixels per axis, and a 60 x 60 source grid. Both comparison arms use
1000 live points and target 1500 effective samples. Use `--stop-after b` to
inspect the automatically derived arc mask; `--skip-done` resumes stages
whose checkpoint settings match. A changed observation or Stage A setup
should use a new output directory.

## Stages

| Stage | Procedure |
| --- | --- |
| A | SIE + shear and 2-MGE foreground plus 1-MGE source fit with NNLS. Export the best sampled light models. |
| B | Derive the arc mask from the lens-subtracted observation, PSF, and Stage A predictions; predict image positions for C. |
| C | Fit SIE + shear with a pixelized source on the lens-subtracted annulus, jointly sampling the regularization strength. |
| D | Return to the original full-circle image; hold C's mass and regularization fixed, fit double-Sersic shapes, and jointly solve their amplitudes and the source pixels. |
| F | Use D residuals to trigger core noise rescaling only if needed. Update the position check from C, fix D's foreground-light shapes, and sample EPL + shear and source regularization on the full image. |
| G / H | Refit the smooth model without / with a Pseudo-Jaffe subhalo, sharing the observation, noise from F, masks, position check, foreground-light shapes, solver, and one padded fixed pixelized source grid. |

G/H use the same bounded uniform priors around F's posterior medians for
the smooth mass and source parameters. Default half-widths are 10% in
`theta_E`, 0.2 in EPL slope, 0.1 per ellipticity component, 0.05 arcsec per
mass-center coordinate, 0.05 per shear component, and 0.5 dex in source
regularization strength. The source box has 0.25 arcsec of extra padding
on each side. H samples `b_sub` uniformly in `[0, 0.10]` arcsec and its
position uniformly in `[-2, 2]` arcsec on each axis; its tidal radius is
derived from the sampled `b_sub` and host `theta_E`. The two arms share
the optional settings for co-centering, adaptive regularization, and
line-of-sight components if enabled.

## Results and checks

`subhalo_comparison.json` reports `logZ(H) - logZ(G)`, prior limits and
edge diagnostics, fits, and posterior summaries. `subhalo_posterior.png`
shows the position and strength posterior; `stage_g_model.png` and
`stage_h_model.png` show the best sampled fits and residuals. In full
searches the position posterior can be multimodal, so use the plot or
weighted samples in `stage_h.pkl`, not only the marginal medians.

F's evidence is not a comparison baseline. The shared priors, source
geometry, position check, and noise calibration come from the fitted data;
the evidence difference is conditional on those choices and on the
pixelized solver's evidence approximation. Inspect shared prior edges and
the fraction of Stage B seed rays falling outside the shared source box
at the best draws. If conclusions depend on an edge or the grid, adjust
`--comparison-prior-scale` or `--comparison-source-padding` and rerun
both arms. Use a noisy no-subhalo control and independent sampler runs
before interpreting a candidate as a detection.
