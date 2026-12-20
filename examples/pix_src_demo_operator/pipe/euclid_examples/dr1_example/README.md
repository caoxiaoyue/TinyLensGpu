# Euclid DR1 VIS lens modeling

Run the smooth lens model from this directory in the `tinylens_gpu` environment:

```bash
python euclid_slam_pipe.py --lens EUCL-DR1-L015334
```

The default run uses DR1 multiple-image positions, Dense + Cholesky, and stops after **Refine-Mass**. It does not search for a perturber. Use `--help` to list lens directories and options.

## Inputs

`dr1_data.py` reads `VIS_BGSUB`, `VIS_RMS`, and `VIS_PSF` from the single `Tile*.fits` in `data/<lens>/`. No FITS arrays are flipped. The loader checks the WCS scale and orientation, clips negative PSF values to zero and normalizes the kernel. The fit excludes pixels outside a centered 3.5″ circle (`--r-out`) and pixels marked 1 in `artefact_binary.fits`. In the pipeline masks, `True` means **excluded**. The arc mask is derived separately from the lens-light residual.

See [the data guide](data/README.md) for units, coordinates and an overlay check. The pipeline does not use the light center, mass parameters or selection statistics in `positions_meta.json` to set priors.

## Position constraints

```bash
# Original model-derived positions; does not read positions.json
python euclid_slam_pipe.py --lens EUCL-DR1-L015334 --no-dr1-positions
```

| Stage | Default | `--no-dr1-positions` |
| --- | --- | --- |
| Init-Mass | DR1, 0.30″ | No constraint |
| Arc-Mask | Pass DR1 positions to Pix-Src-1 | Solve positions from the Init-Mass medians |
| Pix-Src-1 | DR1, 0.30″ | Arc-Mask positions, 0.25″ |
| Refine-Mass | DR1, 0.30″ | Solve from Pix-Src-1, falling back to Arc-Mask positions, 0.25″ |

Other stages have no direct position penalty. The default mode reads `(y, x)` pairs from `positions.json` and passes `(x, -y)` in arcseconds to TinyLensGpu. Missing or malformed annotations stop the run rather than switching modes.

The threshold is the maximum allowed **pairwise source-plane separation** of the back-projected positions, not an image-plane uncertainty. For separation `d` and threshold `t`, the added log likelihood is `-1e10 * (1 - exp(-max(0, d - t) / t))`. It is zero at or below the threshold.

## Position-guided annular mask

The default is `--arc-mask annular` with 0.1″ padding on each edge. Use `--arc-mask physics` for the original mask. To inspect the default mask before pixelized fitting, run:

```bash
python euclid_slam_pipe.py --lens EUCL-DR1-L015334 --stop-after arc-mask
```

This uses DR1 positions unless `--no-dr1-positions` is set, in which case Init-Mass predicts the positions. The algorithm labels eight-connected pixels with `(VIS − lens light) / RMS > 3` inside the fit. It combines every component with a pixel center within 0.2″ of at least one position. These are image-plane distances, unrelated to the source-plane likelihood threshold.

The inner and outer radii about the Init-Mass lens-light center are rounded outward to multiples of the pixel scale. Both edges then expand by 0.1″. The full annulus includes faint gaps but excludes masked pixels. Adjust `--arc-snr-threshold`, `--arc-position-tolerance` and `--arc-padding` to change these defaults. Use `--arc-padding 0` for the tight ring. No match stops the run; check `arc_mask_info.diagnostics.unmatched_positions` in `stage_arc_mask_meta.json` for partial matches (zero-based indices).

Annular runs append `_annular` to the default output directory. Keep the same options when resuming. Use separate `--out-dir` paths to retain different padding or threshold experiments.

## Stages and diagnostics

1. `init-mass`: fit SIE + external shear, two shared-center lens-light MGEs and an MGE source with NNLS amplitudes.
2. `arc-mask`: subtract the fitted lens light and automatically select arc pixels within the fit region. Inspect `stage_arc_mask_check.png`.
3. `pix-src-1`: fit SIE + shear and regularization strength using a brightness-adaptive MixCDF source grid on the lens-subtracted arc pixels.
4. `pix-src-2`: fix the Pix-Src-1 mass and fit regularization strength and adaptive weighting.
5. `lens-light`: fit double-Sérsic lens light jointly with the pixelized source over the full fit region, retaining the arc mask for source support.
6. `refine-mass`: rescale core noise using Lens-Light residuals and fit EPL + shear with fixed source hyperparameters. Inspect `stage_refine_mass_model.png` and `stage_refine_mass_summary.json` for residuals, prior edges, position penalty and core source flux.

`stage_init_mass_positions.png` (maximum-likelihood sample) and `stage_refine_mass_positions.png` (posterior medians) show the VIS positions and their back-projections with the maximum separation and threshold. In automatic mode, the initial plot becomes available at Arc-Mask, when the positions are first solved.

## Source-plane plot zoom

Pixelized diagnostic plots (`stage_*_model.png`) zoom the source-plane panel to the source by default ("auto": flux-weighted quantile box plus a minimum span and padding). Auto zoom expands the shorter side to make a square. The main panel and full-grid inset share the zoom-window color scale. The inset marks the zoom box and occupies the corner with the least positive flux. Manual boxes retain their exact aspect ratio. Both source panels in `perturber_comparison.png` use the same plotting rules; specify a manual box for identical coordinates. Use `--source-zoom full` for the original full-grid view, or set the box manually with `--source-zoom-box XMIN XMAX YMIN YMAX` (arcsec, mutually exclusive with `--source-zoom full`). `--source-zoom-quantile` (default 0.995) and `--source-zoom-min-span` (default 0.3 arcsec) tune the auto box. These options affect plotting only and are not part of checkpoint matching.

Auto framing ignores cells below 3% of the finite positive peak before computing area-weighted marginal flux quantiles. This is a display heuristic, not a detection threshold. It does not change the reconstruction or mask faint cells in the plot. Use `full` to inspect faint companions.

```bash
python euclid_slam_pipe.py --lens EUCL-DR1-L015798 --replot
python euclid_slam_pipe.py --lens EUCL-DR1-L015798 --replot --stop-after pix-src-2 --source-zoom-box -0.4 0.4 -0.4 0.4
```

`--replot` implies `--skip-done` and overwrites only pixelized stage model PNGs through `--stop-after` (including `perturber_comparison.png` at `perturber-search`). Use the original fit options and output directory. Missing or incompatible checkpoints stop the run without sampling; earlier PNGs may already have been refreshed. Plain `--skip-done` retains its original resume behavior.

## Outputs and resuming

Default outputs are `output/<lens>/<backend>_dr1_positions_annular/` or `output/<lens>/<backend>_auto_positions_annular/`. For existing runs without the `_annular` suffix, resume with `--arc-mask physics --skip-done`. Use `--out-dir` to override the path. Keep distinct runs in separate directories. `--skip-done` reuses matching completed checkpoints, not unfinished sampler states. Position settings are included in checkpoint matching.

```bash
python euclid_slam_pipe.py --lens EUCL-DR1-L015334 --stop-after arc-mask
python euclid_slam_pipe.py --lens EUCL-DR1-L015334 --skip-done
```

Defaults are `--nsrc 30`, `--nsub 4` and bilinear interpolation. Init-Mass uses NNLS regardless of backend. For pixelized stages, `--backend dense` supports `cholesky` (default) or `nnls`; `--backend operator` supports `pcg` (default), `pnpg` or `schur_apg`. Operator uses an approximate log determinant by default, so evidence estimates need not agree across backends.

## Optional matched comparison

Only after reviewing the smooth model, explicitly request stages 7 and 8:

```bash
python euclid_slam_pipe.py --lens EUCL-DR1-L015334 --skip-done --stop-after mass-control
python euclid_slam_pipe.py --lens EUCL-DR1-L015334 --skip-done --stop-after perturber-search
```

Mass-Control refits EPL + shear and the source regularization strength. Perturber-Search adds a Pseudo-Jaffe subhalo with uniform strength from 0 to `--b-sub-max` (default 0.3″) and a uniform position over the bounding rectangle of the arc pixels, including gaps. Both use the same Refine-Mass noise map, fixed lens-light shapes, Pix-Src-1 adaptation image and Pix-Src-2 adaptive weighting. Neither uses a direct position penalty or the other comparison fit's posterior.

The default slope prior is uniform over [1.3, 2.8]. `--comparison-gamma-prior refined` restricts both fits to the Refine-Mass median ±0.2 within that interval. Control and Search use 500 and 1,000 live points, respectively, each targeting 1,500 effective samples. The difference in log evidence in `perturber_comparison.json` is conditional on data-dependent masks, priors and noise calibration, not a detection significance in sigma.
