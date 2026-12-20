# J0946 subhalo modeling pipeline

Self-contained SLaM-style eight-stage pipeline adapted for the J0946 data in
`data/`. The previous adaptive-regularization pipeline is archived as
`model_deprecated.py`.

Run from this directory in the `tinylens_gpu` environment:

```bash
python slam_pipe.py                               # dense/cholesky, default output dir output/
python slam_pipe.py --backend operator            # operator/PCG
python slam_pipe.py --stop-after arc-mask         # first two stages only
```

Data inputs are `data/image.fits`, `data/noise.fits`, `data/psf.fits` and the
required `data/contaminant_mask.fits` (1 excludes a pixel, 0 keeps it). The
contaminant mask was generated from the `noise.fits` pixels equal to `1e8`.
Legacy `data/mask.fits` and `data/feature_mask.fits` are ignored; Arc-Mask
recomputes the arc mask from the Init-Mass residual. The data are 201 x 201
pixels at `--dpix 0.05` arcsec and use an image-centered fit radius `--r-out
2.5` arcsec by default. Other defaults are `--nsrc 30`, `--nsub 4`, dense
`cholesky`, and output in `output/`.

| Backend | `--pixel-solver` (default first) | Default output directory |
| --- | --- | --- |
| `dense` (default) | `cholesky`, `nnls` | `output/` |
| `operator` | `pcg`, `pnpg`, `schur_apg` | `output/` (or `--out-dir`) |

`--pixel-preconditioner`, `--pixel-block-size`, `--evidence-logdet` and
`--evidence-block-size` require `--backend operator`. Use separate output
directories (or `--skip-done` with matching checkpoints) when comparing
backends.

Use `--data-dir` / `--out-dir`, `--stop-after {init-mass,arc-mask,pix-src-1,pix-src-2,lens-light,refine-mass,mass-control,perturber-search}`
and `--skip-done` to resume completed checkpoints.

The eight stages are:

1. **Init-Mass**: SIE + shear, shared-center 2-MGE lens light and MGE source
   with NNLS. Exports the lens-light model and the lensed source-arc model.
2. **Arc-Mask**: subtracts the Init-Mass lens light and builds an automated
   arc mask from the residual. Solves initial image positions.
3. **Pix-Src-1**: brightness-adaptive MixCDF pixelized source on the arc mask,
   sampling SIE + shear (priors from the Init-Mass posterior) and a constant
   `log_lambda_reg`. The adapt image is the Init-Mass lensed arc model.
4. **Pix-Src-2**: fixed Pix-Src-1 SIE + shear; samples `log_lambda_reg` and
   adaptive regularization `rho` with the Pix-Src-1 lensed source model as
   adapt image.
5. **Lens-Light**: fixed Pix-Src-1 mass and Pix-Src-2 source hyperparameters.
   Fits double-Sersic lens light on the full circular data region jointly with
   source pixels and lens-light amplitudes. Uses the Pix-Src-1 adapt image and
   the Arc-Mask arc mask.
6. **Refine-Mass**: rescales core noise from the Lens-Light residual and solves
   image positions from Pix-Src-1. Samples EPL + shear on the full circle with
   the Pix-Src-1 adapt image and fixed Pix-Src-2 source hyperparameters.
7. **Mass-Control**: refit EPL + shear and the source regularization strength.
8. **Perturber-Search** (default endpoint): repeat that comparison fit with
   one `PseudoJaffeSubhalo`. No Control posterior is passed to Search.

Pix-Src-1 and Pix-Src-2 fit directly on the arc mask after subtracting the
Init-Mass lens light; the later stages use the full circular mask while keeping
the arc mask as the source support.

## Matched comparison

```bash
python slam_pipe.py --stop-after mass-control --skip-done
python slam_pipe.py --skip-done
```

Both hypotheses use the Refine-Mass noise map, fixed Lens-Light shapes,
Pix-Src-1 adapt image, dynamic MixCDF grid, fixed Pix-Src-2 rho and no
position penalty. Both re-solve source pixels and foreground amplitudes.
By default both use the full uniform EPL slope prior `gamma ~ U(1.3, 2.8)`
(`--comparison-gamma-prior wide`). For the historical comparison, `refined`
uses the Refine-Mass median ±0.2 clipped to [1.3, 2.8] in both final stages
only. Use separate output directories to keep both sets of results.
Other uniform prior half-widths about Refine-Mass
medians are 10% for theta_E, 0.1 per ellipticity, 0.05 arcsec per center coordinate and
0.05 per shear component. The natural log of lambda has a uniform prior
within ±0.5 dex of Pix-Src-2. Bounds are clipped to the pipeline limits.

Search adds a uniform lens strength in [0, `--b-sub-max`] (default 0.3 arcsec)
with rt tied to the sampled host theta_E. A single global Nautilus run uses
`--position-prior bbox` by default: independent uniform x and y priors on the
smallest axis-aligned rectangle enclosing the fitted arc pixels, measured at
their outer edges. The entire rectangle is allowed, including holes and gaps.
The checkpoint and JSON record `uniform_arc_bbox_v1`, the bounds (arcsec) and
area (arcsec²). Use `--position-prior arc-area` for the historical mask-only
prior: positions are uniform over the allowed arc-mask pixels with continuous
within-pixel offsets, recorded as `uniform_arc_area_v1` with its mask
fingerprint and area. No likelihood veto or evidence correction applies;
neither position prior changes the arc mask used for the source. The posterior
plot shows the bounding box in dashed orange (bbox prior) and the arc contour
in cyan. `--skip-done` reuses a Search checkpoint only when the position prior
metadata matches.

The two fits have independent sampling budgets. Each checkpoint and comparison
report records its own targets.

| Stage | Live points | Target effective samples |
| --- | --- | --- |
| Mass-Control | `--mass-control-n-live 500` | `--mass-control-n-eff 1500` |
| Perturber-Search | `--perturber-search-n-live 1000` | `--perturber-search-n-eff 1500` |

`perturber_comparison.json` reports conditional ln Z(Search) − ln Z(Control),
best sampled parameters, medians, prior edges and chi-square. The mask,
priors and noise calibration depend on the data; this is not a detection
significance in sigma. Check `perturber_posterior.png` for multiple modes.
`perturber_comparison.png` shows both fits and their sources. The recovered
perturbation is the best Search arc minus its zero-strength replay with the
same source pixels, physical grid and smooth mass, not the difference of
independent fits. `recovered_perturbation.fits` and
`recovered_perturbation_snr.fits` use NaN outside the fit; the latter divides
by the shared noise map.

`--mock-recovery` is retained for mock datasets with `truth.json` and
`perturbation_ideal.fits`; this J0946 data directory has neither, so leave it
off.
