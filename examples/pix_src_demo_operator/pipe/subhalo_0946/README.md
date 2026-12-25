# J0946 subhalo modeling pipeline

Self-contained SLaM-style eight-stage pipeline adapted for the J0946 data in
`data/`. The previous adaptive-regularization pipeline is archived as
`model_deprecated.py`.

Run from this directory in the `tinylens_gpu` environment:

```bash
CUDA_VISIBLE_DEVICES=0 python slam_pipe.py                      # dense/nnls, default output_slam_dense/
CUDA_VISIBLE_DEVICES=0 python slam_pipe.py --backend operator   # operator/schur_apg, default output_slam_operator/
python slam_pipe.py --stop-after arc-mask                       # first two stages only
```

Data inputs are `data/image.fits`, `data/noise.fits`, `data/psf.fits` and the
required `data/contaminant_mask.fits` (1 excludes a pixel, 0 keeps it). The
contaminant mask was generated from the `noise.fits` pixels equal to `1e8`.
Legacy `data/mask.fits` and `data/feature_mask.fits` are ignored; Arc-Mask
recomputes the arc mask from the Init-Mass residual. The data are 201 x 201
pixels at `--dpix 0.05` arcsec and use an image-centered fit radius `--r-out
2.5` arcsec by default. Other defaults are `--nsrc 30`, `--nsub 4`, dense
`nnls`, and output in `output_slam_<backend>/`.

| Backend | `--pixel-solver` (default first) | Default output directory |
| --- | --- | --- |
| `dense` (default) | `nnls` | `output_slam_dense/` |
| `operator` | `schur_apg`, `pnpg`, `pcg` | `output_slam_operator/` |

`--pixel-preconditioner`, `--pixel-block-size`, `--evidence-logdet` and
`--evidence-block-size` require `--backend operator`. Use separate output
directories (or `--skip-done` with matching checkpoints) when comparing
backends. Setting a single `CUDA_VISIBLE_DEVICES` enables mixed-precision CUDA
block-Schur NNLS when available; otherwise dense MGE stages fall back to FP64.

Use `--data-dir` / `--out-dir`, `--stop-after {init-mass,arc-mask,pix-src-1,pix-src-2,lens-light,refine-mass,mass-control,perturber-search}`
and `--skip-done` to resume completed checkpoints.

The eight stages are:

1. **Init-Mass**: SIE + shear, an MGE source and two foreground MGE groups
   with independent centers (`truncated_gaussian(0.0, 0.1)`, limits
   `[-0.3, 0.3]`) and ellipticities; shear uses `U[-0.3, 0.3]`. Each MGE group
   has 20 Gaussian basis functions spanning `max(0.25 * dpix, 0.02)` to
   `r_out`. Exports the lens-light and lensed source images from the same
   maximum-likelihood (ML) sample.
2. **Arc-Mask**: uses the brightest pixel of the Init-Mass ML lens light as
   the lens center, subtracts the Init-Mass lens light and builds an automated
   arc mask from the residual. Solves initial image positions.
3. **Pix-Src-1**: fixes both foreground MGE groups to the Init-Mass ML
   geometry on the full circular region (`arc_mask` guides the MixCDF source
   grid). Samples SIE + shear (priors from the Init-Mass posterior) and a
   constant `log_lambda_reg`, solving source pixels and MGE amplitudes jointly.
   The adapt image is the Init-Mass lensed arc model.
4. **Pix-Src-2**: keeps the same foreground geometry and fixes Pix-Src-1 SIE +
   shear; samples `log_lambda_reg` and adaptive regularization `rho` with the
   Pix-Src-1 lensed source model as adapt image.
5. **Lens-Light**: refits both decoupled MGE groups with Pix-Src-1 mass and
   Pix-Src-2 source hyperparameters fixed. Exports the geometry and
   reconstructed images from one ML sample so that swapping group labels cannot
   mix their parameters.
6. **Refine-Mass**: rescales core noise from the Lens-Light ML residual and
   solves image positions from Pix-Src-1. Samples EPL + shear on the full
   circle with the Lens-Light ML geometry, Pix-Src-1 adapt image and fixed
   Pix-Src-2 source hyperparameters.
7. **Mass-Control**: refit EPL + shear and the source regularization strength.
8. **Perturber-Search** (default endpoint): repeat that comparison fit with
   one `PseudoJaffeSubhalo`. No Control posterior is passed to Search.

All pixelized stages fit the original image over the full circular fit mask.
The arc mask guides the source grid, not the set of pixels scored. Each stage
solves source pixels and foreground amplitudes jointly, even when the MGE
geometry is fixed. `evidence_mode="source_only"` retains the full image
residual but scores only the source regularization and source determinants.

## Matched comparison

```bash
CUDA_VISIBLE_DEVICES=0 python slam_pipe.py --stop-after mass-control --skip-done
CUDA_VISIBLE_DEVICES=0 python slam_pipe.py --skip-done
```

Both hypotheses use the Refine-Mass noise map, fixed Lens-Light ML geometry,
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
independent uniform x and y priors on the smallest axis-aligned rectangle
enclosing the fitted arc pixels, measured at their outer edges. The entire
rectangle is allowed, including holes and gaps. No likelihood veto or evidence
correction applies; the position prior does not change the arc mask used for
the source. The checkpoint and JSON record `uniform_arc_bbox_v1`, the bounds
(arcsec) and area (arcsec²). The posterior plot shows the bounding box in
dashed orange and the arc contour in cyan.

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

## Non-parametric potential correction

After Refine-Mass, run the signed source and potential reconstruction from
this directory. Choose a new output directory for each run.

```bash
CUDA_VISIBLE_DEVICES=0 python run_pt_iter.py --output output_pt_dense
CUDA_VISIBLE_DEVICES=0 python run_pt_iter.py --fixed-strengths 3 1.5e6 900 --output output_pt_fixed
CUDA_VISIBLE_DEVICES=0 python run_pt_iter.py --dense-solver scipy --fixed-strengths 3 1.5e6 900 --output output_pt_reference
```

The default keeps Float64, the arc mask, 4 × 4 subpixels from the supplied
Refine-Mass fit and the 0.1 arcsec potential grid. It selects the JAX dense
solver on a GPU when there are at least as many data pixels as joint unknowns.
The original data-space method remains available with `--dense-solver scipy`.
See the [solver guide](../../../../docs/guides/potential-correction.md#fixed-strength-l-bfgs)
for precision, endpoint checks and local-minimum caveats.

Each row in `evaluations.jsonl` records one uncached fit. Its `fit_seconds`
includes whitening, optimization, endpoint evidence and result products.
The first call can include JIT compilation. The DE summary in `completion.json`
reports the median, mean and 90th percentile in `warm_fit_ms` after the first
call, including failed fits. Only qualified results can win. A single
`--fixed-strengths` invocation also pays for replay and initialization.

To time repeated fits on one prepared observation, run from the repository's
`benchmarks/` directory. The optional comparison uses the same frozen source,
image and noise for both solvers. Each solver starts fresh at every call.

```bash
CUDA_VISIBLE_DEVICES=0 python lbfgs_j0946.py --compare-scipy --repeats 5 \
  --strengths 3 1.5e6 900 --strengths 2 1e4 1e4 --output j0946_timing.json
```

Use `--replay-evaluations PATH` in place of `--strengths` and `--repeats`
to refit the triples in a previous `evaluations.jsonl`, including failures.
See the [J0946 validation record](../../../../docs/validation/lbfgs-j0946-dense.md)
for the timing protocol, numerical checks and DE results.
