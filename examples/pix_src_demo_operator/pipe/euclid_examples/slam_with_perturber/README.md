# Euclid VIS-like EPL + shear + Pseudo-Jaffe mock

For the position scan, injection recovery, slope-prior comparison and negative
control, see the [validation experiments](experiments/README.md).

Run from this directory in the `tinylens_gpu` environment:

```bash
python sim_euclid.py
```

`sim_euclid.py` mirrors `simple/pix_src_epl_sh_lens_light/sim_data.py` but uses
Euclid VIS-like resolution: 0.1 arcsec pixels, a 100 x 100 image (10 arcsec
field of view), and a circular Gaussian PSF with FWHM 0.16 arcsec sampled on an
11 x 11 kernel. It also injects a `PseudoJaffeSubhalo` on the bright arc, with
`b_sub = 0.05` arcsec by default (`--b-sub` overrides it) and tidal radius
`rt = sqrt(b_sub * theta_E_host)`. The default image-plane position is
`(-0.75, -0.55)` arcsec (case B, the smooth arc peak). To reproduce the original position in a new directory,
run `python sim_euclid.py --sub-x -0.55 --sub-y -0.55 --data-dir data_control`. The noise map is computed from the ideal
image with the subhalo (400 s exposure). The preview uses a 3.5 arcsec aperture. The simulated
field has no contaminants and the simulator writes no masks; the modeling
pipeline builds its own mask from the data.

It writes to `data/` by default and refuses to overwrite a nonempty directory.
Use `--data-dir DIR` to choose another output directory. Outputs are
`image.fits`, `noise.fits`, `psf.fits`, `arc_ideal.fits` (with subhalo),
`arc_no_subhalo_ideal.fits`, `lens_light_ideal.fits`,
`perturbation_ideal.fits` (with minus without subhalo),
`perturbation_snr.fits` (`perturbation / noise`),
`perturbation_relative.fits` (`perturbation / no-subhalo arc`, masked to NaN
where the smooth arc is below 1% of its peak), `truth.json` and
`sim_preview.png`. `truth.json` includes the subhalo parameters, injection
metadata, tidal radius and observation setup.

The single-mock diagnostic figure shows, in order:

1. Noisy data
2. Lens-light-subtracted data (`image - PSF-convolved ideal lens light`)
3. Noise map
4. Noisy data SNR map (displayed on a 0 to 99.5th-percentile scale;
pixels outside the preview aperture are hidden)
5. Lens-light-subtracted SNR map (same scale convention and masking)
6. Unlensed source truth map on a fine source-plane grid
7. PSF map
8. Ideal arc without subhalo
9. Ideal arc with subhalo
10. Perturbation (`ideal arc with subhalo - ideal arc without subhalo`)
11. Normalized perturbation residual (`perturbation / noise`)
12. Relative perturbation (`perturbation / no-subhalo arc`)

The PSF map and source truth map are shown in their own arcsec extents; the
arc and perturbation panels mark the injected subhalo position with a circle.

# SLaM-style eight-stage pipeline

`euclid_slam_pipe.py` is a self-contained pipeline for the `data/` produced by
`sim_euclid.py`. Run from this directory:

```bash
python euclid_slam_pipe.py                      # dense, Cholesky
python euclid_slam_pipe.py --backend operator   # operator, PCG + GMG
```

`--backend` selects one backend from Pix-Src-1 through Perturber-Search. Init-Mass
always uses parametric NNLS. Dense uses explicit matrices and exact log
determinants; operator defaults to a block approximation. The two backends
can give different evidence and posterior estimates.

| Backend | `--pixel-solver` (default first) | Default output directory |
| --- | --- | --- |
| `dense` (default) | `cholesky`, `nnls` | `output_slam_dense/` |
| `operator` | `pcg`, `pnpg`, `schur_apg` | `output_slam_operator/` |

`--pixel-preconditioner`, `--pixel-block-size`, `--evidence-logdet` and
`--evidence-block-size` require `--backend operator`. If both runs use the
same explicit `--out-dir`, `--skip-done` can reuse matching Init-Mass and
Arc-Mask results, but switching backends recomputes and replaces the six
pixelized checkpoints. Use separate directories to retain both runs.

The fit uses `image.fits`, `noise.fits` and `psf.fits` within an image-centered
circle (`--r-out`, default 3.5 arcsec). Optional `contaminant_mask.fits` must
match the image shape; 1 excludes a pixel and 0 keeps it. The pipeline ignores
legacy `mask.fits`. Arc detection uses
the entire fit region, with no inner cut. Only the final noise rescaling uses
`r_core = clip(0.35 * theta_E_init, 0.15, 0.30)` in arcsec.

Use
`--data-dir` / `--out-dir`, `--stop-after {init-mass,arc-mask,pix-src-1,pix-src-2,lens-light,refine-mass,mass-control,perturber-search}`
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
python euclid_slam_pipe.py --stop-after mass-control --skip-done
python euclid_slam_pipe.py --skip-done --mock-recovery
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
independent uniform x and y priors on the smallest axis-aligned rectangle
enclosing the fitted arc pixels, measured at their outer edges. The entire
rectangle is allowed, including holes and gaps. No likelihood veto or evidence
correction applies. This does not change the arc mask used for the source.
The posterior plot shows the box in dashed orange and the arc contour in cyan.
The checkpoint and JSON record `uniform_arc_bbox_v1`, the bounds (arcsec) and
area (arcsec²). `--skip-done` will not reuse a mask-only Search checkpoint.
Historical experiments use a different position prior; keep their outputs separate.

The two fits have independent sampling budgets. The shared budget flags have
been removed. Each checkpoint and comparison report records its own targets.

| Stage | Live points | Target effective samples |
| --- | --- | --- |
| Mass-Control | `--mass-control-n-live 500` | `--mass-control-n-eff 1500` |
| Perturber-Search | `--perturber-search-n-live 1000` | `--perturber-search-n-eff 1500` |

For example, `python euclid_slam_pipe.py --skip-done --perturber-search-n-live 2000`
reuses a matching Control fit and replaces the Search fit if its budget changed.
Changing only Control's budget likewise leaves a matching Search reusable.
See the [sampling budget experiment](experiments/05_sampling_budget/README.md).

`perturber_comparison.json` reports conditional ln Z(Search) − ln Z(Control),
best sampled parameters, medians, prior edges and chi-square. The mask,
priors and noise calibration depend on the data; this is not a detection
significance in sigma. Check `perturber_posterior.png` for multiple modes.
`perturber_comparison.png` shows both fits and their sources. The recovered
perturbation is the best Search arc minus its zero-strength replay with the
same source pixels, physical grid and smooth mass, not the difference of
independent fits. `recovered_perturbation.fits` and
`recovered_perturbation_snr.fits` use NaN outside the fit; the latter divides
by the shared noise map. Only `--mock-recovery` reads `truth.json` and
`perturbation_ideal.fits`, after fitting, to produce `perturber_recovery.png`.
