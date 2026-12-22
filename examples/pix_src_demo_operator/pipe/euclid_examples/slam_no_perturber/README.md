# Euclid VIS-like EPL + Shear mock

Run from this directory in the `tinylens_gpu` environment:

```bash
python sim_euclid.py
```

`sim_euclid.py` mirrors `simple/pix_src_epl_sh_lens_light/sim_data.py` but uses
Euclid VIS-like resolution: 0.1 arcsec pixels, a 100 x 100 image (10 arcsec
field of view), and a circular Gaussian PSF with FWHM 0.16 arcsec sampled on an
11 x 11 kernel. The preview uses a 3.5 arcsec aperture. The simulated field
has no contaminants, so the simulator does not write a contaminant mask.

It writes to `data/` by default and refuses to overwrite a nonempty directory.
Use `--data-dir DIR` to choose another output directory. Outputs are
`image.fits`, `noise.fits`, `psf.fits`, `arc_mask.fits`,
`arc_ideal.fits`, `lens_light_ideal.fits`, `truth.json` and `sim_preview.png`.

The diagnostic figure shows, in order:

1. Noisy data
2. Lens-light-subtracted data (`image - PSF-convolved ideal lens light`)
3. Noise map
4. Noisy data SNR map (displayed on a 0 to 99.5th-percentile scale;
pixels outside the preview aperture are hidden)
5. Lens-light-subtracted SNR map (same scale convention and masking)
6. Unlensed source truth map on a fine source-plane grid
7. PSF map

The PSF map and source truth map are shown in their own arcsec extents.

# SLaM-style six-stage pipeline

`euclid_slam_pipe.py` is a self-contained pipeline for the `data/` produced by
`sim_euclid.py`. Run from this directory:

```bash
python euclid_slam_pipe.py                      # dense, nnls
python euclid_slam_pipe.py --backend operator   # operator, schur_apg
```

`--backend` selects one backend from Pix-Src-1 through Refine-Mass. Init-Mass
always uses parametric NNLS. Dense uses explicit matrices and exact log
determinants; operator defaults to a block approximation. The two backends
can give different evidence and posterior estimates.

| Backend | `--pixel-solver` (default first) | Default output directory |
| --- | --- | --- |
| `dense` (default) | `nnls` | `output_slam_dense/` |
| `operator` | `schur_apg`, `pnpg`, `pcg` | `output_slam_operator/` |

`--pixel-preconditioner`, `--pixel-block-size`, `--evidence-logdet` and
`--evidence-block-size` require `--backend operator`. If both runs use the
same explicit `--out-dir`, `--skip-done` can reuse matching Init-Mass and
Arc-Mask results, but switching backends recomputes and replaces the four
pixelized checkpoints. Use separate directories to retain both runs.
Init-Mass also checks the resolved NNLS solver, precision, relative ridge
and solver version. Older checkpoints without these settings require a refit.

The fit uses `image.fits`, `noise.fits` and `psf.fits` within an image-centered
circle (`--r-out`, default 3.5 arcsec). Optional `contaminant_mask.fits` must
match the image shape; 1 excludes a pixel and 0 keeps it. The pipeline ignores
legacy `mask.fits` and the simulation-only `arc_mask.fits`. Arc detection uses
the entire fit region, with no inner cut. Only the final noise rescaling uses
`r_core = clip(0.35 * theta_E_init, 0.15, 0.30)` in arcsec.

Use
`--data-dir` / `--out-dir`, `--stop-after {init-mass,arc-mask,pix-src-1,pix-src-2,lens-light,refine-mass}`
and `--skip-done` to resume completed checkpoints.

The six stages are:

1. **Init-Mass**: fits SIE + shear, an MGE source and two foreground MGE
   groups with independent centers and ellipticities. Exports the lens light
   and lensed source images from the same maximum-likelihood (ML) sample.
2. **Arc-Mask**: uses the brightest pixel of the ML lens light as the lens
   center, builds the arc mask from the lens-subtracted image and solves
   initial image positions.
3. **Pix-Src-1**: fixes both foreground groups to the Init-Mass ML geometry.
   Samples SIE + shear with priors from Init-Mass and a constant
   `log_lambda_reg`. The Init-Mass lensed source image guides the MixCDF grid.
4. **Pix-Src-2**: keeps the same foreground geometry, fixes SIE + shear to
   Pix-Src-1 medians and samples `log_lambda_reg` and `rho`. This and later
   stages use the Pix-Src-1 lensed source model as the adapt image.
5. **Lens-Light**: refits both MGE groups with the Pix-Src-1 mass and Pix-Src-2
   source hyperparameters fixed. Exports the geometry and reconstructed images
   from one ML sample so that swapping group labels cannot mix their parameters.
6. **Refine-Mass**: rescales core noise from the Lens-Light ML residual and
   solves image positions from Pix-Src-1. Samples EPL + shear with the Lens-Light
   ML geometry and Pix-Src-2 source hyperparameters fixed.

All pixelized stages fit the original image over the full circular fit mask.
The arc mask guides the source grid, not the set of pixels scored. Each stage
solves source pixels and foreground amplitudes jointly, even when the MGE
geometry is fixed. `evidence_mode="source_only"` retains the full image
residual but scores only the source regularization and source determinants.
