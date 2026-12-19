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
python euclid_slam_pipe.py                      # dense, Cholesky
python euclid_slam_pipe.py --backend operator   # operator, PCG + GMG
```

`--backend` selects one backend from Pix-Src-1 through Refine-Mass. Init-Mass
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
Arc-Mask results, but switching backends recomputes and replaces the four
pixelized checkpoints. Use separate directories to retain both runs.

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

Pix-Src-1 and Pix-Src-2 fit directly on the arc mask after subtracting the
Init-Mass lens light; the later stages use the full circular mask while keeping
the arc mask as the source support.
