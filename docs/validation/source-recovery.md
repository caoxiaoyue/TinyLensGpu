# Paired EPL slope and source recovery on CPU

The [issue 23](../../.scratch/adaptive-source-pixelization/issues/23-scientific-qualification.md)
experiment found small average resolution drift even when the fitted slope
was biased. In the replication set the baseline and deliberately truncated
support both shifted by −0.0089 on average between 8² and 12² nodes.
Their 12² slope RMSEs were 0.0442 and 0.1075. On the noiseless extended
source alone, truncation raised the fitted slope from 2.10 to 2.22.

These are peaks of Gaussian source evidence profiled over regularization
strength. They measure recovery on three small synthetic scenes. Posterior
coverage, population bias and performance on real lenses remain unknown.

## Comparison matrix and measurements

Each row covers the same three scenes, two source sizes and seven noise
conditions. The baseline uses dynamic MixCDF, first-order metric energy,
derivative weighting, projection at the source resolution, bilinear 4×4
integration, full support and exact foreground subtraction. Each variant
changes only the indicated settings. The historical combination uses the
current calibrated strength bounds and common simulation settings.

The table averages over scenes. Errors use fitted minus true slope at
12². Drift is the paired 12² minus 8² slope. Uncertainties are one standard
error of three independent noise-field means, each averaging the same three
scenes. Quantization can give zero empirical scatter. The
[summary](../../.scratch/adaptive-source-pixelization/experiments/recovery.csv)
also reports bias uncertainty, mean absolute drift and source metrics for
each truth, controls and both noisy sets. The
[504 individual fits](../../.scratch/adaptive-source-pixelization/experiments/qualification.csv)
include both resolutions, natural log strength, score and clipping flag.

| Variant and change | Primary bias | Primary RMSE | Replication bias | Replication RMSE | Replication drift ± SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | +.0089 | .0377 | +.0044 | .0442 | −.0089 ± .0044 |
| uniform nodes | −.0044 | .0442 | −.0089 | .0377 | +.0222 ± .0118 |
| pixel energy | +.0089 | .0377 | +.0044 | .0442 | −.0044 ± .0044 |
| zero order | +.0267 | .0680 | +.0178 | .0754 | −.0044 ± .0118 |
| second order | +.0044 | .0400 | .0000 | .0377 | −.0089 ± .0089 |
| node weighting | +.0133 | .0400 | +.0089 | .0462 | −.0044 ± .0044 |
| coarse projection 5² | +.0089 | .0377 | +.0044 | .0442 | −.0044 ± .0044 |
| fine integration 8×8 | +.0178 | .0327 | +.0044 | .0442 | −.0089 ± .0044 |
| Hermite at 4×4 | +.0356 | .0566 | +.0178 | .0499 | −.0044 ± .0044 |
| truncated at 0.68″ | +.0889 | .1222 | +.0667 | .1075 | −.0089 ± .0089 |
| joint foreground | +.0133 | .0400 | +.0044 | .0550 | −.0044 ± .0089 |
| historical uniform, pixel, second, node | −.0044 | .0481 | −.0133 | .0442 | +.0311 ± .0118 |

The baseline replication bias was +0.0044 ± 0.0178. Its per-truth RMSE
was 0, 0.0400 and 0.0653 in increasing slope order. The ranking of uniform
and MixCDF RMSE reversed between sets. The small sample cannot establish a
preferred grid. Finer integration likewise gave no consistent improvement.
Only the listed contrasts were run. Interactions and large-grid convergence
remain open.

At 12² the replication baseline recovered mean peak 1.023 and aperture
flux ratio 1.011. Mean absolute dark brightness was 0.0122 and normalized
detector residual RMS was 0.874. Zero order raised the peak to 1.272
with residual RMS 0.807. Truncation raised the aperture ratio to 1.115,
dark brightness to 0.0337 and residual RMS to 1.472. The fitted joint
foreground flux ranged from 0.1390 to 0.1630 across all joint fits.

## Injection and refit rules

- An 18² detector at 0.1″ samples a centered EPL with Einstein radius 0.52″
  and ellipticity components (0.09, −0.04). The source is an axis-aligned
  Gaussian of unit peak and vertical width 0.75 times its horizontal width.
  A centered circular Gaussian foreground has width 0.25″ and flux 0.15.
  Integrate at 12×12, then convolve with the zero-padded cross PSF having
  center 0.6 and four axial neighbors 0.1.
- The three tuples (slope, horizontal width, x, y, noise standard deviation)
  are (1.9, .065, .04, −.02, .02), (2.1, .15, −.08, .05, .04)
  and (2.3, .065, .10, .04, .04). Positions and widths are in arcseconds.
  These factors covary. Primary NumPy default_rng seeds 2301–2303 and
  separate replication seeds 2381–2383 each generate one 18² standard
  normal field reused across scenes and variants. Seed 0 denotes no added
  noise with the same likelihood weights.
- Fit every detector pixel. Seed the dynamic square extent with native
  radii 0.22″ through 0.84″, no trimming or padding. Use the full observed
  image including foreground for both the default MixCDF design and the
  asinh luminosity prior with rho 2. Recompute at each trial lens. The
  truncated variant zeros only the pre-PSF source outside 0.68″. The full
  injection has no radial cutoff.
- Search all slopes 1.70 through 2.50 by 0.04 and all
  [calibrated](source-strength-calibration.md) log strengths by 0.05 dex
  including endpoints. There are no local starts or stopping criteria.
  Keep the other lens parameters fixed. Use the library's source precision
  at unit strength including its symmetric unit anchors and source-scale
  normalization. Solve the generalized eigenproblem for whitened curvature
  against that precision once per slope. Evaluate the Gaussian determinant
  and data term for each strength and recover the signed MAP source at
  the peak. For joint fits marginalize the unit foreground basis by
  rank-one covariance whitening with precision 1e−6 and recover its
  conditional amplitude. Other fits subtract the injected foreground and
  store zero in the amplitude column. No positivity constraint was used.
- Evaluate the fitted interpolation on a common 81² lattice from −0.4″
  to +0.4″ at 0.01″. Record maximum brightness, signed flux divided by
  injected flux inside 0.23″ of the true center, and mean absolute brightness
  where truth is below 0.01. Residual RMS divides by detector noise with
  no degrees-of-freedom adjustment.

## Numerical checks and reproduction

All 504 searches returned finite scores. No peak hit a slope or strength
endpoint. A noiseless baseline rescan at 0.01 slope spacing returned
(1.91, 2.11, 2.32) at 8² and (1.91, 2.11, 2.30) at 12². The main grid
had returned the exact input slopes at both resolutions. Allowing radii
0.51″, 0.52″ and 0.53″ in this finer scan selected 0.52″ in all six cases.
This limited check leaves uncertainty from continuous nuisance fits and
sub-grid peak locations.

On the first scene with seed 2301, eight public dense Cholesky replays
(base, historical, joint, coarse, Hermite, truncated and fine at 8², second
at 12²) differed from the spectral scores by at most 5.21e−11. A baseline
8² operator PCG replay converged with Jacobi, rtol 1e−11 and SLQ stride 8,
64 steps, seed 23. Its score difference was −3.50e−11. Absolute tolerances
of 1e−6 in score and 1e−7 in unit-peak source values allow float64
factorization and iterative roundoff while remaining far below the
measured source errors. The checks share library geometry, projection
and prior code. They do not qualify reduced probe budgets, float32 or GPU.

Run from the repository root. The CPU run used Python 3.11, JAX 0.7.1,
NumPy 1.26.4 and SciPy 1.17.1 on integration base f274ce8. The
[experiment](../../.scratch/adaptive-source-pixelization/experiments/qualification.py)
defaults to verifying retained fits. Add `--write` to regenerate them.
The [reducer](../../.scratch/adaptive-source-pixelization/experiments/recovery_summary.py)
prints the summary CSV.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd .scratch/adaptive-source-pixelization/experiments
python qualification.py
python qualification.py --checks
python qualification.py --sensitivity
python recovery_summary.py | diff -u recovery.csv -
```
