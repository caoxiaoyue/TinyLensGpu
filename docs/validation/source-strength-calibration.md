# Source strength calibration

Use `PixelizedSourceModel(..., strength_prior="calibrated")` to opt into the
ranges below. Omitting the option or selecting `"historical"` keeps the
original uniform prior on ln λ from ln(0.001) to ln(10000). The historical
model also needs uniform nodes, pixel units, second order, node weighting
and the original grid, envelope and observing settings. See the
[historical reconstruction](../../tests/test_congruence_adaptive_regularization.py)
for a fixed example with ln λ = 5.5.

## Decision

The bounds are uniform in **natural log strength**. The table uses base-ten
exponents for readability. Each row covers 16 fits. Round the extrema of
the wide search outwards to whole decades and add three decades at each
end. This permits a tenfold change of brightness units in either direction
plus at least one further decade of margin. Multiplying image and noise by
c rescales the equivalent quadratic precision by 1/c². Recheck support for
other units and morphologies. Prior width also affects marginal evidence.

| Geometry | Order | Observed log10 λ | Adopted log10 λ | Historical hits | Correlation range | Max anchor share |
| --- | --- | --- | --- | --- | --- | --- |
| Pixel | 0 | −0.55 to 1.75 | −4 to 5 | 0 | −0.612 to 0.068 | 0 |
| Pixel | 1 | −0.20 to 1.40 | −4 to 5 | 0 | −0.085 to 0.056 | 5.16% |
| Pixel | 2 | −0.40 to 1.70 | −4 to 5 | 0 | −0.099 to 0.193 | 75.92% |
| Metric | 0 | 1.55 to 4.40 | −2 to 8 | 2 | −0.474 to 0.001 | 0 |
| Metric | 1 | 0.15 to 1.40 | −3 to 5 | 0 | −0.199 to 0.051 | 10.88% |
| Metric | 2 | −1.95 to −1.05 | −5 to 2 | 0 | −0.326 to 0.225 | 7.27% |

The two clipped cases were compact sources with 14² fixed MixCDF nodes.
For half-width 0.65 the historical upper bound reduced the maximum log
evidence by 26.51 and changed the slope–log strength correlation from
−0.166 to −0.003. The maximizing slope stayed at 2.05. For half-width
0.38 the loss was 0.82. No adopted strength hit a bound. Eight wide
searches reached a slope endpoint. Correlations are conditional on this
slope interval and can be small when one slope dominates the grid.

## Boundary convention

Use unit coefficients relative to the interior, before multiplying the
whole precision by λ. Zero order has no anchors. Pixel zero order is
identity and metric zero order uses area fractions. Both positive orders
penalize each endpoint value along each axis. Second order also penalizes
each endpoint first difference in index units. Corners contribute along
both axes. No reference resolution divides the metric curvature energy.
The reported shares use the analytic source sampled at the actual nodes,
anchor / (anchor + interior), at unit strength. They measure coverage of
the box by the source as well as the prior convention.

At the true slope, re-optimize strength on the wide grid after multiplying
the entire anchor precision by 0.1 or 10. The CSV reports changes in
maximum log evidence relative to unit anchors. Each entry below gives
the median and worst change across the 16 configurations.

| Geometry | Order | 0.1× median / worst | 10× median / worst |
| --- | --- | --- | --- |
| Pixel | 1 | −6.75 / −10.93 | +12.83 / −5.23 |
| Pixel | 2 | −10.33 / −18.50 | +9.07 / −119.34 |
| Metric | 1 | −5.73 / −10.38 | +9.28 / −43.78 |
| Metric | 2 | −5.30 / −6.00 | +8.34 / −8.01 |

Stronger anchors often help when the source fades well inside the box.
They can also suppress extended wings or the first difference across a
large outer interval. Retain the historical pixel convention for replay
and the same unit coefficients for metric energy. This favors a common
rule with smaller worst losses across these cases over maximizing the
median score at a known slope. For a source that fills the box, inspect
the anchor share and repeat with a wider extent before interpreting λ.

## Experiment and interpretation

The [runner](../../.scratch/adaptive-source-pixelization/experiments/strength.py)
generates all inputs. The [96 rows](../../.scratch/adaptive-source-pixelization/experiments/strength.csv)
cross the following choices.

- Axis-aligned Gaussian centered at (0.06, −0.03) arcsec, σy/σx = 0.7,
  with (σx, peak) of (0.065, 1) or (0.18, 3).
- Fixed square half-width 0.38 or 0.65 arcsec and 8 or 14 nodes per
  axis. Uniform or fixed MixCDF at the injecting lens, using the noisy
  image, mixing fraction 0.85, 24 kernels, bandwidth multiplier 1.2,
  excess SNR above 2 squared.
- Both geometries and all three orders. Bilinear interpolation, derivative
  weighting with rho zero, no foreground or positivity constraint.

The centered EPL has Einstein radius 0.62 arcsec, ellipticity components
(0.09, −0.04) and true slope 2.1. Only slope and strength vary. A 22²
detector has 0.09 arcsec pixels, nsub=1, a delta PSF and all pixels active.
Use the same normal noise field (NumPy default_rng seed 1301, σ=0.04)
for both sources. This small fixed-grid CPU calibration cannot establish
slope accuracy or qualify dynamic grids, luminosity weighting, other
integration rules or GPU precision.

For each slope from 1.8 to 2.4 by 0.025, whiten the design by noise and
the unit precision Cholesky factor. Its singular values give the Gaussian
detector covariance spectrum for every log10 λ from −9 to 10 by 0.05.
The wide, old and adopted columns report the joint grid maximum, its log
evidence, a strength endpoint flag and Pearson correlation under normalized
evidence weights on equally weighted grid points in slope and log strength.
There is no continuous optimization. The public dense Cholesky score at
the adopted fixed optimum must agree with the wide maximum within 1e−6.
The maximum observed absolute score discrepancy was 7.11e−10.
The adopted correlation must agree within 1e−6.

Marginalize the adopted grid over slope and transfer ln λ through
`StagePosterior`. At the selected slope, fixing the transferred median
must reproduce the direct scalar score within 1e−7. The CSV retains this
score and the inherited Gaussian center and width. Supply the same natural
log limits when transferring a Gaussian. Explicit ParamU objects retain
their own priors and fixed scalars remain unchanged even outside the
sampling interval. Changing geometry, order or brightness units requires
a fresh strength assessment.

## Reproduction

From the repository root, with Python 3.11.18, JAX 0.7.1, NumPy 1.26.4
and SciPy 1.17.1 in the original run, use the following commands. The
runner uses float64, checks each retained numeric field with rtol 1e−8
and atol 1e−7, and only replaces the CSV with explicit `--write`.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python .scratch/adaptive-source-pixelization/experiments/strength.py
```
