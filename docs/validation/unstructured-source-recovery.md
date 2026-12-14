# Source recovery at known lens mass

[Issue 28](../../.scratch/unstructured-source-pixelization/issues/28-source-recovery.md)
compares 144 and 324 source coefficients plus one foreground amplitude.
The [benchmark](../../benchmarks/source_recovery.py) synthesizes all inputs.
The [analysis](../../benchmarks/source_recovery_summary.py) checks the complete
design and reports signed paired contrasts, morphology, lens and noise splits.
The [main rows](../../.scratch/unstructured-source-pixelization/experiments/source_recovery.csv)
include the sensitivity study. The [runtime rows](../../.scratch/unstructured-source-pixelization/experiments/source_recovery_runtime.csv)
add larger square grids. All comparisons condition on the injected mass.
Issue 29 addresses mass inference separately.

## Design

* Six analytic sources use peak units near one. Extended and compact
  Sérsic profiles have index one and exponential scales 0.105″ and 0.036″.
  A separated Gaussian pair has a 6.5% bridge. Other scenes have three
  off-axis clumps, a bright core plus an 8% envelope and a central elongated
  Gaussian spanning the tangential caustic (the origin for SIS). See
  `truth` for all axis ratios, sizes and positions.
* Use an SIS, SIE with shear or EPL with shear at radius 0.56″, centered
  on the detector. Both elliptical lenses have (e1,e2) = (0.12,−0.05)
  and shear (−0.035,0.025). EPL slope is 2.08. Compute deflections with
  the physical profiles, sample analytic brightness directly and convolve
  with SciPy. The injection shares the lens law and quadrature with the
  fit and uses no reconstruction basis.
* The 32² detector has 0.07″ pixels, 2×2 midpoint integration and a
  normalized 5² Gaussian PSF with σ = 0.85 pixels. Fit and seed the annulus
  0.32–0.97″. Render source light at 0.21–1.08″ before convolution in
  both injection and fit. A circular Gaussian foreground has σ = 0.19″
  and flux 0.08. Solve jointly for its flux. For placement only, supply
  a noisy reference with the exact foreground removed. This favorable
  assumption excludes contamination by foreground modeling errors.
* Gaussian pixel noise has σ = 0.015 or 0.04. Reuse the same three
  standard-normal fields (NumPy seeds 41–43) across all configurations.
  SNR is the maximum noiseless convolved source in the fit mask divided
  by σ. The independent units for noise uncertainty are the three fields.
  Report the range of seed-specific median paired changes. The 16th–84th
  percentiles across pairs describe heterogeneity, not confidence bounds.
* Use cubic Hermite for uniform and default MixCDF. For linear MLS
  interpolation use automatic uniform image-plane (magnification) or
  brightness placement with power one, mixing 0.5 and CVT seed 41.
  Interpolation scale is 5, shared KDE and prior scale 8, both capacities
  equal the node count, chunk size 128. Compare graph and integrated MLS
  first derivatives at damping 0.001. Use metric energy throughout,
  no luminosity weighting, signed dense Cholesky and exact determinants.
  Profile the same uniform log-strength range on 17 half-decade points
  from 10⁻³ through 10⁵. A selected endpoint counts as clipping. No
  optimizer start is needed. A separate CVT restart changes the anchor seed.
* The scan passes the true radius dynamically to avoid fixed-design
  caching. The benchmark binds fitted pixels, uncertainties, noise
  normalization and anchors or MixCDF weights as JIT inputs to reuse
  compiled evaluations. The replay uses an independent model and plain
  `evaluate` at the selected strength. Time is the median of five
  synchronized warm scans per fit including mapping, joint inversion
  and evidence for all strengths. Exclude model construction, CPU
  placement, compilation, warmup and rasterization. These dense timings
  do not predict operator or end-to-end inference costs.

## Measurements

Evaluate native interpolation on a common 64² source raster with 0.01″
cells centered on the origin. Require validity at every cell. Count
insufficient render coverage, failed scores and unsupported source queries
separately. No failed case contributes to a metric. Pair only successful
fits on the same scene, lens, noise and seed.

NRMSE is the L2 norm of the source error divided by the truth norm.
Residual is RMS on fitted detector pixels in units of σ. All brightness
and flux biases are fitted divided by true minus one. Total flux integrates
the full 0.64″ square, local flux a disk of radius 0.065″ around the
brightest true cell. Peak bias compares maxima and offset measures their
separation in arcsec, using the first maximum in raster order for ties.
Bridge flux integrates the pair scene at |x| < 0.06″ and |y| < 0.04″,
including knot tails. Signed values retain over- and undershoot.

For quality matches require the larger NRMSE to be at most 1.10 times
the smaller one at equal count. For warm runtime match MLS and graph
within a factor of 1.20 and scattered versus larger square grids within
1.25. The latter comparison uses EPL, σ = 0.015, all morphologies and
three seeds. Square sides 24 and 30 were chosen using pilot scan times.
Selection on a measured outcome describes only the matching subset.

## Equal coefficient counts

All 1,296 baseline fits succeeded at every trial strength. No optimum hit
a bound. Peak detector SNR ranged from 7.58 to 59.58. Entries are medians
over 108 fits per row, except bridge bias over 18 pairs. Flux, peak and
bridge biases are percentages. The last column gives **mean absolute**
bridge error in percent ± one standard error across three field means.
Magnification and brightness label placement. Graph and MLS label priors.

| Nodes | Grid and prior | NRMSE | Residual | Total | Local | Peak | Offset ″ | Bridge | ms | Absolute bridge ± SE |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | Uniform | .470 | .993 | −5.6 | −4.8 | −29.4 | .017 | −43.3 | 5.4 | 36.8 ± 3.9 |
| 144 | MixCDF | .227 | .943 | −2.2 | −2.9 | −11.6 | .010 | +10.5 | 9.2 | 15.5 ± 1.5 |
| 144 | Magnification graph | .446 | 1.042 | −3.2 | −6.5 | −25.9 | .014 | −11.0 | 55.3 | 13.9 ± 2.3 |
| 144 | Magnification MLS | .403 | .972 | −4.8 | −5.3 | −23.7 | .010 | −0.04 | 59.6 | 9.0 ± 0.8 |
| 144 | Brightness graph | .378 | 1.026 | −2.5 | −3.3 | −23.8 | .014 | −10.3 | 55.3 | 13.6 ± 3.0 |
| 144 | Brightness MLS | .379 | .979 | −2.6 | −3.0 | −19.7 | .014 | −7.4 | 59.6 | 11.4 ± 2.4 |
| 324 | Uniform | .315 | .923 | −4.1 | −3.0 | −20.8 | .014 | +2.7 | 18.5 | 8.4 ± 1.3 |
| 324 | MixCDF | .203 | .909 | −2.8 | −4.6 | −15.3 | .010 | +2.9 | 22.2 | 10.0 ± 2.4 |
| 324 | Magnification graph | .383 | .973 | −4.3 | −3.8 | −24.7 | .014 | −7.5 | 127.0 | 10.9 ± 2.8 |
| 324 | Magnification MLS | .365 | .959 | −4.4 | −2.9 | −21.9 | .014 | −4.5 | 145.2 | 8.6 ± 2.6 |
| 324 | Brightness graph | .318 | .960 | −3.5 | −3.0 | −21.4 | .014 | −4.5 | 127.1 | 10.2 ± 3.9 |
| 324 | Brightness MLS | .294 | .952 | −3.7 | −2.7 | −21.6 | .014 | −3.4 | 145.3 | 9.1 ± 3.5 |

MixCDF gives the lowest median source error at each budget. Near-unit
residuals can hide large peak errors. Across both budgets the compact
Sérsic peak is underestimated by 48% for brightness MLS. Its median NRMSE
ranges from .126 on extended emission to .482 on the core plus envelope.
Raising noise from .015 to .04 moves its median NRMSE from .286 to .390
and MixCDF from .178 to .285. Brightness MLS bridge bias changes from
+8.5% for SIS to −8.6% for SIE and −9.0% for EPL. This cancellation
motivates reporting absolute bridge errors.

### Resolution changes on the same observations

Each row gives 324 minus 144 nodes, paired before aggregation. Separate
medians in the first table can move in the opposite direction. For example,
MixCDF mean NRMSE rises from .213 ± .004 to .227 ± .005 across noise
fields and the median paired change is positive despite the smaller
separate median. Log evidence changes include reselecting the strength.

| Grid and prior | ΔNRMSE median [16%, 84%] | Seed median range | Median Δlog evidence | Median time ratio |
| --- | ---: | ---: | ---: | ---: |
| Uniform | −.106 [−.339, .005] | −.114 to −.095 | +23.97 | 3.42 |
| MixCDF | +.022 [.002, .044] | .018 to .026 | −6.31 | 2.41 |
| Magnification graph | −.044 [−.138, −.002] | −.055 to −.033 | +56.15 | 2.29 |
| Magnification MLS | −.036 [−.135, .007] | −.050 to −.024 | +39.24 | 2.43 |
| Brightness graph | −.036 [−.107, .010] | −.042 to −.034 | +9.14 | 2.29 |
| Brightness MLS | −.052 [−.136, −.004] | −.054 to −.050 | +9.73 | 2.43 |

### Similar runtime and quality

All 72 larger square fits succeeded with interior strength optima. Each
comparison below matched all 18 EPL observations. Positive values favor
the square grid. The paired median time ratios across these contrasts
span 0.84–1.20. Graph versus MLS also matched all 108 cases per placement
and budget. At 324 nodes MLS took 14% longer and reduced paired median
NRMSE by .014 for magnification and .012 for brightness.

| Grid and prior | 144 vs uniform 24² | 144 vs MixCDF 24² | 324 vs uniform 30² | 324 vs MixCDF 30² |
| --- | ---: | ---: | ---: | ---: |
| Magnification graph | +.110 | +.143 | +.100 | +.109 |
| Magnification MLS | +.071 | +.136 | +.088 | +.093 |
| Brightness graph | +.082 | +.121 | +.026 | +.035 |
| Brightness MLS | +.072 | +.106 | +.019 | +.039 |

At 144 nodes each scattered configuration matched uniform quality on
26–29 of 108 observations and MixCDF on 0–2. At 324 nodes the counts
against uniform were 16, 23, 36 and 35 in table order, with median
runtime ratios 6.80, 7.80, 6.85 and 7.84. Against MixCDF the counts
were 12, 12, 9 and 18 and ratios 5.69, 6.51, 5.69 and 6.51. This
small dense study gives no evidence of a scattered speed advantage.

## Sensitivity and guidance for issue 30

Change one setting at a time on the 144-node brightness EPL runs at
σ = .015. Each prior has 18 cases per setting. Changes are medians of
paired NRMSE differences from the baseline among successful cases.

| Change | Valid per prior | Graph ΔNRMSE | MLS ΔNRMSE | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Mixing .5 → .8 | 2 | −.022 | −.022 | Only compact and clumps at seed 43 survive |
| Interpolation 5 → 3 | 0 | — | — | Required rays uncovered in every case |
| Interpolation 5 → 7 | 18 | +.181 | +.225 | Graph selects 10⁻³ for core and crossing at all seeds |
| KDE and prior 8 → 5 | 16 | −.053 | −.045 | One or two rays uncovered in each failure |
| Damping .001 → .1 | 18 | <.0001 absolute | −.011 | Median log evidence gains 2.35 and 3.39 |
| CVT seed 41 → 73 | 18 | −.003 | +.002 | MLS 16th–84th percentile −.035 to +.017 |

All 72 failed controls lacked coverage. They represent 36 distinct
placement failures counted under both priors. No trial exhausted the
full-width capacity or failed only at the source raster. Six wide-support
graph selections hit the low strength bound. The baseline strength range
is adequate for these mocks at half-decade resolution.

* For overall source fidelity on these small images start with MixCDF.
  Among scattered options favor brightness sampling at .5 with a reliable
  foreground-cleaned reference. Magnification placement remains useful
  without such a reference and recovered the bridge well with MLS.
* Keep positive KDE areas at scale 8 and interpolation scale 5 for this
  setup. Check required rays including the PSF halo before inference.
  Narrower KDE improved conditional errors but lost coverage. This control
  changes prior support and mean area together. For independent area
  calibration see [issue 09](../../.scratch/unstructured-source-pixelization/issues/09-areas.md).
* On source maps alone favor brightness MLS at 324 nodes. Damping .1 is
  worth checking for MLS given the smaller 144-node errors in the EPL
  control. Retain .001 as the tested cross-family setting for both priors.
  Graph is cheaper. Interpolated recovery cannot exclude oscillatory
  coefficients documented in [issue 12](../../.scratch/unstructured-source-pixelization/issues/12-compare-priors.md).
  Combine these findings with mass, gradient and resource qualification
  before selecting a public default. This study covers neither positivity
  nor luminosity weighting and provides no population or real-data guarantee.

## Reproduction

The main scan used implementation `c984501`. The runtime extension and
replay are in `01c6480`. Both runs used the library at integration
`0285ca5`. Hardware was RTX 3090 GPU 2 with driver 550.107.02, FP64,
Python 3.11.18, JAX and jaxlib 0.7.1, NumPy 1.26.4, SciPy 1.17.1 and
Caskade 1.1.5. Run separately from other GPU jobs. The two tables have
1,512 and 72 rows. To check retained evidence alone, skip the first two
Python commands and point `out` to the linked experiments directory.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
out=$(mktemp -d)
cd benchmarks
python -u source_recovery.py > "$out/source_recovery.csv"
python -u source_recovery.py --runtime > "$out/source_recovery_runtime.csv"
python -u source_recovery_summary.py "$out/source_recovery.csv" "$out/source_recovery_runtime.csv" --replay
ruff check source_recovery*.py
cd ../tests
pytest -q test_source_recovery.py --tb=short
cd ..
ruff check tests/test_source_recovery.py
```
