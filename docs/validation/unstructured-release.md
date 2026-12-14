# Unstructured source qualification

**No first-order default qualifies.** Keep the constructor error for an
unspecified method. Both candidates remain explicit experimental controls.
Keep square fits unchanged. For mass inference on similar small simulations,
compare with MixCDF and measure coverage, strength clipping and recovery
before interpreting a scattered fit. Neither the physical damping nor the
strength prior can be calibrated from gradient accuracy alone.

[API and migration](../guides/unstructured-source.md) ·
[Ticket 30](../../.scratch/unstructured-source-pixelization/issues/30-release.md) ·
[Commands and retained measurements](../../.scratch/unstructured-source-pixelization/experiments/release/README.md)

## Decision record

These are constructor settings unless a specific experiment is named.
With no qualified winner there is no single first-order release model.
The controls below explicitly choose each candidate and leave the other
grid settings alone. Separate repeats of the full prior studies preserve
their original, different physical configurations.

| Choice | Decision and evidence |
| --- | --- |
| Placement | Keep dynamic magnification sampling by default. Seed 0, up to 20 Lloyd steps. In two dimensions use squared target density divided by quadrature occupancy to compensate for square-root CVT site density. Changing nsub leaves anchors fixed. |
| Weighted placement | Retain optional brightness, SNR and custom weights with uniform fallback. The generic fraction 0.8, power 2 and SNR threshold 2 are starting values. Prefer testing 0.5 and power 1 with a clean reference on the source-study detector. Brightness can lose required rays. |
| Interpolation | Keep Wendland C², order 1, 1e-7 slope-only ridge in dimensionless coordinates. Order 0 for positive interpolation. Base radius 3 times square root of mean area. A kernel sum below 0.25 inside 1.2 base radii smoothly expands support by up to 18%. Reject normalization at or below 1e-7. Use scale 5 for the paired source study only. |
| Area and regularization radius | Keep inverse compact KDE including self and coincidences, kernel integral πh²/7, h = 8 times centered RMS radius divided by √N. Same support for prior rows. Edge overweighting and density contrast remain material. Changing h can change interpolation too. |
| Energy and damping | Use normalized area-weighted squared intensity for order 0. Order 1 adds either integrated MLS gradients or weighted graph differences to 0.001 times that order-0 term in both solve and determinant. Keep 0.001 provisional. The better conditioned 0.1 fits use a different physical prior. |
| Luminosity | Keep rho 0. If enabled, project adapt_image independently of placement. Native squared stencil weights or explicit bilinear projection size, asinh or pow1 envelope. Default derivative weighting uses geometric means, equal graph endpoints and squared slope-column norms for MLS participation. Node weighting changes the penalized field. The fourth-power sensitivity experiment provides no basis to switch. |
| Strength | Keep explicit priors and the trial uniform ln-strength interval [ln(0.001), ln(100000)]. Lower clipping in mass fits precludes calling it calibrated. No evidence here selects a replacement. |
| Solver | Cholesky reference and Jacobi PCG. Spatial blocks can increase time even with fewer iterations. Retain joint Schur coupling. Use NNLS or PNPG explicitly and report the unconstrained determinant approximation. |
| Determinants | Retain shared fixed probes, seed 42, count 16, depth 24 as starting budgets. Check convergence against both exact determinants. A complete block at full depth worked on the tiny controls. Four probes at depth 12 demonstrate resource feasibility only. |
| Storage | Start with 64 active slots independently for rays and prior, four times each for candidates and chunks of 1,024. Check both at every proposed geometry. Resize before inference. The 24/32 widths and 8,192 chunk in the resource experiment belong to supplied annular anchors only. |

## Scope and provenance

The qualification started from integration `1ba12bb9`. The
[regression manifest and rechecks](../../.scratch/unstructured-source-pixelization/experiments/release/suites.md)
cover 94 core modules, 40 example modules and eight benchmark modules
in isolated copies without disposable experiments. All 281 tests in
the unstructured modules and four demo cases passed. The broader suites
remain red. Eighteen core failures reproduced on pre-feature `59f656f`,
as did four optional lenstronomy differences. A missing example package
blocks 103 example cases, 40 setup or collection checks and two benchmarks.
The rechecks distinguish precision, callback and timing effects. These
limitations preclude a repository-wide green release claim.

Runs used Python 3.11.18, NumPy 1.26.4, JAX and jaxlib 0.7.1, CUDA
12090 and driver 550.107.02. The large-array reverse-mode change
in `3f70631` affects neither dense recovery nor the small gradient
fixtures. The two large explicit rows and the large constructor-setting
measurements were repeated with that change. The smaller rows ran on
the unchanged paths. Geometry and calibration records come from
fresh simulations. Replays check the new outputs.

## Numerical checks

The [area calibration](../../.scratch/unstructured-source-pixelization/issues/09-areas.md)
reproduced all 48 rows to printed precision. At side 32 and 4:1 density,
scale 8 gave area 0.998601 on a unit square. At 9:1 it gave 0.860469.
The [prior comparison](../../.scratch/unstructured-source-pixelization/issues/12-compare-priors.md)
reproduced all 93 lines to printed precision. It uses two fixed grids, a circular EPL and a two-Gaussian source. Graph
suppresses alternating coefficients more strongly. MLS admits extra weak
modes near coincidences. Neither property guarantees mass recovery.

The [EPL control](../../.scratch/unstructured-source-pixelization/experiments/release/default-gradients.txt)
uses the [ten-parameter experiment](unstructured-gradients.md), including
rho, a 4² detector, nsub 2 and twelve supplied moving anchors. Only the
first-order method was set on UnstructuredConfig. Both dense and operator
FP64 gradients passed the 1e-4 step-converged difference gate. Dense FP32
medians were 0.00188% graph and 0.00640% MLS. Operator FP32 failed both
the 1% median and 0.999 cosine thresholds for each candidate.

| Prior | FP32 operator median | Cosine |
| --- | ---: | ---: |
| Graph | 4.05% | 0.998432 |
| MLS | 17.78% | 0.986168 |

An independent [repeat on the final code](../../.scratch/unstructured-source-pixelization/experiments/release/repeat-gradients.txt)
again passed all FP64 and dense FP32 comparisons. The FP32 operator
medians were 6.98% graph and 15.34% MLS with cosines 0.996912 and
0.987297. GPU reductions can vary, especially on ill-conditioned fits.
The control is too small to trigger either large-array checkpoint.

The full [gradient matrix](../../.scratch/unstructured-source-pixelization/experiments/release/gradients.jsonl.gz)
repeats issue 26 with its own configurations. Both gates passed for all
36 conditioned comparisons and 7 of 28 stress comparisons.
[Per-case outcomes](../../.scratch/unstructured-source-pixelization/experiments/release/gradient-results.txt)
give FP64 then FP32. Eleven stress pairs passed FP64 and missed FP32
precision. Eight passed FP64 with invalid FP32 evaluations. Joint MLS
at the default SLQ budget missed FP64 and had invalid FP32. Short-budget
positive MLS was invalid at both precisions. The full audit exits 1.
Conditioning on a different physical prior cannot qualify the trial one.

As a sensitivity check, the [intermediate PSF-only experiment](../../.scratch/unstructured-source-pixelization/experiments/release/psf-only-gradients.jsonl.gz)
checkpointed the PSF scan even on small masks. All conditioned cases
again passed. Two stress classifications changed at the default SLQ
budget. Joint graph passed both gates, joint MLS passed FP64 with
invalid FP32. These observations do not isolate the effect of
checkpointing from run-to-run variation. They are excluded from the
release counts.

## Recovery

[Default source preflight](../../.scratch/unstructured-source-pixelization/experiments/release/default-source.jsonl.gz)
uses the 32² [source study](unstructured-source-recovery.md) with both
placements and both methods, 144 or 324 nodes and known mass. Of 864
cases, 646 exceeded regularization capacity and 216 exceeded interpolation
capacity. The other two were the same brightness-weighted SIS pair scene
at seed 42, noise 0.04 and 144 nodes, with 565 missing rays under each
method. No fit was eligible. In particular, a failed KDE can prevent
the ray coverage calculation. A zero uncovered count alone is insufficient.

[Increasing only the two widths to the node count](../../.scratch/unstructured-source-pixelization/experiments/release/resized-source.jsonl.gz)
removed all overflows. Of 864 cases, 648 lacked required-ray coverage,
including all 432 brightness placements. The 108 successful magnification
fits per prior had median source NRMSE 0.310 graph and 0.257 MLS. None
hit the trial strength endpoints. This comparison conditions on coverage.
The full widths are a small dense control and scale poorly.

The separate [paired scan](../../.scratch/unstructured-source-pixelization/experiments/release/source-report.txt)
repeated all 1,512 cases, 72 larger square fits for runtime matching
and six replay checks. The 1,296 base fits with study settings passed
coverage without strength clipping. The 216 perturbations include
coverage failures, for example 32/36 with mixing 0.8. At 324 nodes,
median source NRMSE was 0.3153 uniform Hermite, 0.2030 MixCDF,
0.3830 magnification graph, 0.3645 magnification MLS, 0.3175 brightness
graph and 0.2942 brightness MLS. The paired brightness MLS minus MixCDF
median was +0.0639 with 16th and 84th percentiles +0.0088 and +0.1374.
The 18 pairs within 10% in error had median time ratio 6.44. For
18 low-noise EPL comparisons against 900-node MixCDF at similar time,
the median error difference was +0.0391 and the time ratio 0.947.
See the linked results for noise-field uncertainty, flux, peak, bridge
and image errors, evidence changes and unmatched comparisons.

[Default mass starts](../../.scratch/unstructured-source-pixelization/experiments/release/default-mass.jsonl.gz)
repeat the [mass design](unstructured-mass-recovery.md) for the four
scattered combinations, including the original weighting variations.
At 36 and 64 nodes the default capacities can hold every node. Coverage
failed on 785/1,152 SIS, 862/1,152 SIE and 1,557/1,728 EPL starts.
Only 731 of 4,032 recovered, with 97 additional improved converged misses.
These data cannot establish unbiased population recovery.

For the independently repeated, wider mass study (interpolation 10,
KDE 4, power 1, mixing 0.8, seed 41, full widths), the
[5,184 starts](../../.scratch/unstructured-source-pixelization/experiments/release/starts.jsonl.gz)
include 4,896 main fits with square controls. There were 3,445 recoveries,
1,004 improved converged misses, 447 coverage failures and no stationary
or other failures. The fourth-power control separately recovered 94,
missed 132 and lost coverage 62 times. Among 3,585 completed scattered
main starts, 1,735 hit the lower strength limit. Small count differences
from issue 29 occur even with identical design and seeds. All figures
here use the fresh runs.

For EPL without luminosity weighting, select the highest-evidence
improved converged start per observation. The denominator is 72 per
configuration. Bias and sample SD include misses and exclude failures.
See [all strata](../../.scratch/unstructured-source-pixelization/experiments/release/summary.csv)
and [matched changes](../../.scratch/unstructured-source-pixelization/experiments/release/pairs.csv).

| Grid and prior | Selected | Recovered | Radius bias ± SD (arcsec) | Slope bias ± SD |
| --- | ---: | ---: | ---: | ---: |
| Uniform Hermite | 72 | 21 | −0.0036 ± 0.0039 | −0.135 ± 0.066 |
| MixCDF Hermite | 72 | 63 | −0.0008 ± 0.0022 | −0.013 ± 0.060 |
| Magnification graph | 71 | 23 | −0.0308 ± 0.0527 | −0.171 ± 0.144 |
| Magnification MLS | 70 | 22 | −0.0357 ± 0.0592 | −0.188 ± 0.148 |
| Brightness graph | 68 | 45 | −0.0042 ± 0.0153 | −0.083 ± 0.090 |
| Brightness MLS | 66 | 45 | −0.0059 ± 0.0210 | −0.059 ± 0.102 |

Brightness MLS increased absolute slope error against MixCDF by
0.0382 ± 0.0118 over 66 available pairs (SE across three noise seed
means). Increasing the count from 36 to 64 changed optimized log evidence
by +86.8 ± 10.7 for brightness MLS and +128.1 ± 5.3 for brightness graph
across 94 and 96 matched observations. Small dense results do not
predict operator accuracy, real data, or performance on larger grids.

## GPU capacity

[Fresh records](../../.scratch/unstructured-source-pixelization/experiments/release/gpu.jsonl)
use the [resource experiment](unstructured-source-gpu.md) on one isolated
24 GiB RTX 3090. The explicit configuration is a size-specific recipe
for this SIS with supplied moving sunflower anchors. Use FP32, linear
MLS support 2, KDE and graph support 5, damping 0.001, no luminosity
weighting, widths 24 and 32, chunk 8192 and nsub 1. Jacobi PCG uses
rtol 1e-5 and a 400-step budget. Both SLQ terms use seed 27, four
probes and depth 12. The five-point PSF requires a halo outside the
two fitted annuli. The JSON includes compilation, peak allocator bytes,
device samples, masks, counts, both scores, residuals and gradients.
Each phase warms once and reuses one compiled executable for both
parameter vectors. Times below are synchronized means in milliseconds.

| Side | Nodes | Required rays | PCG | Reconstruction | Evidence | Value and gradient | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 500 | 6,524 | 15 | 6.85 | 15.83 | 43.67 | 556 |
| 256 | 2,000 | 24,312 | 15 | 20.24 | 52.68 | 127.55 | 740 |
| 512 | 5,000 | 93,688 | 20 | 80.76 | 177.45 | 480.45 | 1,520 |
| 1024 | 10,000 | 367,464 | 25 | 305.45 | 682.46 | 1,959.00 | 5,004 |
| 2048 | 20,000 | 1,455,608 | 30 | 1,347.21 | 2,817.17 | 11,584.32 | 7,672 |
| 4096 stress | 50,000 | 5,793,968 | 35 | 5,937.00 | 11,831.98 | 88,007.80 | 23,672 |

At 2048² the two log evidences were 2,253,637.75 and 2,253,706.
Gradients in radius and ln-strength order were (75,382.95, 6,576.77)
and (−27,345.69, 6,561.29). These are finite derivatives of an
approximation. The [initial large runs](../../.scratch/unstructured-source-pixelization/experiments/release/before-large.jsonl)
at 2048² took 8.42 seconds for the gradient and peaked at 18,684 MiB.
Recomputing large intermediates reduced the peak to 7,672 MiB at the
cost of 3.17 seconds per gradient. The initial 4096² reverse program
needed 58,753,108,528 bytes of temporary space.

All six 256² variants passed. Gradient times were 152 ms with spatial
blocks, 212 ms at widths 32/48, 161 ms with chunks of 1,024, 435 ms at
nsub 2, 597 ms with 16 probes and depth 24, and 175 ms with MLS prior.
Blocks saved one iteration but increased the device peak to 1,546 MiB.

### Constructor settings on the same moving anchors

Keep the supplied image-plane anchors, PSF, nsub and FP32. Select graph
and use the constructor settings for everything else on the grid and
operator, including widths 64/64, chunk 1,024, bandwidths 3/8, damping
0.001, Jacobi and 16 probes at depth 24 with seed 42. This tests resource
use with a fixed anchor design. Automatic placement has separate coverage
risks. Both 2048² proposals had zero uncovered rays and no overflow.
Their maxima across proposals were 34 interpolation and 46 prior neighbors.

The [initial sweep](../../.scratch/unstructured-source-pixelization/experiments/release/before-defaults.jsonl)
required 41,902,046,136 temporary bytes to differentiate at 2048².
[Recomputing the PSF grouping](../../.scratch/unstructured-source-pixelization/experiments/release/psf-only.jsonl)
reduced that to 28,595,514,208. Also recomputing the scattered curvature
action reduced it to 10,066,846,288. Each switch is static. Recompute
when the stencil bytes times the number of PSF entries or Lanczos steps,
respectively, exceeds 1 GiB. This heuristic changes memory use and can
change floating-point rounding. It preserves support, damping and probes.

The [first dispatch attempts](../../.scratch/unstructured-source-pixelization/experiments/release/allocator-failure.jsonl)
failed after successful evidence at 2048² with these settings and 4096²
with the narrow recipe. The allocator could not satisfy the contiguous
temporary requests even though each was smaller than its 19,073,089,536
byte limit. Compiler estimates alone do not establish feasibility.
The retry increased the JAX memory fraction with preallocation disabled.
Use a dedicated card. Avoid budgeting other processes from allocator
peak-in-use numbers alone.

| Side | Nodes | PCG | Reconstruction ms | Evidence ms | Value and gradient ms | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 500 | 22 | 22.19 | 76.84 | 475.02 | 694 |
| 256 | 2,000 | 22 | 71.55 | 229.68 | 1,603.48 | 1,560 |
| 512 | 5,000 | 27 | 280.97 | 884.43 | 5,892.87 | 5,138 |
| 1024 | 10,000 | 36 | 1,273.62 | 3,618.58 | 23,763.38 | 11,276 |
| 2048 | 20,000 | 46 | 5,793.02 | 15,049.53 | 118,406.57 | 22,812 |

The [constructor-setting sweep](../../.scratch/unstructured-source-pixelization/experiments/release/gpu-defaults.jsonl)
passed at 2048² with `XLA_CLIENT_MEM_FRACTION=0.92`. Log evidences
were 2,260,758.75 and 2,260,792.25. Radius and ln-strength derivatives
were (27,982.51, 3,800.59) and (−118,051.08, 3,788.15). The narrow
4096² stress run passed with fraction 0.94, log evidences 9,033,993 and
9,034,141 and finite gradients. Its peak left less than 1 GiB free.
Neither result tests convergence of the stochastic objective at this size.

The [MLS comparison](../../.scratch/unstructured-source-pixelization/experiments/release/gpu-mls.jsonl)
at 2048² and fraction 0.92 passed coverage. Both reconstructions reached
the 400-iteration limit with finite arrays and unconverged residual
norms 15.96 and 16.05. The runner stopped before evidence and gradients.
Changing the prior method therefore requires fresh solver checks even
when the anchors, support, damping and capacities are unchanged.
