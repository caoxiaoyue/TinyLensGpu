# J0946 dense L-BFGS timings and numerical checks

This check uses the Refine-Mass medians from the
[J0946 pipeline](../../examples/pix_src_demo_operator/pipe/subhalo_0946/README.md).
The input stage SHA-256 was
`80426627b5f28f9953b1bfddba78eeb0ebc90fca379eb3f5c5cd2c14c4def1bb`.
The arc contains 4,431 fitted pixels, with 4 × 4 subpixels per native pixel.
The fixed 30 × 30 MixCDF source and the 0.1 arcsec potential grid contribute
900 and 1,669 unknowns. Of these potential nodes, 1,343 have valid derivatives.
Both paths start each fit from the same unconstrained cubic Hermite inversion
and zero correction. Both use the same full PSF, noise, signed fields, source
prior, fourth differences and all-node amplitude prior.

## Reproduce

The benchmark needs the local `data` and `output_slam_dense` products of a
completed Refine-Mass fit. Run each command in a fresh process, with one GPU
visible. A new reconstruction output directory keeps earlier results intact.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0

cd benchmarks
python lbfgs_j0946.py --dense-solver jax --compare-scipy --repeats 5 \
  --strengths 3 1.5e6 900 \
  --strengths 2.854887741449406 1795338.8530979746 707.0331195683087 \
  --strengths 2 1e4 1e4 \
  --strengths 2.815360693636464 1569049.7064325437 1742.0722223467703 \
  --max-warm-ms 300 --output j0946_timings.json

cd ../examples/pix_src_demo_operator/pipe/subhalo_0946
python run_pt_iter.py --output output_pt_dense
python run_pt_iter.py --dense-solver scipy --output output_pt_reference
```

For the paired check, the [benchmark](../../benchmarks/lbfgs_j0946.py)
replays the observation once and hands the same arrays to both solvers.
It calls `fit` directly, with a separate warm-up per solver and strength
triple. Time includes whitening, all function and gradient evaluations,
a fresh endpoint curvature and local GN evidence, qualification and
synchronized result arrays. The reported speedup divides the two warm
medians. After timing, the benchmark compares every pair of warm fits on
the common derivative-valid nodes and fitted image pixels. The optional
`--max-warm-ms` checks each median separately.

To compare on an entire search path, pass a previous `evaluations.jsonl`
to the benchmark. This runs each logged strength triple once on a shared
observation, including failed fits. Exclude the first row for warm timing.
The original scores, maps and optimizer states are never reused.

```bash
cd ../../../../benchmarks
python lbfgs_j0946.py --dense-solver jax --compare-scipy \
  --replay-evaluations ../examples/pix_src_demo_operator/pipe/subhalo_0946/output_pt_dense/evaluations.jsonl \
  --output j0946_replay.json
```

## Numerical method

The reference whitens in data space. The JAX solver uses a scaled Cholesky
factor of the full 2,569 × 2,569 joint matrix. If `X` is the transpose of
the unblurred native-pixel Jacobian, `P` the cropped PSF response and `N`
the noise covariance, the image curvature is
`X (Pᵀ N⁻¹ P) Xᵀ`. Caching the middle factor saves repeated PSF work.
The implementation keeps the entire source–potential coupling. The
determinant lemma gives the same log determinant ratio using the joint
matrix and the prior as the original data-space calculation.

Both optimizers begin with 30 history pairs and the same stopping tolerances.
Once the fixed reference curvature predicts a relative objective decrease
below `1e-8`, device L-BFGS can use up to 96 pairs. This changes the search
direction. It never terminates or qualifies a fit. The
[solver guide](../guides/potential-correction.md#fixed-strength-l-bfgs)
describes the mixed-precision controls and fixed MixCDF evaluation.

CPU and accelerator reductions can take different paths through a
nonconvex objective. The JAX solver reevaluates the objective and gradient
with the original Hermite renderer and recomputes the undamped GN
curvature at the returned fields. The determinant uses the complete
matrix. The evidence remains a local GN Laplace approximation.

## One complete fit

These measurements used one GeForce RTX 3090, Python 3.11, JAX 0.7.1,
NumPy 1.26.4 and SciPy 1.17.1. The four rows follow the command above.
The last row is a high-scoring triple from a pilot search. The reference
column uses the data-space solver on the same prepared observation.

| Strengths (source, fourth difference, amplitude) | Float64 reference | Float64 JAX | Warm range, JAX | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 3, 1.5e6, 900 | 7695 ms | 196.2 ms | 193–221 ms | 39.2× |
| 2.855, 1.795e6, 707 | 8428 ms | 250.2 ms | 244–255 ms | 33.7× |
| 2, 1e4, 1e4 | 8754 ms | 271.8 ms | 271–274 ms | 32.2× |
| 2.815, 1.569e6, 1742 | 7352 ms | 182.4 ms | 180–184 ms | 40.3× |

At the first triple, whitening dropped from 1098 to 38.5 ms, the optimizer
from 1711 to 114.3 ms and the endpoint from 4893 to 35.8 ms. The JAX solver
used a median of 142 accepted steps. Each phase is a separate median.
All 20 warm pairs had the same peak cell. Maximum absolute differences
were 8.23e-6 in log evidence, 2.28e-11 in objective and 6.60e-7 in δκ.
The largest noise-normalized RMS image difference was 2.19e-7.

Cold costs are separate. Preparing this observation took 64.0 s, and the
first JAX fit took 23.1 s including the fixed reference and compilation.
For repeated calls, keep the prepared fitter alive. The script already
does this within a DE search.

## End-to-end differential evolution

Two independent Float64 runs started from the same Refine-Mass files and
used the default broad bounds, seed 947, population multiplier 8 and 10
generations. The reference here is the staged implementation before the
optimization. Search time is the script's timer around SciPy differential
evolution, including its cold first fit. It excludes upstream preparation,
automatic bound construction and plotting. The JAX process took **273.2 s**
from launch through plot export.

| Float64 solver | Search time | Qualified / attempted | Selected trial | Log evidence | χ² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original data-space SciPy | 3634.3 s | 225 / 264 | 228 | 13098.335441 | 1947.04272 |
| Joint Cholesky JAX | 189.0 s | 227 / 264 | 228 | 13098.335490 | 1947.04260 |

Both searches reached their generation budget. The result is the highest
qualified score visited, with no claim of convergence of the outer search.
The fitted peak remained at (−0.70, +1.10) arcsec with δκ = 0.144849.
Across derivative-valid cells the maximum absolute δκ difference was
1.46e-7. The image difference was 4.75e-7 RMS in noise units. The selected
JAX fit took 176.1 ms for 118 accepted steps and all evidence calculations.
A separate fixed-strength process at the same JAX triple took 97.7 s
including the cold start, with an absolute log evidence change of 9.93e-5.

| Warm JAX fits, broad bounds | Count | Median | Mean | 90th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| All, including failed fits | 263 | 225.0 ms | 660.8 ms | 2380 ms | 2730 ms |
| All qualified fits | 226 | 202.9 ms | 367.0 ms | 863.0 ms | 2131 ms |
| Log evidence above 13090 | 80 | 177.2 ms | 181.1 ms | 203.3 ms | 239 ms |

Of the 263 warm fits, 164 took at most 300 ms. All 37 failures reached the
3,000-step cap and returned no evidence. These failures used 90.8 s,
52.3% of all warm fit time. Every one of the 157 fits with up to 250
accepted steps took at most 274 ms. Across this run a least-squares fit
to the timings gave about 82 ms plus 0.787 ms per accepted step
(R² = 0.997). The slope includes line-search trials and depends on the
hardware and problem. The fitter never uses this estimate to stop.

For the 62 qualified fits over 300 ms, median whitening and endpoint
times were 38.2 and 35.8 ms. Optimization alone took a median of 590 ms,
compared with 96.2 ms for the 80 high-scoring fits. The largest log
evidence among the slow fits was 13062.94. A time limit would discard
qualified solutions and change the search.

The two independent upstream Float32 replays differed slightly, with
a maximum change of 1.01e-7 dex in
the resulting strength coordinates. Among 225 common successes, 223 had
absolute log evidence differences below 0.000181, including all 80 above
13090 (maximum 6.21e-5). The differences at trials 102 and 254 were
−3.94 and +13.41. Neither was near the selected score. Only JAX qualified
trials 86 and 107. The [paired comparison](#numerical-comparison-over-a-search-path)
below isolates numerical effects with identical inputs.

## Float32 comparison

Adding `--dtype float32` to the four-triple benchmark gave warm JAX medians
of 166, 157, 204 and 163 ms. The corresponding Float32 data-space medians
were 1823, 1801, 1922 and 1849 ms. The fast Float32 path keeps the full
Cholesky factors in Float64 and the original SciPy optimizer. The largest
absolute difference across these 20 Float32 pairs was 0.0616 in log evidence
and 0.00701 in δκ. The peak cell agreed in every pair.

Under the original broad DE settings the fast Float32 path took 232.5 s
for 264 trials, with a warm median of 216.6 ms and mean of 843.1 ms. It
selected trial 236 with log evidence 13098.203125, χ² 1955.02 and peak
δκ 0.121245 at the same position. This is a different strength triple.
Use Float64 for the accuracy and search-time comparison on this data set.

## Optional local refinement

In the broad search with seed 947, the 97 warm trials with fourth-difference
strength below `1e5` consumed 132.5 of 173.8 s. The remainder took 248.5 ms
on average. The highest log evidence below the cutoff was 13087.28. This
split was identified **after** the broad search on this data set.

To keep the broad source and amplitude ranges while testing the smoother
region, run the following command from the J0946 example directory.

```bash
python run_pt_iter.py --output output_pt_smooth --log10-lambda4 5 6.671593116267506
```

At seeds 947, 948 and 949 the respective warm means were 222.2, 288.6 and
209.4 ms. The pooled mean was 240.1 ms and 690 of 787 warm fits finished
within 300 ms. One fit reached 3,000 steps and the maximum took 2.45 s.
This changes the search domain. The speedup includes the effect of drawing
different candidates, and weaker priors are excluded.

For a follow-up near the best region, the following bounds were estimated
from the 24 highest scores of an earlier JAX search on these data, expanded
by about 0.25 dex on each side and rounded within the broad search bounds.
They are specific to this observation. The demo's defaults are unchanged.

```bash
python run_pt_iter.py --output output_pt_local \
  --log10-lambda-s 0.1 0.8 --log10-lambda4 5.7 6.67 --log10-lambda0 2.8 3.9
```

The 264 proposals gave 263 distinct fits, all qualified. One repeated
triple was served from the search cache. The 262 actual warm solves took
172.7 ms median, 176.5 ms mean, 194.3 ms at the 90th percentile and
247.0 ms maximum. The search took 65.6 s and selected trial 258 with
log evidence 13098.390174, χ² 1947.69 and peak δκ 0.144253 at the same
position. The narrower bounds cannot assess solutions outside this region.

Repeating this local refinement with seeds 948 and 949 took 65.9 s and
65.0 s of search time. The three runs made 792 requests in total. Four
were cache hits and three were cold starts. All **785 warm fits** qualified
and took at most 247.0 ms, with a pooled mean of 174.8 ms and a 90th
percentile of 191.7 ms. The three peak positions agreed, with δκ from
0.14417 to 0.14483. The highest visited log evidences were within 0.00077
of one another.

### Effect of seed and search bounds

We also repeated the original broad search for both additional seeds.
The table pools actual warm solves from seeds 947, 948 and 949. Each
search had its own Refine-Mass replay, initial inversion, 264 DE requests
and one cold solve. Cache hits have no entry in the timing distribution.

| Bounds | Qualified within 300 ms / warm fits | Median | Mean | 90th percentile | Reached 3,000 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Broad | 513 / 788 | 213 ms | 632 ms | 2359 ms | 106 |
| Raise only the lower bound on the fourth difference | 690 / 787 | 177 ms | 240 ms | 349 ms | 1 |
| Local in all three strengths | 785 / 785 | 172 ms | 175 ms | 192 ms | 0 |

Across the broad runs, 205 warm fits scored above 13090. They all took
less than 248 ms. The nine winners had the same peak cell. The peak
amplitude for the broad searches ranged from 0.11591 to 0.14485, as the
short outer searches visited different strengths.

We then refit all nine winning triples on one shared observation with
each solver, using three warm repetitions per triple. The median JAX
times ranged from 166.0 to 176.5 ms, versus 7016 to 7274 ms for SciPy.
Both solvers gave the same ranking by median log evidence. Across these
27 pairs the maximum absolute differences were 8.05e-7 in log evidence,
8.42e-12 in objective and 5.83e-8 in δκ. The largest image RMS difference
was 6.97e-8 in noise units. The difference between this replay and each
winner's original JAX score reached 1.61e-4, illustrating the importance
of sharing the prepared input for a solver comparison.

## Numerical comparison over a search path

### All 264 proposals of the default Float64 run

The `--replay-evaluations` command above refit all 264 triples from the
default JAX search with seed 947. Both solvers received the same newly
prepared observation, starting source and strengths. Both qualified the
same 225 trials. The remaining 39 hit the 3,000-step cap and neither
solver reported log evidence for them. The median of all 263 warm times
fell from 7801.0 ms to 219.9 ms (35.5×). This is a paired replay of
fixed proposals, separate from the two independent DE searches above.

The first ten ranks agreed. Trial 228 won with log evidence
13098.335484251 for SciPy and 13098.335484145 for JAX. The maximum
absolute δκ difference there was 8.00e-8. All 225 paired successes had
the same peak cell. The 80 trials with reference log evidence above 13090
had a maximum absolute log evidence difference of 5.19e-6 and a maximum
absolute δκ difference of 1.63e-7. Their JAX fits took at most 243 ms.

In 223 of 225 pairs, objective differences were below 1.77e-10 and
absolute log evidence differences below 0.000192. Two lower-scoring
trials reached different local solutions. Differences here are JAX minus
SciPy, with strengths in source, fourth-difference and amplitude order.

| Trial | Strengths | SciPy log evidence | Δ log evidence | Δ objective | Max abs. δκ difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 30 | 5.0831, 115179, 2.8347 | 12828.24 | +0.0550 | −1.503 | 0.371 |
| 254 | 2.5670, 114.64, 399.88 | 12541.45 | +3.349 | +0.547 | 0.817 |

### Earlier frozen sequence and identical-field determinant checks

A separate paired test took all **263 distinct strength triples** from an earlier
Float32 data-space DE run on this observation, in evaluation order. It refit
every triple in **Float64** with the original data-space implementation and
the new joint Cholesky implementation. The two processes read one frozen
Refine-Mass replay and initial inversion. The fitted data, noise, valid
derivative nodes and strengths matched exactly. This comparison holds the
trial coordinates fixed even when the optimizers qualify different trials.

| Paired subset | Count | Max abs. Δ log evidence | Max abs. Δ objective | Max abs. δκ difference | Max image RMS / noise |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both qualified | 237 | 2.61 | 0.0551 | 0.800 | 0.0177 |
| Both qualified, absolute objective difference below 1e-6 | 236 | 1.64e-4 | 1.22e-10 | 2.48e-5 | 1.04e-6 |
| Reference log evidence above 13090 | 105 | 1.02e-5 | 6.62e-11 | 2.95e-7 | 3.11e-7 |

The two solvers selected the same triple, trial 252, with log evidences
13098.30381651 and 13098.30381670. All 237 common successes had the same
peak cell. At trials 32 and 135 the reference hit the 3,000-iteration limit.
The JAX solver qualified these in 2,861 and 2,617 iterations. No reference
success was lost. Both methods withheld the evidence for all failed fits.

Trial 142 at strengths (3.47628, 37.9240, 453.171) is important when using
weak regularization. Both results satisfied the endpoint checks, but the
optimizers reached different fields. The objective was 866.306596 versus
866.361641, with log evidence 12457.675181 versus 12460.286174. The two
determinant calculations were then evaluated **at each identical returned
field** for seven triples, including that pair. Across all 14 comparisons,
the maximum absolute log evidence difference was 7.79e-10. The maximum
absolute GN stationarity difference was 1.75e-23. A different optimization
path accounts for the large difference at trial 142.

Replaying nine trials on a separately prepared observation gave both
solvers a failure at trial 3, with no published evidence. On that replay
the different endpoints occurred at trial 72 and the log evidence
difference at trial 142 was 0.00013. Small changes in the Float32 upstream
replay and in GPU reductions can affect which weakly regularized solutions
agree. A single list of exceptional trial numbers does not generalize.

We also replayed seven points from the independent broad Float64 search
on a second shared input. Both methods reached the iteration limit at
trials 86 and 107. The winning trial 228 agreed within 2.4e-7 in log
evidence. Trials 102 and 254 differed by −20.13 and +10.06, respectively.
At 102 the recovered peak cell changed as well. These low-scoring fits
can be sensitive to optimizer trajectory even at fixed inputs.

Finally, we evaluated both determinant formulas on both sets of returned
fields at the two winning triples and at 102 and 254. This used a fresh
fit on the frozen observation. Over these eight equal-field comparisons
the largest absolute log evidence difference was 1.57e-9. This tests
the determinant implementation separately from convergence to a specific
local optimum.

Over the 262 warm trials of this fixed sequence, including failures, the
median fell from 8469 to 235.5 ms and the mean fell from 12792 to 602.9 ms.
All 105 high-scoring JAX fits took at most 253 ms. The 13090 cutoff describes
this particular data set after the run. It has no role in fitting, stopping
or selecting trials.

## Long iterations

The broad default prior search includes weakly regularized fields that can
use all 3,000 iterations. Refreshing the whitening metric after 256 iterations
was tested separately on 35 trials chosen to include many long solves.
It reduced the median there from 1602 to 632 ms but moved several solutions
to different local optima. At one common success the log evidence changed by
more than 17. The shipped solver keeps the fixed reference metric and
unchanged budget for every trial.

## Reproducibility on this JAX build

The measurements use JAX's default GPU reductions. Leave the experimental
`--xla_gpu_exclude_nondeterministic_ops` flag unset on this build. In a
separate 4 × 4 control with that flag enabled, batched reverse-mode
derivatives disagreed with finite differences in 112 entries. Forward
mode and the explicitly assembled Jacobian agreed with finite differences
to within 3.1e-9. With standard settings small differences between runs
remain possible, especially for weak priors.
