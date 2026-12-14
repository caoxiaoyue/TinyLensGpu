# Dynamic source grid resource measurements

The [RTX 3090 measurements](adaptive-source-gpu.jsonl) and
[CPU controls](adaptive-source-cpu.jsonl) exercise dynamic source grids
and priors on a synthetic detector. See the [GPU results](#gpu-results)
for the trade-off between batch size, solver cost and evidence accuracy.

## Reproduce

Run from the repository root with the package dependencies installed.
The [sweep](../../benchmarks/adaptive_source_sweep.sh) writes one JSON
object per completed configuration. Select a single available GPU by its
full UUID, or use the default visible index 0.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
# Replace 3 with the idle device index on this host.
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
python - <<'PY'
import jax
import jax.numpy as jnp
x = jax.jit(lambda a: a @ a)(jnp.ones((512, 512))).block_until_ready()
print(x.devices(), x[0, 0])
assert x.device.platform == "gpu" and x[0, 0] == 512
PY
benchmarks/adaptive_source_sweep.sh gpu > gpu.jsonl
```

The sweep forces the CUDA backend and the
[measurement program](../../benchmarks/adaptive_source_resources.py)
checks the actual device and source dtype. A failed CUDA initialization
stops the sweep. Check for 20 rows and inspect each trial's validity before
reporting GPU results. For CPU controls and benchmark tests use

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
taskset -c 0-7 benchmarks/adaptive_source_sweep.sh cpu > cpu.jsonl
export PYTHONPATH="$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
cd benchmarks
pytest -q test_adaptive_source_resources.py
```

Change the affinity range on hosts with different CPU availability.
From the root with the selected UUID still exported, a longer SLQ run uses

```bash
PYTHONPATH="$PWD:$PYTHONPATH" JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 \
  python benchmarks/adaptive_source_resources.py --platform gpu \
  --grid 32 --batch 4 --projection 8 --precision float64 --estimator slq \
  --stride 4 --steps 16 --iterations 400 --repeats 30
```

## Host and CUDA check

The 2026-12-14 GPU sweep used revision `f45ecb0` with
benchmark `cc74875` in the tinylens_gpu environment. The selected
GeForce RTX 3090 (24 GiB, UUID `GPU-6decf90f-efc9-95e1-752c-73a9dd583f9a`)
reported 24243 MiB free and 0% utilization at selection. Only this UUID
was visible to JAX. The synchronized JIT check returned 512 on CUDA
device 0. Each row records the host inventory separately from the selected
UUID. The earlier CPU control run encountered CUDA initialization error
3, as recorded in [ticket 22](../../.scratch/adaptive-source-pixelization/issues/22-gpu-qualification.md).

The host used an Intel Xeon Platinum 8350C, Linux 6.8.0-40 and NVIDIA
driver 550.107.02. Python 3.11.18, JAX, jaxlib, jax-cuda12-plugin and
jax-cuda12-pjrt 0.7.1, NumPy 1.26.4, Caskade 1.1.5 and pip CUDA runtime
12.9.79 were installed. PJRT reported CUDA 12090.

## Workload and measurement boundaries

- The deterministic 16×16 image doubles as the reference. At centered
  pixel coordinates it is a unit-width Gaussian ring of radius 5 multiplied
  by 1 + x/10. Noise standard deviation is 0.1 with no random draw.
  Exclude radii above 7.5. Use pixel scale 0.1, the five-point PSF with
  center 0.6 and axial neighbors 0.1, bilinear interpolation and 2×2 rays.
  This is a compute fixture without a lens recovery truth.
- Source-only external shear has second component 0.03. The first component
  runs from 0.13 to 0.15 inclusive within a batch, starting at 0.13 for
  one trial. Dynamic MixCDF uses the library defaults (0.85 mixing,
  24 kernels, bandwidth multiplier 1.2, threshold 2, power 2). The uniform
  control also updates dynamically. First-order metric energy uses asinh
  derivative weighting with rho 2.3 and 8×8 projection unless specified.
- Compare signed PCG with width-4 block preconditioning against dense
  Cholesky through 16×16. PCG gets 400 iterations with relative tolerance
  1e-5 in float32 or 1e-10 in float64. SLQ uses seed 17, stride 2 and
  8 steps or stride 8 and 32 steps. Overlap uses width 2. Block evidence
  uses the preconditioner blocks. All strengths are linear lambda.
- Each row starts a fresh process. For each stage record JIT lowering and
  compilation separately, run one untimed warm-up, then synchronize every
  output tree on each of ten calls with device-resident inputs. Report
  batch size divided by median wall time. Valid throughput discounts failed
  PCG and rejected scores. Null errors exclude those trials and unusable
  references. Scores are operator minus dense, source errors are relative
  Euclidean norms. The float64 comparison rebuilds the dense model and
  proposals in double precision.
- Mapping includes ray tracing, grid refresh and stencil construction.
  Projection consumes that mapping, including any extra tracing required
  by a different projection size. These isolated kernels materialize
  intermediate outputs. Their times cannot be summed to predict a fused fit.
  Evidence increment is median evaluate minus median reconstruct, including
  both dynamic determinant terms and other score work. Independent
  compilation and timing noise can give a negative difference.
- Executable bytes count XLA arguments, outputs and temporary buffers less
  aliases. The allocator high-water mark, when available, covers setup
  through full operator evaluation before the isolated stages or dense
  reference. CPU allocator peaks are unavailable. Timings are indicative
  on a shared machine. No timing thresholds apply across machines.

## GPU results

All 38 trials in the 20 corrected configurations returned valid scores
and converged in 9–63 PCG iterations, matching the corresponding CPU
iteration counts. The largest absolute SLQ score difference between
devices was 0.00120 or less. Each of the 92 measured stages has ten
synchronized samples. The corrected sweep stopped after row 14 with
SIGTERM and resumed at row 15 using the same UUID and settings. Each
configuration runs independently in a new process.

### Fixed-seed regression

The [initial sweep at `9b088cf`](adaptive-source-gpu-before.jsonl) is
historical. All PCG fits converged, yet the 8×8 float64 MixCDF score at
lambda 3.7 with four probes differed from the CPU score by 1.94043.
Using all 64 probes hid the problem. On the same low-budget case,
disabling XLA constant folding restored agreement. The original GPU
result was consistent with reading the four signed probe rows as
interleaved entries. This changed which physical nodes shared a probe.

The [source SLQ implementation](../../TinyLensGpu/ObservationModel/LensImage/_source_slq.py)
now pads and permutes the static NumPy probes into contiguous rows
before conversion to JAX. Mass-dependent factors and solves remain on
device. Both sweeps used standard compiler settings. To repeat the
[regression](../../tests/test_dynamic_slq.py) on the selected GPU, run
from the root after the CUDA setup above.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
cd tests
pytest -q test_dynamic_slq.py::test_accelerated_prior_and_budget_error
```

On this separate seed-71 fixture, four probes and four Lanczos steps
gave absolute batched JIT versus eager score differences of 0.253 and
2.016 before the fix for first and second order respectively. Both
passed on GPU and CPU after the fix. The 1e-8 absolute tolerance allows
roundoff above the 1e-10 PCG target when comparing the same float64
estimator. Accuracy against dense Cholesky depends on the probe budget.

### Block evidence and batch scaling

These float32 MixCDF runs use lambda 3.7 and 8×8 projection. Compile time
covers evaluation after lowering. Other times are synchronized medians per
batch. Buffers are XLA's evaluation estimate. Peak is the JAX allocator's
high-water mark, excluding CUDA context and other non-allocator memory.
The last column compares valid trials per second with the corresponding
[CPU control on logical CPUs 0–7](#cpu-controls) on this host.

| Axis nodes | Batch | Compile s | Mapping ms | Projection ms | Solve and render ms | Evaluate ms | Buffers MiB | Peak MiB | Valid trials/s | PCG iterations | GPU/CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 4.69 | 0.910 | 0.112 | 2.157 | 2.217 | 0.174 | 0.267 | 451 | 10 | 0.48 |
| 8 | 4 | 3.16 | 0.867 | 0.117 | 2.031 | 2.255 | 0.679 | 0.784 | 1774 | 10 | 0.93 |
| 32 | 1 | 3.99 | 0.780 | 0.111 | 3.546 | 4.923 | 0.476 | 0.574 | 203 | 18 | 0.35 |
| 32 | 4 | 3.41 | 0.864 | 0.114 | 3.081 | 5.164 | 1.588 | 2.006 | 775 | 18 | 1.07 |
| 64 | 1 | 3.63 | 0.901 | 0.110 | 6.700 | 13.226 | 1.528 | 2.001 | 76 | 32 | 0.40 |
| 64 | 4 | 3.61 | 0.845 | 0.111 | 5.841 | 13.197 | 5.539 | 8.259 | 303 | 32 | 1.29 |
| 128 | 1 | 4.44 | 0.767 | 0.119 | 17.566 | 35.279 | 5.764 | 8.229 | 28 | 62 | 0.65 |
| 128 | 4 | 3.65 | 0.909 | 0.109 | 15.334 | 49.196 | 22.409 | 32.639 | 81 | 62–63 | 2.15 |

For a single trial the CPU was faster at every grid size. At batch four,
the 32×32 throughput difference was small. The clearest GPU advantage was
at 128×128, where batching raised GPU throughput 2.87×. The extra score
work there cost 33.86 ms per batch, about 69% of evaluation time. Mapping
and projection each stayed below 1 ms at this size. All 20 block trials
matched CPU iteration counts. The largest absolute GPU–CPU score difference
was 0.00882 at 128×128. Both backends use approximate block determinants.

Quadrupling the source unknowns from 64² to 128² increased peak allocation
4.11× at batch one and 3.95× at batch four. The respective buffer estimates
grew 3.77× and 4.05×. Even the four-trial peak was below the 1024 MiB for
one dense float32 curvature matrix at 128². This is consistent with linear
storage in the number of nodes for these two sizes, fixed detector and
block width. Other determinant estimators can require larger workspaces.

### GPU precision and evidence cost

For the single 8×8 MixCDF trial, each score error is relative to float64
dense Cholesky. The source column gives the larger relative error across
the two SLQ budgets. Increments are milliseconds per batch above the
median solve and render time.

| Precision | Lambda | PCG iterations | Relative source error | 4 probes × 8 steps | Increment ms | 64 probes × 32 steps | Increment ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| float32 | 3.7 | 10 | 9.01e-6 | +2.36655 | 1.27 | +4.63e-4 | 5.52 |
| float32 | 3700 | 13 | 9.45e-7 | +0.04497 | 1.20 | +5.38e-4 | 5.42 |
| float64 | 3.7 | 19 | 1.14e-10 | +2.36650 | 2.89 | −1.14e-13 | 11.99 |
| float64 | 3700 | 22 | 1.89e-12 | +0.04448 | 2.79 | 0 | 12.07 |

Both full-probe float32 fits met the [control tolerances](#estimator-and-precision-controls)
of 0.001 relative source error and 0.01 absolute score error. Four probes
missed the score target even in float64. At lambda 3700 the larger budget
cost 5.42 ms extra on GPU versus 40.52 ms on CPU in float32, and 12.07
versus 57.04 ms in float64. Dense evaluation at this small size took just
1.01 ms in float32 and 2.40 ms in float64 on GPU. For small grids where
score accuracy matters, dense Cholesky was the faster reference.

The full-probe float32 runs peaked at 64.09 MiB despite an executable
estimate of 0.89 MiB. Float64 peaked at 3.04 MiB with a 1.66 MiB estimate.
Use measured peaks when sizing these runs. The measurements do not
isolate the libraries or allocations responsible for the difference.

At lambda 3.7 the 8×8 float32 MixCDF block and Overlap score errors
were +8.485 and +0.413 respectively. Overlap added 0.74 ms. With four
SLQ probes, uniform mapping took 0.218 ms against 0.925 ms for MixCDF.
The uniform score differed from its own dense reference by +0.265.
Across all 8×8 trials, the maximum relative source error was 2.95e-4
or less against same-precision Cholesky and 9.09e-6 or less against
float64 Cholesky. The reference precision matters in this comparison.

At 32×32 and batch four, low-budget SLQ added 3.49 ms with 8×8 projection
and 3.61 ms with 32×32 projection. Both isolated projections took about
0.112 ms. The corresponding CPU increments were 14.74 and 15.82 ms.
PCG took 18 and 21 iterations. Valid throughput was 609 and 580 trials/s
respectively, about three times the CPU controls. Both peaked at 64.10 MiB.
Large grids lack a dense reference in this sweep. Their convergence and
cross-device agreement cannot bound the error of the evidence estimator.

## CPU controls

The [recorded rows](adaptive-source-cpu.jsonl) retain all samples and
per-trial residuals. The following float32 MixCDF block evidence runs use
lambda 3.7. Compile time is for evaluation alone. Times after compilation
are medians in milliseconds per batch. Storage is the full evaluation
executable's estimated buffer requirement in MiB.

| Axis nodes | Batch | Compile s | Mapping ms | Projection ms | Solve and render ms | Evaluate ms | MiB | Valid trials/s | PCG iterations |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 1.15 | 0.51 | 0.06 | 1.07 | 1.06 | 0.25 | 948 | 10 |
| 8 | 4 | 1.43 | 0.88 | 0.11 | 2.31 | 2.10 | 1.42 | 1909 | 10 |
| 32 | 1 | 1.33 | 0.50 | 0.20 | 1.64 | 1.72 | 0.50 | 582 | 18 |
| 32 | 4 | 1.65 | 1.47 | 0.46 | 5.37 | 5.52 | 2.75 | 725 | 18 |
| 64 | 1 | 2.10 | 0.60 | 0.21 | 4.45 | 5.34 | 1.66 | 187 | 32 |
| 64 | 4 | 2.31 | 1.83 | 0.55 | 15.58 | 17.05 | 6.49 | 235 | 32 |
| 128 | 1 | 1.27 | 0.95 | 0.26 | 21.14 | 23.10 | 6.34 | 43 | 62 |
| 128 | 4 | 1.81 | 2.56 | 0.60 | 102.82 | 105.71 | 24.71 | 38 | 62–63 |

All 20 block trials converged. From 64 to 128 nodes per axis the
single-trial storage estimate grew 3.81× for 4× as many unknowns.
A single float32 dense source curvature at 128 would need 1024 MiB.
This comparison applies to block evidence with fixed detector size.
Batch four improved throughput through 64 but lost throughput at 128.
The small negative block increments at 8 indicate that these runs do
not resolve the additional cost of block evidence there.

### Estimator and precision controls

For the 8×8 MixCDF single trial, compare with float64 Cholesky on the
same nominal proposal. The SLQ columns give signed log evidence errors
and the incremental evidence time. Changing probe count leaves the PCG
source unchanged.

| Precision | Lambda | Iterations | Relative source error | 4 probes × 8 steps | Increment ms | 64 probes × 32 steps | Increment ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| float32 | 3.7 | 10 | 9.00e-6 | +2.36655 | 1.15 | +6.58e-5 | 41.53 |
| float32 | 3700 | 13 | 1.12e-6 | +0.04473 | 1.20 | +2.94e-4 | 40.52 |
| float64 | 3.7 | 19 | 1.14e-10 | +2.36650 | 0.90 | +5.68e-14 | 58.19 |
| float64 | 3700 | 22 | 1.89e-12 | +0.04448 | 1.09 | 0 | 57.04 |

The float32 score at the larger budget is more sensitive at high
strength even as the source error decreases. For this stress test the
[benchmark checks](../../benchmarks/test_adaptive_source_resources.py)
allow 0.001 relative source error (100 times the PCG residual target
to accommodate conditioning) and 0.01 absolute log evidence error
(about 1% in the likelihood ratio). The latter leaves margin for
float32 reductions while detecting the observed low-budget discrepancy.
The 4×4 float64 test uses the automatic full-probe, 16-step path and
allows 1e-7 for either error, providing room above the 1e-10 residual
target for conditioning and determinant cancellation. These are regression
thresholds for the stated inputs. A single seed cannot bound SLQ error,
and PCG convergence alone does not certify the evidence.

At lambda 3.7 in float32, block and Overlap gave signed score errors
of +8.485 and +0.413 respectively on the 8×8 MixCDF trial. Overlap
added 1.37 ms. Uniform sampling reduced mapping time from 0.459 to
0.094 ms in the low-budget SLQ control. Its score error against its own
dense reference was +0.265. The two grids represent different models.

At 32×32 with four trials, low-budget SLQ added 14.74 ms with 8×8
projection and 15.82 ms with 32×32 projection. Projection alone took
0.430 and 0.125 ms respectively. The matching resolution reuses the
stencil. PCG took 18 and 21 iterations respectively. Projection changes
the prior as well as the work per evaluation.

CPU measurements used the library at `f274ce8` and benchmark implementation
`cc74875`. The first three rows had their 400-iteration limit added to
the JSON from the sweep default after collection. All 20 rows ran on
CPU. CUDA plugin discovery also logged a no-device diagnostic when
visibility was deliberately empty for CPU controls.
