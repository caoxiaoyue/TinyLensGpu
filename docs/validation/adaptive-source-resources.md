# Dynamic source grid resource measurements

**CPU controls only, 2026-12-14. GPU qualification remains open.** These
measurements exercise the dynamic grid and prior on a synthetic detector.
They do not establish speed, precision or memory requirements on CUDA.

## Reproduce

Run from the repository root with the package dependencies installed.
The [sweep](../../benchmarks/adaptive_source_sweep.sh) writes one JSON
object per completed configuration. Select a single available GPU by its
full UUID, or use the default visible index 0.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
nvidia-smi -L
CUDA_VISIBLE_DEVICES=0 benchmarks/adaptive_source_sweep.sh gpu > gpu.jsonl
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
For a single GPU measurement, for example a longer SLQ run, use

```bash
PYTHONPATH="$PWD:$PYTHONPATH" CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 \
  python benchmarks/adaptive_source_resources.py --platform gpu \
  --grid 32 --batch 4 --projection 8 --precision float64 --estimator slq \
  --stride 4 --steps 16 --iterations 400 --repeats 30
```

## Host and CUDA check

The CPU was an Intel Xeon Platinum 8350C. Python 3.11.18, JAX, jaxlib,
jax-cuda12-plugin and jax-cuda12-pjrt 0.7.1, NumPy 1.26.4, Caskade 1.1.5,
pip CUDA runtime 12.9.79. Linux 6.8.0-40, NVIDIA kernel module and loaded
system libcuda 550.107.02. Three GeForce RTX 3090 devices on PCI buses
01–03 each reported 24243 MiB free. NVML could not obtain a handle for
0000:04:00.0. The cause of the initialization failure is unconfirmed.

The normal environment and a clean library path both failed before
execution. Direct driver initialization returned 3 with unrestricted
visibility, each listed index or UUID, all pairs of indices and the three together. JAX failed even
with PCI ordering and individual UUIDs. Lazy module loading with devices
0,1,2 also failed. To repeat these process-local checks run

```bash
nvidia-smi -i 0,1,2 --query-gpu=name,uuid,pci.bus_id,driver_version,memory.free --format=csv
for dev in 0 1 2 0,1 0,2 1,2 0,1,2 $(nvidia-smi -i 0,1,2 --query-gpu=uuid --format=csv,noheader); do
  echo "$dev"
  CUDA_VISIBLE_DEVICES="$dev" python -c 'import ctypes; print(ctypes.CDLL("libcuda.so.1").cuInit(0))'
  env -u LD_LIBRARY_PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$dev" \
    JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python - <<'PY'
import jax
y = jax.jit(lambda x: (x*x).sum())(jax.numpy.arange(10)).block_until_ready()
print(y.device, int(y))
assert y.device.platform == "gpu" and int(y) == 285
PY
done
```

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

Measurements used the library at `f274ce8` and benchmark implementation
`cc74875`. The first three rows had their 400-iteration limit added to
the JSON from the sweep default after collection. All 20 rows ran on
CPU. CUDA plugin discovery also logged a no-device diagnostic when
visibility was deliberately empty for CPU controls.
