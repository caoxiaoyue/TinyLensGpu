# Unstructured source GPU qualification

[Issue 27](../../.scratch/unstructured-source-pixelization/issues/27-gpu.md) · [Benchmark](../../benchmarks/unstructured_resources.py) · [Per-proposal results](unstructured-source-gpu.jsonl)

The 2048² image with 20,000 moving nodes passed on one 24 GiB RTX 3090.
The fit used 1,441,128 pixels and 14,480 additional PSF halo pixels.
All 1,455,608 rays had coverage on both proposals. The two PCG solves
took 30 iterations each. Log evidence was 2,253,637.75 and 2,253,706,
respectively, identical to the scores returned with gradients. Derivatives
in Einstein-radius and natural-log-strength order were (75,382.52, 6,576.76)
and (−27,347.24, 6,561.29). These are finite gradients of a fixed-probe
approximation. Accuracy against exact evidence and optimizer reliability
need separate qualification.

## Model and measurement

The benchmark creates two Gaussian clumps, lenses them with a centered
SIS of Einstein radius 1, convolves with a five-point PSF (0.6 center,
0.1 per axial neighbor) and adds independent Gaussian noise of standard
deviation 0.05 with seed 27. The field is 3.2 units across. Fit both annuli
0.24 ≤ |r − 1| ≤ 0.52. Include every contributing halo pixel before
convolution. There is no foreground or source suppression. Keep the same
native data when changing subpixel integration.

Supply deterministic image-plane anchors from alternating SIS images
of a sunflower pattern uniform in source area between radii 0.21 and 0.55.
This controls the node distribution across resource comparisons and
bypasses automatic placement. Back-project all anchors at every proposal.
Use linear MLS interpolation with bandwidth scale 2, KDE and graph
bandwidth scale 5, first-order damping 0.001 and no luminosity weighting.
Use 24 interpolation and 32 prior slots (96 and 128 candidate slots),
8,192 queries per chunk, nsub 1, Jacobi PCG with relative tolerance
1e−5 and 400 forward iterations available. Pair four shared probes at
depth 12 with seed 27 for the two determinants. This costs 48 Lanczos
operator applications per determinant, excluding reverse-mode work.
The benchmark parameters are experimental choices for this scene.
Default selection and reruns with release settings belong to issue 30.

Use FP32 on GPU 0, driver 550.107.02, PJRT CUDA 12090, JAX and jaxlib
0.7.1, Python 3.11.18 and NumPy 1.26.4. Each row uses a fresh process.
For each of reconstruction, evidence and value with gradient, lower and
compile once, synchronize a first execution, then synchronize two timed
executions of that same compiled executable at (1, ln 100) and
(1.0001, ln 100 + 0.01). The compiled executable accepts only parameter
values and cannot retrace. The reported means describe these two calls,
without a statistical uncertainty estimate. Evidence overhead subtracts
reconstruction time from forward time. It includes both SLQ terms,
score assembly and any compiler differences. JAX peaks are cumulative
allocator high-water marks through each phase. Device peaks sample the
whole GPU every 100 ms with nvidia-smi, including context, reservations
and display use. Short transients may escape sampling. The JSONL also
retains compiler temporary sizes, first calls, both warm samples,
true PCG residual norms, coverage, area and neighbor summaries.

## Synchronized results

Times are mean milliseconds per proposal after warm-up. The PCG column
gives iterations at both proposals. All eleven configurations passed
coverage, converged PCG, finite evidence and finite reverse-mode gradients.

| Side or variant | Nodes | Rays | PCG | Reconstruction | Evidence | Value and gradient | JAX MiB | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 500 | 6524 | 15/15 | 6.75 | 15.69 | 43.46 | 129 | 556 |
| 256 | 2000 | 24312 | 15/15 | 19.88 | 52.45 | 127.56 | 262 | 740 |
| 512 | 5000 | 93688 | 20/20 | 82.00 | 172.54 | 483.25 | 1053 | 1520 |
| 1024 | 10000 | 367464 | 25/25 | 305.17 | 682.05 | 1965.21 | 3565 | 5004 |
| 2048 | 20000 | 1455608 | 30/30 | 1354.16 | 2837.17 | 8447.49 | 14758 | 18684 |
| block | 2000 | 24312 | 14/14 | 35.37 | 63.48 | 153.25 | 529 | 1546 |
| capacity | 2000 | 24312 | 15/15 | 33.06 | 84.61 | 213.37 | 335 | 996 |
| chunk | 2000 | 24312 | 15/15 | 23.63 | 56.78 | 134.75 | 262 | 742 |
| nsub | 2000 | 97248 | 15/15 | 72.42 | 158.45 | 438.42 | 1036 | 1480 |
| budget | 2000 | 24312 | 15/15 | 19.66 | 80.86 | 601.40 | 300 | 968 |
| mls | 2000 | 24312 | 45/45 | 41.18 | 71.42 | 173.29 | 262 | 742 |

The last six rows change one setting group each on the 256² scene.

- Spatial block Jacobi (size 8) saved one iteration but increased total
  time and memory. Jacobi was cheaper here.
- Increasing widths to 32 and 48 raised gradient time by 67%. Reducing
  the chunk to 1,024 changed it by 6%. Across these two variants and
  block Jacobi, score shifts from baseline were at most 0.004 and
  relative gradient component changes below 0.01%. At 2048² the maximum
  interpolation and prior occupancies over both proposals were 15 and
  21 active, 57 and 53 candidate. Recheck capacities over a new lens
  range or anchor distribution before reusing these settings.
- nsub 2 quadrupled rays and raised gradient time by a factor of 3.44.
- With 16 probes and depth 24, the forward evidence overhead grew from
  32.6 to 61.2 ms. The first score changed by −24.57 and its mass
  derivative from −5,004.78 to −3,516.33. The inexpensive sweep budget
  cannot be presumed accurate. At 2048² the four-probe overhead was
  1.48 s. Compiling reconstruction, evidence and the differentiated
  likelihood took 12.14, 13.15 and 26.86 s respectively, excluding lowering.
- The MLS prior at the same strength needed three times the graph PCG
  iterations. Equal strength does not imply equal reconstruction quality.
  [Issue 26](unstructured-gradients.md) reports precision failures on
  other weakly damped problems. This sweep does not establish general
  FP32 reliability at damping 0.001.

### Separate stress limit

At 4096² and 50,000 nodes, both proposals covered 5,765,008 fitted
pixels plus 28,960 halo pixels (5,793,968 rays). Both converged in 35
PCG iterations. Warm reconstruction averaged 5.97 s and evidence 11.90 s.
The scores were 9,033,993 and 9,034,141. The JAX peak through evidence
was 7,308,611,584 bytes. The whole-device peak was 13,078 MiB.
The compiled reverse pass required 58,753,109,552 bytes (54.72 GiB)
of temporary storage alone, above both the 19,073,089,536-byte JAX
allocator limit and physical memory. The benchmark stopped before
gradient dispatch. That figure is a compiler requirement, separate
from the measured peaks. This configuration cannot supply gradients
on this card. Further work could checkpoint the per-chunk PSF diagonal
and Lanczos actions to reduce retained reverse-mode intermediates.

### Padding failure

The first 2048² trial returned finite evidence and log-strength gradients
but NaN Einstein-radius gradients. The final incomplete graph chunk
included synthetic queries at the origin, outside every kernel. Even
though those rows were discarded, reverse mode differentiated a zero
divided by zero. A [four-node regression](../../tests/test_unstructured_graph.py)
reproduced NaN against a centered difference of −7.840418. Commit
`9e8cc5b` keeps the normalization finite for zero-mass rows. Real node
rows include their own positive area. The corrected run retained the
same two scores and solver tolerance.

## Reproduction

Run at benchmark commit `d034cae` or later with no disposable inputs.
The 2048² process was started before adding the 4096-only allocation
guard. Its measured code path is unchanged.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
benchmark=benchmarks/unstructured_resources.py
for side in 2048 128 256 512 1024; do python "$benchmark" "$side"; done
python "$benchmark" 256 --preconditioner block
python "$benchmark" 256 --width 32 --reg_width 48
python "$benchmark" 256 --chunk 1024
python "$benchmark" 256 --nsub 2
python "$benchmark" 256 --probes 16 --steps 24
python "$benchmark" 256 --prior mls
python "$benchmark" 4096
```

Each invocation writes one JSON record to standard output and progress
to standard error. A 4096² executable whose compiler temporary allocation
alone exceeds the JAX allocator limit records the limit before dispatch.
