# Post-30 verification

[Issue 30](../../issues/30-release.md) · [Specification](../../spec.md) ·
[Release limitations](../../../../docs/validation/unstructured-release.md)

Implementation `e6ef8ec` on integration `d7d5b71`. This recheck covers
the changes requested after qualification. It leaves the parent decision
and the original measurements intact.

## Specification and behavior

* With a one-iteration PCG budget, a failed forward solve previously
  returned a supported zero at the origin. Queries and rasters now mark
  the entire failed reconstruction invalid and return NaN. Native FITS
  export raises `InvalidReconstructionError`. A converged all-zero joint
  solution with a failed auxiliary evidence solve still round-trips,
  including a valid zero at the origin without a detector image.
* Both backends reject nonfinite fitted noise independently of the seed
  selection. A one-node grid cannot estimate its KDE scale. It requires
  fixed coordinates and an explicit positive finite area. The previous
  disconnected-pixel placement test used a single dynamic node. It now
  puts two centroids on three disconnected pixels and checks eligibility.
* Square PNPG diagnostics again unpack into seven values. Scattered PNPG
  retains its active-set gradient flag. Constructor checks reject negative
  or nonintegral PNPG solve and power budgets, invalid Schur APG budgets
  and negative or nonfinite tolerances. Zero budgets remain available.
  The change does not alter iteration defaults, convergence thresholds,
  physical normalization, damping or calibration.

## Implementation and test organization

Both backends now obtain graph, MLS and area-normalized zeroth-order
precision from the same function. Solver-specific coordinate transforms
remain with the corresponding backend. The shared grid builder selects
and traces anchors or seed pixels and computes diagnostics at render rays.
The simulators still supply their own pre-convolution support masks.

The five source recovery regressions moved to the core suite with a local
144-coefficient synthetic control. It scans the 17 strengths through the
public dense evaluation and checks a fresh single evaluation. Timing and
the larger paired study remain in benchmarks. The six retained EPL
pair-scene methods replayed successfully with the [issue 28 commands](../../issues/28-source-recovery.md).
A timed brightness-graph extended SIS scan at seed 41 and noise 0.015
returned a positive median duration. No timing threshold was added to core.

## Verification

Use the [release environment](README.md) with `PYTHONPATH` pointing to
the isolated checkout, preallocation off and no disposable experiments.
Runs used Python 3.11.18, JAX 0.7.1 and RTX 3090 devices. Core modules
ran in separate pytest groups. Each command below starts in its suite
directory. The examples and benchmarks ran in their own processes.

| Suite | Command | Result |
| --- | --- | --- |
| Core | `pytest -q test_unstructured_*.py` | 296 passed across 20 modules after rerunning the corrected magnification file |
| Core | `pytest -q test_dynamic_mixcdf.py` | 25 passed |
| Core | `pytest -q test_source_queries.py test_source_fits.py test_pixelized_source_support_mask.py` | 34 passed |
| Core | `pytest -q test_pixelized_operator.py -k 'pnpg or invalid_constrained_controls'` | 32 PNPG and four control checks passed in separate runs |
| Core | `pytest -q test_operator_autodiff.py -k pnpg` | 8 passed |
| Core | `pytest -q test_uniform_source_geometry.py test_dynamic_source_bbox_autodiff.py` | 12 passed |
| Core | `pytest -q test_source_recovery.py` | 5 passed |
| Core | `pytest -q test_repository_boundaries.py` | 1 passed in a fresh clone |
| Examples | `pytest -q test_unstructured_demo.py` | 4 passed |
| Benchmarks | `pytest -q test_adaptive_source_resources.py test_pixelized_operator_dispatch.py` | 5 CPU and 2 GPU checks passed in separate runs |

A second copy containing only the package, core tests and pytest.ini
passed all 16 selected cases covering recovery, primary versus auxiliary
failure, FITS, noise and constrained controls. No example or benchmark
imports were available in that copy. These are targeted regressions.
See [original suite results](suites.md) for unrelated failures and missing
dependencies in the wider repository.

## Numerical rechecks

From the root with one visible GPU per command, run the following in
separate processes. The final MLS command is expected to exit nonzero
at the reconstruction gate.

```bash
D=.scratch/unstructured-source-pixelization/experiments
python -u "$D/release_defaults.py" gradients
python benchmarks/unstructured_resources.py 2048
XLA_CLIENT_MEM_FRACTION=0.92 python benchmarks/unstructured_resources.py 2048 --defaults
XLA_CLIENT_MEM_FRACTION=0.92 python benchmarks/unstructured_resources.py 2048 --defaults --prior mls
```

The [ten-parameter EPL checks](review-gradients.txt) passed FP64 finite
differences for both backends and both priors. Dense FP32 passed.
Against their own FP64 gradients, the default FP32 operators missed the
1% median relative error and 0.999 cosine targets. Graph gave 6.79%
and 0.99623, MLS 7.37% and 0.97164. These measurements apply to the
EPL default-setting audit only. Neither candidate qualifies as a default.

The [2048² GPU records](review-gpu.jsonl) use the issue 27 SIS scene,
20,000 supplied anchors and one 24 GiB RTX 3090 per process. The narrow
graph configuration converged in 30 PCG iterations on both proposals.
Forward and differentiated scores agreed and both gradients were finite.
With release settings and explicit graph, both proposals converged in
46 iterations with finite gradients and matching scores of 2,260,758.75
and 2,260,792.25. Peak device memory was 22,812 MiB. This checks
feasibility only. With explicit MLS, both solves exhausted 400
iterations with residual norms 15.96 and 16.05. The benchmark stopped
before scoring. The original MLS limitation remains.
