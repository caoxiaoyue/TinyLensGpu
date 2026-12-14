# 03: Recover local slopes with linear MLS

**What to build:** Let a dense fit opt into first-order compact Wendland MLS and compare it to normalized order zero on the same fixed grid.

**Blocked by:** [02 Reconstruct a fixed scattered source with Cholesky](02-fixed-dense.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 13, 14, 15

- [x] Measure slope recovery on analytic fields and show finite behavior near collinearity with dimensionless slope-only stabilization. Meet 1e-10 FP64 constant and weight-sum targets.
- [x] Demonstrate signed interpolation without clipping and distinguish insufficient coverage from a dark source.

## Comments

Claimed on `t3/implement-linear-mls` at integration tip `f92b332`.

Implementation `c75807661d4e3f6ddd324b4462e99e5e296bc84d` accepts
`UnstructuredConfig(mls_order=1)` (the configuration default) with the
existing zero-order metric prior. The full-node reference centers the
radius-scaled coordinates and solves for two slopes with a provisional
1e-7 ridge after normalizing the kernel. The intercept is unpenalized.
The [MLS tests](../../../tests/test_unstructured_mls.py) independently
solve the three-parameter normal equations and check a signed dense
Cholesky reconstruction with JIT. The [order-zero tests](../../../tests/test_unstructured_dense.py)
continue to exercise the nonnegative mapping and exact evidence.

The synthetic 3×3 detector has spacing 0.4, zero shear, delta PSF, nsub=1,
four irregular nodes of area 0.36, support radius 1.8, noise 0.01 and
unit prior strength. In CPU FP64, applying `mapping(order)` to each
column of `NODES` and comparing to flattened X and Y gave maximum absolute
errors of 0.404 and 0.246 at order zero and 3.80e-6 and 1.56e-6 at order one
(rounded up). Maximum absolute row-sum and constant 3.5 errors were below
2.23e-16 and 8.89e-16 respectively. The minimum linear weight was −0.274.
With node y coordinates multiplied by 0 or 1e-9, the resolved x error
stayed below 6.81e-7. A 100-fold dilation preserved the weights.
A separate tilted line tests FP32 with a looser absolute slope tolerance
of 0.05. This ridge still needs broader calibration.

Before stabilization the collinear solve produced nonfinite weights.
Before the diagnostic change both orders reported only a generic failure
for a grid shifted by 10. They now identify insufficient coverage while
a covered dark image has valid evidence. Adaptive support remains with 08.

Verification from the checkout without `workspace/`:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_mls.py test_unstructured_dense.py test_unstructured_result.py test_pixelized_inversion.py::test_diagnostics_match_evaluate_and_report_unrequested_none test_pixelized_replay.py
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_mls.py test_unstructured_dense.py test_unstructured_result.py
```

All 73 CPU and 57 CUDA (RTX 3090) checks passed at the implementation
commit. `git merge integration/unstructured-source-pixelization` reported
already up to date at `f92b332` after verification.
