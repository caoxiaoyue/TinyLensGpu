# 16: Score dynamic source priors with SLQ

**What to build:** Evaluate both prior and posterior log determinants for mass-dependent source models using SLQ and its applicable accelerated variants.

**Blocked by:** 14 Recover sources with matrix-free PCG

**Status:** ready-for-agent
**State:** resolved

- [x] Compare individual determinant terms and combined evidence with dense values at recorded probe seeds, budgets and precision settings.
- [x] Exercise moving geometry, both weightings and changes to luminosity strength. Reuse static prior information only while its dependencies remain fixed.
- [x] Verify fixed-probe score gradients and quantify estimator error as the budget changes without dense production factorizations.

## Comments

Claimed by `t3/implement-slq-pixelization` from integration tip `490ec1c`.

Implementation `2e4abbc017ef5e374ae7fcf8c9f378dfaf3b520e` follows the merge
of integration tip `6d66448`. The [operator](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py)
reports both scaled log determinants through `evaluate_with_diagnostics`.
[Dynamic SLQ](../../../TinyLensGpu/ObservationModel/LensImage/_source_slq.py)
uses the current unit-strength bands. First order and float64 second order
use undamped cyclic reduction on row blocks (paired rows for second order)
and signed sublattice SLQ on the prior-whitened data correction with
`log1p`. Float32 second order uses the same probes on both diagonally
equilibrated operators to avoid factoring an ill-conditioned prior.
Grids through 6×6 use full probing and as many steps as nodes.
Above this size, zero order folds the physical cell measure into the
amplitude scale for the existing Golub–Kahan and bounded-support paths.
No full source curvature or full source Cholesky factor is needed.
The historical pixel/node GMG and block paths retain their prior caches.
The new path reuses prepared mappings and projected brightness when fixed
and computes numerical factors from the active bands at each evaluation.

[CPU comparisons](../../../tests/test_dynamic_slq.py) use the
[shared dense fixture](../../../tests/test_dense_source_evidence.py) with
30 fitted pixels on a 6×6 image, 2×2 subpixels, a 3×3 projection, bilinear
MixCDF interpolation, metric energy, asinh weighting and shear 0.13.
With derivative weighting, strength 3.7, rho 2.3, float64, Jacobi PCG
rtol 1e-10 and seed 71, the signed errors below are operator minus dense.
The larger budgets cover all sublattices. These are single-seed examples.

| Order and grid | Probes × steps | Scaled prior | Scaled curvature | Log evidence |
| --- | ---: | ---: | ---: | ---: |
| First 8×8 | 4 × 4 | 0 | −3.114268 | +1.557134 |
| First 8×8 | 64 × 32 | 0 | 0 | 0 |
| Second 7×7 | 4 × 4 | +5.68e-14 | −1.777251 | +0.888626 |
| Second 7×7 | 49 × 32 | +5.68e-14 | −5.68e-14 | −1.55e-11 |

At seed 17 on a 4×4 grid, all three orders and both weightings agree
within 1e-8 in float64. Float32 derivative weighting with 16 probes and
16 steps gave first-order errors (+5.74e-7, +3.17e-7, −8.94e-6) and
second-order errors (+1.12e-5, −4.81e-6, +5.50e-4) against float64
in the table's column order. Both float32 shear gradients were finite.

JIT reverse-mode derivatives in shear, log strength and rho at
(0.137, 1.2, 2.3) agreed with fixed-probe central differences (step 1e-5)
to within 1e-6 absolute error for first-order derivative weighting
(7×7, 4 probes × 4 steps) and node weighting (4×4, 16 × 16), seed 17.
Warm scores after moving shear or rho matched fresh models within 1e-8.
With fixed mass and rho 0 → 3 → 0, only derivative weighting changed
the second-order scaled prior determinant. GMG and block scores and both
determinants agreed with Jacobi within 1e-8 at the lower 8×8 budget.
CUDA was unavailable. These checks establish neither GPU performance
nor an error bound at other conditioning levels or probe budgets.

The first CPU run passed 20 tests and the historical regression run passed
7 with 14 slow cases deselected. Commands from the repository root follow.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q -s --tb=short --disable-warnings test_dynamic_slq.py \
  test_matrix_free_source.py::test_exhausted_budget_is_visible_and_evidence_is_penalized \
  test_uniform_source_prior.py::test_operator_evidence_cannot_silently_substitute_historical_prior
pytest -q -s --tb=short --disable-warnings -m "not slow" \
  test_slq_evidence.py::test_cyclic_reduction_exact_against_dense_cholesky \
  test_slq_evidence.py::test_slq_small_grid_matches_exact_dense_cholesky \
  test_slq_evidence.py::test_slq_fixed_cache_skips_block_builders_and_reuses_prior_diagonal
```
