# 14: Recover sources with matrix-free PCG

**What to build:** Use the operator backend to reconstruct unconstrained physical source brightness on fixed and dynamic grids without materializing dense source matrices.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** resolved

- [x] Compare prior and full curvature actions, diagonals and basic preconditioned solves with matched dense references across orders, grid types and weights.
- [x] Verify residual stopping criteria, reconstructed images, penalty terms and visible non-convergence behavior for small iteration budgets.
- [x] Demonstrate a large-grid JIT solve with bounded matrix-free storage and retain the historical path.

## Comments

Claimed by Codex on `t3/ticket-14-shared-prior` from integration commit `6fbb3b8`.

Implementation `10ae5ad9100aeb09fe3b7e37fc2806986e902bf5` adds
`preconditioner_type="jacobi"` to the [operator model](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py).
Call `reconstruct` for the physical source, image, grid and PCG status without
evidence. `source_curvature(z_space=...)` returns the operator and exact
diagonal, including cross terms between PSF taps. The [compact precision](../../../TinyLensGpu/utils/inversion/metric_energy.py)
uses the dense model's difference rows with 1, 5 or 11 probes by order.
For tickets 15–17, `operator.data.regularization` exposes unit-strength
`prior_matvec`, `prior_diagonal` and `scaled_bands` in solver coordinates.
The methods take `z_space=True` for scaled coordinates and default to physical
coordinates. Apply global strength once. Jacobi is source-only PCG.
Evidence and unsupported prior combinations raise explicitly. Historical
pixel/node solvers and estimators retain their existing paths.

[CPU checks](../../../tests/test_matrix_free_source.py) compare 48 float64
systems across uniform and MixCDF grids, fixed (cubic Hermite) and dynamic
(bilinear) geometry, both prior geometries, both weights and all orders.
They use the [independent physical precision](../../../tests/test_dense_source_evidence.py),
a masked 6×6 observation, 2×2 subpixels, 4×4 source and 3×3 projection.
The scaled residual is checked against twice the PCG relative tolerance
of 1e-11. Tests compare physical brightness, image and penalty separately.
A one-iteration budget returns an unconverged status and zero reconstruction.

The float32 dynamic MixCDF first-order metric derivative-weighted solve
on a 192×192 source with the same observation converged in 392 iterations
(rtol 1e-5, budget 1600). CPU JAX compiled memory analysis reported
6,882,688 temporary bytes and 149,930 output bytes. The regression bounds
their sum at 1024 bytes per source node when compiler statistics are available.
These are compiler estimates. CUDA was unavailable.

CPU verification commands from the repository root follow. The first run
passed 159 checks before integration's joint dense changes. After merging
`46a8ef6`, the second run passed all 65 checks covering the complete ticket suite and the shared
joint fixture. After merging `2afa0fb`, the last run passed all 9 focused
MixCDF comparisons and the failure, guard and storage checks.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short --disable-warnings test_uniform_source_prior.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit \
  test_pixelized_operator.py::test_source_and_joint_curvature_operators_match_jit_and_dense \
  test_pixelized_operator.py::test_dynamic_adaptive_pixel_prior_uses_the_proposal_grid \
  test_dense_source_evidence.py
pytest -q --tb=short --disable-warnings test_matrix_free_source.py \
  test_dense_source_evidence.py::test_dense_joint_physical_fit
pytest -q --tb=short --disable-warnings test_matrix_free_source.py \
  -k 'large_dynamic or exhausted or helpers or (source_system and derivative and mixture_cdf and metric_energy)'
```
