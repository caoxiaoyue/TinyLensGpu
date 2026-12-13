# 10: Deliver dense Cholesky reconstruction and exact evidence

**What to build:** Fit a pixelized source through the dense probability model with every supported grid, update mode, prior family and projection resolution.

**Blocked by:** 07 Freeze a reference MixCDF source grid, 08 Decouple brightness projection from source resolution, 09 Integrate all supported priors on MixCDF grids

**Status:** ready-for-agent
**State:** resolved

- [x] Compare recovered physical brightness, PSF-convolved image, residuals, regularization and total score with independent small-system solutions.
- [x] Verify the transformed design and precision in scaled coordinates against the physical solve, including both determinants and the global strength exactly once.
- [x] Confirm trial-dependent geometry or weighting updates prior normalization correctly and fixed-grid reuse agrees with cold evaluations.
- [x] Exercise both interpolation families and preserve the explicit historical replay.

## Comments

Claimed by `t3/ticket-10-cholesky-evidence` at integration base `5938922`.

Implementation `5440242d8ca5ed89e5b27c8c0c0e85a55b464f61` connects the
[dense fit](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model.py)
to the rectilinear source prior. The solve uses unit-strength precision in
scaled coordinates. Derivative weighting retains its scale dependence, so
a fixed grid can reuse its weighted precision and determinant only when
both the projection and rho are fixed. [Dense diagnostics](../../../TinyLensGpu/ObservationModel/LensImage/inversion_result.py)
report the full source energy and both scaled log determinants including strength.

[Independent NumPy checks](../../../tests/test_dense_source_evidence.py)
use the public PSF-convolved design, fitted amplitude scales and physical axes
for a 4×4 source and a masked 6×6 detector with 2×2 subpixels. They assemble
individual penalty rows, solve physical and scaled systems, and integrate
the Gaussian in detector space for the score (float64, rtol 1e-10, atol 1e-9).
The 96 cases cross both grids and update modes, geometries, weights and
envelopes with all three orders. They use bilinear for dynamic grids and
cubic Hermite for fixed grids, projection sizes 4, 6 and 3 for orders 0,
1 and 2, and strength 3700 for first order and 3.7 otherwise. Three JIT
comparisons vary geometry, projected weights or rho and compare with fresh
fixed-mass models. The [historical replay](../../../tests/test_congruence_adaptive_regularization.py)
pins uniform sampling, pixel units and node weighting explicitly.

CPU verification passed all 241 tests in the combined run (51 dense
evidence cases before adding the second envelope, 190 other regressions).
The expanded dense evidence file passed all 99 cases separately, giving
289 distinct passing cases. Integration tip `5938922` was already merged.
GPU qualification, new joint/NNLS comparisons and gradient qualification
remain separate tickets.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short --disable-warnings test_dense_source_evidence.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit \
  test_dynamic_mixcdf.py test_uniform_source_prior.py test_pixelized_inversion.py
pytest -q --tb=short --disable-warnings test_dense_source_evidence.py
```
