# 11: Support dense positivity and joint semi-linear inversion

**What to build:** Recover non-negative sources and jointly fit foreground light under the new priors with the dense backend.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** resolved

- [x] Compare dense NNLS with independent constrained solutions, including active zero components and physical amplitude recovery.
- [x] Verify joint unconstrained and constrained predictions, residuals, prior blocks and scores using unit-amplitude lens-light bases and the separate lens-light penalty.
- [x] Show that source scaling never rescales foreground amplitudes and source-only behavior is recovered when foreground bases are absent.

## Comments

Claimed by `t3/ticket-11-source-pixelization` at integration base `6fbb3b8`.

Implementation `76344a080820a4ccf1d6b9a1b80566362d6864dd` exposes the
[foreground regularization energy](../../../TinyLensGpu/ObservationModel/LensImage/inversion_result.py)
used by the [dense score](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model.py).
It is zero without foreground bases. The existing solve already scales only
source coordinates. NNLS retains full Gaussian determinant terms evaluated
alongside the constrained fit, without truncated Gaussian integration.

[Eight physical comparisons](../../../tests/test_dense_source_evidence.py)
cross NNLS and Cholesky, derivative and node weighting, and zero or two
unit-flux Gaussian foreground bases. They use a 4×4 MixCDF source, 3×3
projection, first-order metric energy, source strength 3.7, rho 2.3 and
foreground precision 4 on a masked 6×6 detector with 2×2 subpixels.
SciPy NNLS and NumPy least squares solve the augmented physical system
independently. Both source and foreground have active zero and positive
components in the joint NNLS reference. The tests check physical amplitudes,
component images, residuals, chi-square, separate energies, both determinants
and total score. Float64 fits use absolute and relative tolerances of 1e-10
for Cholesky and 1e-5 for interior-point NNLS near active bounds. Scores use
atol 1e-7 and rtol 1e-10.

CPU verification passed all 219 cases including the historical replay.
CUDA was unavailable. Integration tip `6fbb3b8` was already merged.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short --disable-warnings test_dense_source_evidence.py \
  test_pixelized_inversion.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit
```
