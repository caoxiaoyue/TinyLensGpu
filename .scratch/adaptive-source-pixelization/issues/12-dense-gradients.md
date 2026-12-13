# 12: Qualify dense score gradients and precision

**What to build:** Provide a quantified dense reference for gradient-based inference with moving grids and adaptive prior normalization.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** resolved

- [x] Compare derivatives of the image, penalty, determinant terms and full score with finite differences in mass, log strength and luminosity strength at smooth points.
- [x] Exercise dynamic and fixed maps, separate projection resolutions, both interpolation families and both weighting modes. Check one-sided behavior at parameter boundaries.
- [x] Compare float32 and float64 at high strength and on compact sources. Record justified tolerances and explicit handling for invalid or non-finite evaluations.
- [x] Check JIT and batched values and derivatives against individual dense evaluations.

## Comments

Claimed by t3/ticket-12-source-pixelization from integration commit 6fbb3b8.

Implementation `e49bb2679e5a713fd9663ddf6a58bf6a0a2d1c31` adds
[`evaluate_with_evidence_terms`](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model.py)
for differentiable access to the same source energy and scaled determinants
as the host diagnostics. Negative and NaN sampled rho previously scored as
zero rho. Reject these trials and infinite log strength using the evidence
validity flag, finite penalty (-1e10 here) and nonfinite gradient. Discard
raw terms and derivatives on invalid trials.

[CPU qualification](../../../tests/test_dense_source_gradients.py) used a
compact Gaussian (sigma 0.12), external shear, 6×6 detector, 2×2 subpixels,
3×3 PSF and 4×4 MixCDF source with first-order metric energy. Both dynamic
and fixed maps (reference gamma1 0.1) crossed both weights with bilinear
projection size 3 and cubic Hermite size 5. At (gamma1, log lambda, rho)
= (0.137, 1.2, 2.3), maximum absolute float64 Jacobian discrepancies over
36 image pixels, source energy, both log determinants and score were
1.93e-8, 3.86e-9 and 3.15e-9 respectively by parameter. The second-order
right derivative at rho zero differed by at most 8.71e-9. Step 1e-5 is near
the cube root of machine epsilon to balance cancellation and truncation.
Absolute tolerance 1e-7 covers subtraction near zero, with 1e-6 relative
allowance for larger derivatives. JIT batched reverse-mode score gradients
differed from individual forward-mode derivatives by at most 1.46e-13.
Scores and gradients use tighter atol 1e-9 and rtol 1e-10 without differencing.

For dynamic bilinear derivative weighting at lambda exp(1.2) and 100000,
maximum absolute float32 versus float64 errors were 3.96e-5 and 5.56e-5
for values, 6.37e-6 and 1.11e-6 for derivatives (rounded up). Dividing by
1 + absolute reference gives at most 8.14e-7 overall. The 5e-6 mixed
tolerance allows roughly 42 float32 epsilons for solve and reduction error.
These bounds apply to this small smooth fixture only. CUDA was unavailable.

CPU verification passed 10 qualification and 210 regression cases.
Integration tip `6fbb3b8` was already included.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -s -q test_dense_source_gradients.py --tb=short
pytest -q --disable-warnings test_dense_source_evidence.py test_pixelized_inversion.py \
  test_adapt_image.py::test_dense_invalid_exact_evidence_preserves_reconstruction_and_rejects_gradients
```
