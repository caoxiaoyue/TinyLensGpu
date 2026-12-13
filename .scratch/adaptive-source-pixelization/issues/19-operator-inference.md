# 19: Verify operator gradients, cache reuse and batched inference

**What to build:** Run complete operator likelihoods in repeated, differentiated and batched inference without stale geometry, priors or evidence.

**Blocked by:** 12 Qualify dense score gradients and precision, 16 Score dynamic source priors with SLQ, 17 Support Overlap, block and evidence-floor approximations, 18 Recover non-negative sources and foregrounds with operator solvers

**Status:** ready-for-agent
**State:** resolved

- [x] Compare full score gradients with dense references and finite differences under matched solver constraints and estimator settings. Account for active-set changes and stochastic error.
- [x] Vary mass, reference, axes, projection size, envelope and strengths independently. Compare warm and cold results and confirm valid fixed-geometry reuse.
- [x] Check JIT and batched inference against individual evaluations in both precisions, with and without foreground light.
- [x] Verify all applicable solver and evidence combinations retain matrix-free execution and expose invalid or unconverged outcomes.

## Comments

Claimed on `t3/ticket-19-adaptive-pixelization` at integration tip `de84792`.

Implementation `dcf7c538f2ea5433bd8f9580d4c2fc1ff58f5f40` updates the
[operator](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py)
and [Overlap](../../../TinyLensGpu/ObservationModel/LensImage/_overlap_logdet.py).
A traced negative or NaN rho previously scored as zero rho. Invalid strengths
now flag the primary solve, return zero reconstruction and a finite sampling
penalty, and identify the offending parameter in host diagnostics. Dynamic
block assembly now passes its result into the floor dispatch explicitly,
avoiding a captured batched mass tracer. This computes native blocks even
for coarse rejections. Unmasked multi-window Overlap renders each window
separately to avoid storing one detector column per source pixel.

[Inference tests](../../../tests/test_operator_inference.py) use the
[shared fixture](../../../tests/test_dense_source_evidence.py) with 30 fitted
pixels on a 6×6 detector, 2×2 integration, bilinear MixCDF, 3×3 projection,
asinh derivative weighting and first-order metric energy unless specified.
Joint fits add two Gaussian bases with precision 4. Block width is 2.
Float64/float32 tolerances are 1e-11/1e-5 for PCG and 1e-8/1e-4 for PNPG
and Schur APG. SLQ uses seed 17.

- At (shear, log strength, rho) = (0.137, 1.2, 2.3), float64 joint 4×4
  full probing (16 colors × 16 steps) gave maximum absolute score derivative
  errors of 4.79e-13 against dense Cholesky and 1.50e-5 against dense NNLS
  using forward AD through the interior-point iterations. Operator reverse
  AD agreed with centered differences (step 1e-5) within 2.21e-9 across
  all three solvers. Source and foreground active sets stayed unchanged
  at both endpoints. This comparison excludes active-set transitions.
- On 8×8 joint PCG the maximum absolute error against the same estimator's
  centered differences was 4.39e-8 across block, Overlap tile 1 and SLQ.
  SLQ gradient errors against dense Cholesky were (+0.99678, −0.08191,
  −0.00117) at 4 probes × 4 steps and below 4e-13 at 64 × 32. This
  single-seed observation does not bound errors for other budgets or data.
  Second-order source-only SLQ with floor −1e5 agreed with differences
  within 1.49e-6 at the lower budget.
- On a fixed 4×4 grid, 80 prepared and moving-mass PCG comparisons against
  fresh dense fits agreed within 8.53e-14 in score and 1e-8 in source
  brightness. The axes remained exact. The baseline score −88.58277
  changed to −96.97729 with a vertically reflected reference, −69.91945
  with axes from shear 0.2 instead of 0.1, −86.85842 with projection 4,
  and −98.43720 with pow1. Each fixed change rebuilds the model and JIT
  callable. Dynamic trials varied shear, log strength and rho separately
  and repeated the initial strengths.
- All 42 compiled batch cases use 8×8 grids and two chunks of two, each
  containing a valid trial and one NaN or negative rho. Valid scores
  matched individual JIT evaluations within 1.03e-4 in float32 and 1.28e-13 in
  float64. Invalid scores were −1e10. Lowered programs were checked for
  full 64² and 66² curvature arrays and both orientations of the fitted
  design. This covers PCG, PNPG and Schur APG with SLQ (4 × 4), Overlap
  tile 1 and block, source-only and joint, plus source-only second-order
  SLQ with floor −1e5. Single-window exact Overlap and full-color tiny
  SLQ are outside this storage check. Twelve zero-budget cases returned
  nonconvergence, zero images and sources, and −1e10. Invalid strengths
  produced explicit diagnostics and nonfinite gradients.
- Batch tests use log strengths 1.2 and 1.3 for first order and −3.8 and
  −3.7 for the stiffer second order. As a float32 stress check, omit the
  −5 adjustment in the floor case and evaluate the same valid proposals
  with `jax.jit(lambda p: fit.evaluate(p, evidence_floor=-1e5))`.
  PNPG reached 1000 iterations with metrics 0.00163 and 0.00150 against
  1e-4, visibly rejecting both trials. PCG and Schur APG converged, with
  batch versus individual differences up to 0.00696 in the initial run
  pairing valid proposals together. The lower-strength parity tolerance
  does not extend to this regime. CUDA was unavailable.

CPU verification passed 64 ticket cases in focused groups and 22 related
regressions. Reproduce from the repository root with

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
cd tests
pytest -q -s --tb=short --disable-warnings test_operator_inference.py
pytest -q -s --tb=short --disable-warnings test_local_source_evidence.py \
  test_overlap_evidence.py::test_overlap_compiled_score_keeps_only_window_sized_design_panels \
  test_overlap_evidence.py::test_overlap_score_uses_exact_partial_windows_on_the_block_solution \
  test_overlap_evidence.py::test_joint_overlap_distinguishes_auxiliary_failure_from_primary_failure
pytest -q -s --tb=short --disable-warnings \
  test_operator_autodiff.py::test_operator_failed_forward_keeps_penalty_and_rejects_gradient \
  test_evidence_floor.py::test_coarse_low_mixed_dynamic_mass_outer_grad_and_recon_grad \
  test_evidence_floor.py::test_coarse_low_skip_supports_all_operator_solvers
```
