# 17: Support Overlap, block and evidence-floor approximations

**What to build:** Offer the existing local evidence estimators and applicable accelerated variants for adaptive source models with explicit approximation semantics.

**Blocked by:** 14 Recover sources with matrix-free PCG

**Status:** ready-for-agent
**State:** resolved

- [x] Exercise Overlap, block and evidence-floor paths with the selected physical prior, boundary weights and source scaling.
- [x] Compare contributions and final scores with independent local calculations and dense evidence on small grids. Report approximation errors at named budgets.
- [x] Test moving geometry and brightness, tile boundaries, warm versus cold evaluations and score gradients. Reject unsupported inputs without switching priors.

## Comments

Claimed by Codex on `t3/implement-issue-17` from integration `bcac5eb`.

Implemented in `bc85a1f` and `02ac16fa71ca0243ce81a1dc98205908ccbdbe38`.
[CPU regressions](../../../tests/test_local_source_evidence.py) through
`515e31912001dea9baec058316c8322568294dd9` include integration `31e73fd`.
[Overlap](../../../TinyLensGpu/ObservationModel/LensImage/_overlap_logdet.py)
uses scaled principal precisions and MixCDF coordinates for the halo.
[Block evidence](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py)
retains native rays, diagonal PSF precision and block jitter. The
[floor](../../../TinyLensGpu/ObservationModel/LensImage/_evidence_floor.py)
remains restricted to source-only second-order SLQ. Its coarse and residual
certificates use a lower bound on the scaled precision from the physical
extent, minimum transverse spacing, endpoint anchors and brightness range.
Survivors use the same proposal-dependent SLQ as ordinary evaluation.

The [shared observation](../../../tests/test_dense_source_evidence.py)
uses a masked 6×6 detector with 2×2 integration, shear (0.13, 0.03),
3×3 brightness projection, asinh rho 2.3 and strength 3.7. Float64
MixCDF metric PCG used rtol 1e-11. Signed errors below are operator
minus dense log evidence for the specified model and budget.

| Source and weighting | Estimator and budget | Score | Error |
| --- | --- | ---: | ---: |
| 4×4 second derivative, derivative weighting | Overlap tile 1 | -96.812452 | +1.363940 |
| Same | Block width 3, block PCG | -96.746937 | +1.429455 |
| 4×4 zero order, derivative weighting | Block width 3, GMG | -33.059354 | +0.445642 |
| 11×11 zero order, node weighting | Colored tile 1, stride 8, radius 2 | -56.889582 | -18.898409 |
| Same source settings, fixed mass, unmasked 24×24 tiled observation | Same budget, compact assembly | -668.267454 | -3.012223 |
| 4×4 second derivative, derivative weighting | SLQ seed 42, all 16 colors, 16 steps, permissive floor | -98.176392 | -5.54e-13 |

Independent NumPy window and block calculations agreed within 1e-7 and
1e-8 respectively. Second-order scaled block prior and curvature log
determinants were 83.520898 and 85.768197, each checked to 1e-9. Partial
blocks retain their principal diagonal contributions. A single window on
a fixed cubic Hermite grid matched dense scores within 1e-8 across a batch
of changing brightness strengths. First-order warm and cold scores agreed
within 1e-8 after shear and rho changes. Maximum absolute gradient errors
against centered differences (step 1e-5) were 9.19e-9 for Overlap tile 1
and 9.42e-9 for block width 2. Both reject floor requests.

The permissive floor took 19 iterations and preserved the score gradient
within 1e-8. Floors 10000 and -30 pruned before and after the solve,
respectively, with zero gradients. Float32 mixed-batch surviving scores
agreed with unpruned SLQ within 0.002. Small tiles can have large bias.
These errors are specific to these observations. CUDA was unavailable.

All 10 local cases passed across the initial seven-case run and focused
reruns (`-k colored`, `-k mixed_float32`, `-k ragged`). Eight existing
regressions passed. Reproduce from the repository root with

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
cd tests
pytest -q -s --tb=short --disable-warnings test_local_source_evidence.py
pytest -q -s --tb=short --disable-warnings \
  test_overlap_evidence.py::test_single_overlap_window_scores_the_complete_small_source \
  test_overlap_evidence.py::test_overlap_score_uses_exact_partial_windows_on_the_block_solution \
  test_pixelized_interpolation_evidence.py::test_ordinary_evidence_uses_native_data_and_prior_tile_determinants \
  test_evidence_floor.py::test_coarse_low_mixed_dynamic_mass_outer_grad_and_recon_grad \
  test_dynamic_preconditioning.py::test_ragged_principal_blocks
```
