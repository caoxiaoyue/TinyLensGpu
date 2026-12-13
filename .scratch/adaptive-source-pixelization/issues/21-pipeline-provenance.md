# 21: Preserve source model choices across stages and exports

**What to build:** Allow a staged fit to transfer, diagnose and reproduce its source model, geometry and strength conventions across backends.

**Blocked by:** 13 Calibrate regularization strength priors and anchors, 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** resolved

- [x] Round-trip physical axes or reproducible reference geometry, update mode, grid settings, reference provenance, masks, projection, interpolation and integration settings.
- [x] Record order, geometry, weighting, envelope, strengths, calibrated ranges, solver and evidence settings with the result.
- [x] Verify stage transfer and cache invalidation when settings change. Prevent silently reinterpreting prior strengths or legacy records with missing metadata.
- [x] Replay an explicit historical fit and a new adaptive fit from their recorded configurations.

## Comments

Claimed by `t3/adaptive-pixelization-diagnostics` at integration commit `f274ce8`.

Implementation `eafef4be9cc20246d7fd8b3129a2f8977b4e2b02`, merged with integration
`57b7af0` at `5c4b22b`. See the [replay guide](../../../docs/guides/pixelized-replay.md),
[core checks](../../../tests/test_pixelized_replay.py) and
[stage checks](../../../examples/tests/test_source_record.py).

CPU verification passed 45 core and 50 example checks in separate processes.
The four core replay checks passed again after merging integration. The 4×4
source fits use a 6×6 observation, separate fit, support and seed masks,
cubic Hermite interpolation and nsub=2. The fixed uniform dense pixel-unit
second-order node prior and the dynamic and fixed operator MixCDF metric
first-order derivative prior reproduced the fitted pixels and log evidence.
The example checks cover both checkpoint formats, dense-to-operator strength
transfer, producer recovery and changes to the reference, grid, projection,
weighting, geometry and prior bounds. Replay requires matching lens profiles
and precision. GPU performance and scientific qualification are separate.

From the repository root run

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd tests && pytest -q --tb=short test_pixelized_replay.py \
  test_stage_posterior.py \
  test_strength_calibration.py \
  test_pixelized_source_model.py \
  test_pixelized_inversion.py::test_diagnostics_nonfinite_reconstruction_is_invalid \
  test_pixelized_operator.py::test_operator_diagnostics_unconverged_solve_is_invalid \
  test_pixelized_operator.py::test_operator_diagnostics_position_likelihood_fields)
(cd examples/tests && pytest -q --tb=short test_source_record.py \
  test_pixelized_support.py::test_stage_persistence_both_formats \
  test_pixelized_support.py::test_adapt_image_kwargs_without_reference_bbox_still_validates_grid \
  test_source_compatibility.py::test_source_export_helper_includes_replay_record \
  test_pipeline_source_export.py::test_source_package_helper_uses_public_diagnostics \
  test_pipeline_source_export.py::test_source_package_matches_legacy_real_operator \
  test_euclid_adapt_image_stages.py::test_verified_legacy_m1_renders_reference_but_old_adaptive_stages_refit \
  test_euclid_adapt_image_stages.py::test_matching_resume_reuses_stages_and_changed_score_refits \
  test_pixelized_stage_cache_slq.py)
```
