# 24: Switch the scientific defaults and migrate callers

**What to build:** Make first-order metric energy and derivative weighting the consistent defaults after qualification, preserving the explicit historical model.

**Blocked by:** 20 Use physical source coordinates in potential correction, 21 Preserve source model choices across stages and exports, 22 Measure GPU cost, scaling and numerical stability, 23 Measure slope recovery and resolution drift in paired simulations

**Status:** ready-for-agent
**State:** resolved

- [x] Verify omitted settings select the new defaults consistently in public models, examples and pipelines. Keep uniform sampling, disabled luminosity weighting, asinh, bilinear interpolation and library image integration defaults.
- [x] Review each in-scope example and pipeline, pin historical reproduction settings and document intentional migrations. Preserve explicit order, fixed-box and strength choices.
- [x] Replay the old uniform pixel-unit second-order node-weighted configuration with its original observing and boundary conventions.
- [x] Check fresh and previously recorded configurations across backends and downstream stages without caller-specific fallbacks.

## Comments

Claimed by t3/ticket-24-adaptive-pixelization at integration f9ff2de.

Implementation `6ea8924a0dc39875f74c9ddf35518f9bd7dd702b` on
`t3/ticket-24-adaptive-pixelization`. Integration `f9ff2de` was already an
ancestor at merge. See the [caller audit and replay recipe](../../../docs/validation/source-default-migration.md)
and [strength calibration](../../../docs/validation/source-strength-calibration.md).

Verified the public constructor, all six generated prior ranges, both
backends' fresh records and replay, rejection of intact but incomplete
records, stage caches, survey diagnostics, matched comparisons and correction
handoff. The operator builds the requested diagnostic blocks from the active
precision when the solver omitted them. Historical regression parameters and
float64 tolerances are unchanged. The fixed SIE regression reproduced the
ticket 01 energy and both backend-specific log scores. For the separate
float32 4×4 replay tests, CUDA round trips showed maximum absolute pixel
differences up to 1.61e-6 and score differences up to 1.53e-5 on scores of
magnitude 70–80. Allow 2e-6 absolute in unit-scale pixels and 2e-6 relative
in score for these comparisons.

Run from the repository root. Each line runs in its own process. Commands
overlap and counts describe individual runs. In the 150-case CPU run the
fixed-scale control initially compared against the new derivative helper.
After pinning its node reference it passed in both the 28- and 27-case
reruns. All other failed checks passed on rerun after the migration.
The 100-case export and plotting run includes the twelve survey plots
that previously had no reduced chi-square. The workflow memory check
requires CUDA. The coupled37 fixture now loads independently of the absent
scientific example package. No large scientific workflow or full suite
was run.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=''
(cd tests && python -c 'import TinyLensGpu; print(TinyLensGpu.__file__)')
(cd tests && pytest -q --tb=short \
  test_strength_calibration.py \
  test_pixelized_source_model.py \
  test_uniform_source_prior.py \
  test_pixelized_replay.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit)  # 88 passed
(cd tests && pytest -q --tb=short \
  test_derivative_weighting.py \
  test_regularization.py \
  test_pixelized_source_precision.py \
  test_potential_correction_dense.py \
  test_potential_correction_adaptive.py)  # 149 passed initially, remaining case passed below
(cd tests && pytest -q --tb=short \
  test_pixelized_replay.py \
  test_pixelized_source_interpolation.py \
  test_potential_correction_dense.py::test_fixed_adaptive_source_scale_enters_dense_operator_penalty_and_evidence \
  test_uniform_source_geometry.py)  # 28 passed
(cd tests && pytest -q --tb=short \
  test_pixelized_inversion.py::test_fixed_grid_reuses_finite_difference_regularization \
  test_pixelized_inversion.py::test_fixed_adaptive_rho_caches_weighted_regularization \
  test_pixelized_operator.py::test_operator_diagnostics_effective_dof_matches_block_reference \
  test_pixelized_operator.py::test_operator_diagnostics_joint_effective_dof_unsupported \
  test_overlap_evidence.py::test_single_overlap_window_scores_the_complete_small_source \
  test_slq_evidence.py::test_slq_default_probe_budgets_and_explicit_overrides \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit)  # 21 passed
(cd tests && pytest -q --tb=short \
  test_potential_correction_dense.py \
  test_potential_correction_iterative.py::test_dense_iteration_matches_independent_nonlinear_objective_and_local_evidence \
  test_potential_correction_lbfgs.py::test_dense_fixed_strengths_qualify_against_complete_gn_reference \
  test_potential_correction_operator.py::test_operator_fit_matches_full_coupled_dense_solution_at_fixed_strengths)  # 27 passed
(cd tests && pytest -q --tb=short \
  test_uniform_source_prior.py::test_metric_diagnostics_match_with_and_without_solver_blocks \
  test_adapt_image.py::test_masked_adapt_image_matches_independent_inversion \
  test_adapt_image.py::test_projection_resolution_is_a_static_node_count)  # 4 passed
(cd examples/tests && pytest -q --tb=short \
  test_source_compatibility.py::test_example_tinylens_imports_resolve \
  test_source_record.py::test_resume_requires_matching_source_settings \
  test_dense_shared_support.py)  # 10 passed
(cd examples/tests && pytest -q --tb=short \
  test_euclid_adapt_image_stages.py \
  test_source_record.py \
  test_pixelized_stage_cache_slq.py)  # 27 passed
(cd examples/tests && pytest -q --tb=short \
  test_source_compatibility.py \
  test_pipeline_source_export.py \
  test_sampling_config.py)  # 100 passed
(cd examples/tests && pytest -q --tb=short \
  test_param_subhalo_search.py \
  test_euclid_dr1_minimal.py)  # 6 passed
(cd benchmarks && pytest -q --tb=short \
  test_adaptive_source_resources.py)  # 5 passed
unset JAX_PLATFORMS
export CUDA_VISIBLE_DEVICES=2
(cd tests && pytest -q --tb=short \
  test_pixelized_replay.py)  # 7 passed
export CUDA_VISIBLE_DEVICES=1
(cd benchmarks && pytest -q --tb=short \
  test_pixelized_operator_dispatch.py)  # 2 passed
(cd benchmarks && pytest -q --tb=short \
  test_potential_correction_workflow.py::test_isolated_workflow_reports_synchronized_phases_and_preparation_peak)  # 1 passed
```
