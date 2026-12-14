# Adaptive source release verification

The [migration guide](../guides/adaptive-source.md) gives the public API
and [runnable example](../../examples/pix_src_demo/mixcdf.py). The
[specification](../../.scratch/adaptive-source-pixelization/spec.md) defines
the acceptance phases. The checks below supplement the measurements retained
with the [implementation tickets](../../.scratch/adaptive-source-pixelization/issues/).

## Evidence by phase

| Phase | Inputs, checks and limits |
| --- | --- |
| Design | [Grid geometry](../adr/0004-use-separable-mixture-cdf-source-pixelization.md), [metric energy](../adr/0005-normalize-source-regularization-energy-by-source-scale.md) and [weighting](../adr/0006-weight-source-derivative-energies-by-geometric-mean-luminosity-priors.md) explain the choices. The [prototype slope comparisons](../../.scratch/adaptive-source-pixelization/README.md#historical-evidence-and-limits) used Hermite interpolation and different curvature normalization and anchors. Those historical summaries have no release acceptance role. |
| Prior and geometry | [Unit-index baseline](../../.scratch/adaptive-source-pixelization/issues/01-prior-baseline.md), [independent physical differences](../../tests/test_nonuniform_energy.py), [dynamic and frozen maps](../../tests/test_dynamic_mixcdf.py) and [calibration](source-strength-calibration.md) cover scaling, anchors, projection, empty seeds and prior clipping. |
| Dense | [Physical and scaled systems](../../tests/test_dense_source_evidence.py) and [score derivatives](../../tests/test_dense_source_gradients.py) check direct solves, joint fits, non-negativity and gradients on small problems. |
| Operator | [Matrix-free solves](../../tests/test_matrix_free_source.py), [preconditioning](../../.scratch/adaptive-source-pixelization/issues/15-dynamic-preconditioning.md), [SLQ](../../.scratch/adaptive-source-pixelization/issues/16-dynamic-slq.md), [local evidence](../../.scratch/adaptive-source-pixelization/issues/17-local-evidence.md), [positive joint fits](../../.scratch/adaptive-source-pixelization/issues/18-operator-joint-positive.md) and [inference](../../.scratch/adaptive-source-pixelization/issues/19-operator-inference.md) record estimator budgets, gradient checks and failure handling. |
| Integration | [Potential correction](../../.scratch/adaptive-source-pixelization/issues/20-potential-correction.md), [stage provenance](../../.scratch/adaptive-source-pixelization/issues/21-pipeline-provenance.md), [caller audit](source-default-migration.md) and [replay](../guides/pixelized-replay.md) cover handoff, invalidation and explicit historical reconstruction. |
| Qualification | [RTX 3090 and CPU measurements](adaptive-source-resources.md) include synchronized timings, compilation, memory and approximation errors. [Paired EPL fits](source-recovery.md) include truth, noise identifiers, controls, replication, foreground treatment and reproduction commands. |

The qualification reports retain their own revisions and configurations.
For example, the float32 8² MixCDF trial at λ=3.7 had log evidence error
+2.36655 at four probes and eight steps despite small source error. In the
three-scene EPL replication, full and truncated support had identical mean
resolution drift (−0.0089) but different 12² slope RMSE (0.0442 and 0.1075).
Check estimator budgets and source support independently. The studies do
not establish posterior coverage or unbiased recovery on real lenses.

## Isolated checks

Archive the example implementation on top of integration `0ab3997`.
Run from the repository root in Bash. Each pytest invocation has a separate
process. Select an idle RTX 3090 for each run. The original runs used
devices 0, 1, 2 and 3 for the two main core groups, benchmarks and examples,
respectively. Device 2 also ran the standalone example and focused checks.
The adaptive resource smoke tests launch CPU subprocesses by design.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
root=$(mktemp -d)
git archive 159e282 | tar -xC "$root"
cd "$root"
test ! -e workspace
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
export CUDA_VISIBLE_DEVICES=2
check_import() {
    python -c 'import TinyLensGpu,os,jax; print(TinyLensGpu.__file__,jax.devices()); assert TinyLensGpu.__file__.startswith(os.environ["PYTHONPATH"]+"/") and jax.default_backend()=="gpu"'
}
check_import && python -m examples.pix_src_demo.mixcdf
export CUDA_VISIBLE_DEVICES=0
(cd tests && check_import && pytest -q --tb=short \
  test_{dynamic_mixcdf,nonuniform_energy,uniform_metric_energy,uniform_source_geometry,uniform_source_prior,derivative_weighting,strength_calibration,pixelized_source_model,pixelized_source_precision,pixelized_replay}.py)
export CUDA_VISIBLE_DEVICES=1
(cd tests && check_import && pytest -q --tb=short \
  test_{dense_source_evidence,dense_source_gradients,matrix_free_source,potential_correction_adaptive}.py)
export CUDA_VISIBLE_DEVICES=2
(cd tests && check_import && pytest -q --tb=short \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit \
  test_dynamic_slq.py::test_accelerated_prior_and_budget_error \
  test_local_source_evidence.py::test_overlap_moving_windows \
  test_local_source_evidence.py::test_ragged_block_score)
export CUDA_VISIBLE_DEVICES=3
(cd examples/tests && check_import && pytest -q --tb=short \
  test_{mixcdf_example,dense_shared_support,source_record,source_compatibility,pipeline_source_export,pixelized_stage_cache_slq,euclid_adapt_image_stages,pixelized_support,pre_subtracted_adapt_image,sampling_config}.py)
export CUDA_VISIBLE_DEVICES=2
(cd benchmarks && check_import && pytest -q --tb=short \
  test_{adaptive_source_resources,pixelized_operator_dispatch}.py)
```

The two main core groups passed 187/189 and 180/181 respectively.
The first group failed the fixed-grid operator scale and zero-rho projection
comparisons. The second failed the compact-source precision check. A
focused rerun also exposed the same scale roundoff on the dense backend.
All seven historical and operator checks and all seven benchmarks passed.

The standalone 16² SIS example returned log evidence 1034.781 and physical
x intervals from 0.01568 to 0.36435 arcsec. All five variations in the
guide returned valid diagnostics, including the frozen trial at 0.62 arcsec.
These are smoke checks at fixed trial values. The release run uses selected
regressions and relies on the linked studies for the full injection and
resource sweeps.

## CUDA precision follow-up

In a focused rerun on the first archive the compact-source comparison at λ = exp(1.2)
showed a maximum absolute error of 0.04502 across the image, energy,
determinants and score. The maximum error divided by (1 + absolute
float64 reference) was 6.20e−4. Running that case with
`JAX_DEFAULT_MATMUL_PRECISION=highest` passed. Applying this precision
only to the Gram matrix and right-hand side fixed the values but left
normalized Jacobian error at 0.00256. Batched differentiation also
uses matrix contractions. The dense model now requests full input
precision locally during evaluation and normal-equation preparation,
including the cached path. This can cost GPU throughput. The operator
budgets and global JAX configuration are unchanged.

On the corrected archive, the normalized errors across both strengths
(exp(1.2) and 100000) were at most 2.21e−6 for values and 3.61e−6 for
Jacobians in the focused run. Both pass the original 5e−6 mixed tolerance.
Separate fixed-grid comparisons differed by one float32 ulp in the
projected scale on rerun, and the zero-rho design matrix differed by
1.67e−16 in float64. The comparisons allow four float32 epsilons relative
for the scale and 1e−13 absolute and relative for the float64 matrix,
coordinates and solution to accommodate GPU reduction and solve roundoff.
The zero-rho scale still has to equal one exactly.

Repeat in a fresh directory with the same environment and `check_import`
function, starting from the repository root.

```bash
root=$(mktemp -d)
git archive 7e92894 | tar -xC "$root"
cd "$root"
test ! -e workspace
export PYTHONPATH="$PWD"
check_import && python -m examples.pix_src_demo.mixcdf
(cd tests && check_import && pytest -qs --tb=short \
  test_dense_source_gradients.py::test_compact_source_precision \
  test_dynamic_mixcdf.py::test_fixed_mixcdf_projects_brightness_at_trial_mass \
  test_dynamic_mixcdf.py::test_projection_preserves_mixcdf_imaging_and_zero_strength \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit)
(cd tests && check_import && pytest -q --tb=short test_dense_source_evidence.py test_pixelized_replay.py)
(cd examples/tests && check_import && pytest -q --tb=short test_mixcdf_example.py)
(cd benchmarks && check_import && pytest -q --tb=short test_{adaptive_source_resources,pixelized_operator_dispatch}.py)
```


The corrected archive passed all six focused cases, 114 dense and replay
cases, the example smoke test and all seven benchmark checks. Counts
overlap across revisions. The corrected CLI gave 1034.782 with the same
printed spacing range. The five guide variations again returned valid
fits. Moving the trial radius changed dynamic coordinates and preserved
frozen coordinates exactly. The follow-up targeted the changed paths.
It did not repeat the complete first selection.

## Example import follow-up

The example support import check detected an eager pyplot import through
the critical-line utility when loading provenance helpers. Contour extraction
now imports pyplot locally. From the repository root with the same setup,
check both the isolated import and actual contour extraction.

```bash
root=$(mktemp -d)
git archive a471fe8 | tar -xC "$root"
cd "$root"
test ! -e workspace
export PYTHONPATH="$PWD"
(cd tests && check_import && pytest -q --tb=short test_critical_line.py)
(cd examples/tests && check_import && pytest -q --tb=short test_pixelized_support.py test_mixcdf_example.py)
```

The original example group passed 156/157 with only the import failure.
This archive passed the critical-line case and all 16 example checks.
Plotting emitted deprecation and noninteractive-backend warnings across
the runs. All four failures in the initial 541-case selection passed on
focused reruns after the fixes.

## Post-ticket 25 review

The isolated rerun used `git archive ac9d62f` (SHA-256
`932151ae157e194e2b59a0c52c51850f37caa958fa63134e79dbe36dc5720ccb`)
and the selection and device assignments under **Isolated checks** above.
The summary, pytest logs and exit statuses agreed. All 541 cases passed
on that integration revision, comprising 189 and 181 core cases, 157
examples, seven focused cases and seven benchmarks. The CLI exited zero
with log evidence 1034.782 and x spacing 0.01568–0.36435 arcsec. The
example process reported 15 plotting warnings.

### Review fixes in `15b5bb3`

- A concentrated reference on a 7×7 detector with a 5×5 seed region,
  12×12 nodes, pixel regularization and bandwidth multiplier 1e-6
  yielded finite float32 scores even with repeated nodes. Both backends
  now reject invalid axes in compiled scoring and host diagnostics.
  Dynamic and fixed maps share the finite, strictly increasing endpoint
  checks. Dense and operator priors share the unit-strength binding.
- Posterior transfer checks the destination strength name as well as
  the recorded name. A metadata-free `lambda_m1` cannot become
  `log_lambda_reg` through either a fixed or Gaussian transfer.
- The dense Stage M, joint Stage B and split M1/M2 callers rebuild the
  current likelihood and compare the stored objective, including its
  fingerprint. Coverage includes prior, subpixel and mask changes.
  The three dense lens-subtraction pipelines and the matching operator
  split workflow share the 30×30 first-order source factory.
- The no-lens-light scan, posteriors and model arrays link to validated
  [replay records](../guides/pixelized-replay.md#finding-the-record-in-example-outputs).
  Simple dense and operator fits also save the diagnostic record.
- Second-order SLQ provenance follows the solver's precision bands.
  The 8×8 metric case uses paired probing in float32 and cyclic reduction
  in float64, including promotion by ray geometry. The historical
  pixel-unit node-weighted path retains the QR fallback.

No scientific defaults changed. The working-tree CPU runs passed 101
core checks (`test_dynamic_mixcdf.py`, `test_pixelized_replay.py`,
`test_matrix_free_source.py`, `test_stage_posterior.py`), 28 example checks
(dense shared support, source records and SLQ stage cache) and 18 selected
export and plotting checks during development. The RTX 3090 run passed
all ten cases in `test_euclid_mock_no_lens_light.py` and
`test_dense_shared_support.py`. The M0–M3 mock uses controlled posterior
points with real inversions and both interpolation modes.

The following targeted checks cover the committed implementation. Use
the activated environment and thread limits above.

```bash
root=$(mktemp -d)
git archive 15b5bb3 | tar -xC "$root"
cd "$root"
test ! -e workspace
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
(cd tests && JAX_PLATFORMS=cpu pytest -q --tb=short \
  test_dynamic_mixcdf.py test_pixelized_replay.py \
  -k 'unrepresentable or fixed_mixcdf_requires or renamed or fresh_uniform_fit or one_offset_seed')
(cd examples/tests && JAX_PLATFORMS=cpu pytest -q --tb=short \
  test_source_record.py test_dense_shared_support.py test_pipeline_source_export.py \
  -k 'second_order_slq or resume_requires or slacs_stage_transition or no_lens_light_reconstruction or dense_simple_script_artifacts')
(cd tests && CUDA_VISIBLE_DEVICES=0 pytest -q --tb=short test_dynamic_mixcdf.py -k unrepresentable)
```

The archive passed all seven CPU core cases and all eight CPU example
cases, with five plotting deprecation warnings. Both compiled invalid-grid
cases also passed on RTX 3090 device 0. The full 541-case run predates
the review fixes. This follow-up did not repeat the full selection or the
scientific qualification studies.

## Final integration verification

After review, the isolated `50b5898` archive (SHA-256
`77ad82de0bb9134a23988c7eff7cb267d4a41aec3c3e74c518c51a3e59d07ec8`)
passed **549 of 550 selected cases**. To reproduce this run, use the
[isolated checks](#isolated-checks) block with `50b5898` in place of
`159e282`. Continue from the same archive root in a separate pytest process
for the additional two examples.

```bash
export CUDA_VISIBLE_DEVICES=2
(cd examples/tests && check_import && pytest -q --tb=short test_euclid_mock_no_lens_light.py)
```

| Selection | Passed | Plotting warnings |
| --- | ---: | ---: |
| Prior, geometry and replay | 191/192 | 0 |
| Dense, operator and potential correction | 181/181 | 0 |
| Focused historical and operator cases | 7/7 | 0 |
| Benchmarks | 7/7 | 0 |
| Main example group | 161/161 | 15 |
| Separate no-lens-light mock | 2/2 | 5 |

The standalone SIS example returned log evidence 1034.782 and x spacing
0.01568–0.36435 arcsec. The sole failure was
`test_transferred_strength_keeps_its_prior_and_fixed_log_value`. Its
hand-built posterior lacked the source metadata required for strength
transfer. Revision `a7e3a74` changed only the
[calibration fixture](../../tests/test_strength_calibration.py) to construct
the posterior from a matching pixelized likelihood. The assertions and
production code were unchanged.

From the repository root with the same activated environment, thread
limits and `check_import` function, reproduce the targeted follow-up in a
fresh archive.

```bash
root=$(mktemp -d)
git archive a7e3a74 | tar -xC "$root"
cd "$root"
test ! -e workspace
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
(cd tests && JAX_PLATFORMS=cpu pytest -q --tb=short \
  test_strength_calibration.py test_stage_posterior.py test_pixelized_replay.py)
(cd tests && check_import && pytest -v --tb=short \
  test_strength_calibration.py test_stage_posterior.py test_pixelized_replay.py)
```

All 27 targeted cases passed on CPU and all 27 passed on RTX 3090,
including the corrected transfer case. These runs overlap the earlier
selection. The 550-case selection and scientific qualification sweeps
were not repeated at `a7e3a74`.
