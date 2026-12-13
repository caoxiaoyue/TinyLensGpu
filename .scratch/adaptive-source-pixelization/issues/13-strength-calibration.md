# 13: Calibrate regularization strength priors and anchors

**What to build:** Provide defensible strength ranges and relative boundary penalties for each geometry and order, with a reproducible historical option.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** resolved

- [x] Measure interior and anchor contributions across resolutions, extents and representative sources, including zero and second order without a reference multiplier.
- [x] Compare fitted strengths, boundary hits and correlations with mass slope under candidate ranges and check fixed-strength and stage-transfer scenarios.
- [x] Document selected ranges and anchor conventions, preserve explicit user choices and verify that the selected settings reproduce the recorded calibration.
- [x] Retain model configurations and numerical evidence for the adopted calibration without changing the global model defaults yet.

## Comments

Claimed by `t3/implement-ticket-13` at integration base `46a8ef6`.

Implementation `c551411adc7422544c437d004a9d11269aa59f22` adds opt-in
`strength_prior="calibrated"` to PixelizedSourceModel. The historical
prior remains the default. Explicit ParamU priors and fixed values survive
construction. See the [decision and limitations](../../../docs/validation/source-strength-calibration.md),
[experiment](../experiments/strength.py), [measurements](../experiments/strength.csv)
and [regression tests](../../../tests/test_strength_calibration.py).

On CPU, all 96 fixed-grid EPL calibration rows reproduced. Two historical
metric zero-order optima hit the upper strength limit. No adopted limit
clipped the wide optimum, and the largest absolute dense score error was
7.11e−10. The run checks natural-log median transfer and fixed strengths
and compares profile scores for 0.1×, 1× and 10× boundary precision.
Retain unit anchors. Eight slope estimates reached a grid endpoint.
This small rho-zero scan does not qualify mass recovery or GPU execution.

Verification from the repository root passed 202 tests. Generate the CSV
with `--write` and omit it for the independent rerun against the record.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python .scratch/adaptive-source-pixelization/experiments/strength.py
cd tests
pytest -q --tb=short test_strength_calibration.py test_pixelized_source_model.py \
  test_stage_posterior.py test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit \
  test_dense_source_evidence.py test_uniform_source_prior.py
```
