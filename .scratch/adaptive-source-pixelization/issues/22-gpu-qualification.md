# 22: Measure GPU cost, scaling and numerical stability

**What to build:** Give users reproducible performance and precision measurements for choosing grids, solvers and evidence estimators.

**Blocked by:** 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** resolved

- [x] Record GPU and software configuration, inputs, precision, seeds and budgets. Separate compilation from warmed, synchronized steady-state timings.
- [x] Measure memory and throughput over grid and batch sizes, including geometry refresh, projection, iterative convergence and dynamic determinant costs.
- [x] Compare dense and operator accuracy where feasible, quantify high-strength stability and check large-grid memory scaling.
- [x] Publish reproduction commands, summaries and justified numerical tolerances. Keep timing assertions in the benchmark suite.

## Comments

Claimed by `t3/implement-adaptive-pixelization-22` at integration base `f274ce8`.

Released unfinished after implementing the [benchmark](../../../benchmarks/adaptive_source_resources.py)
and [sweep](../../../benchmarks/adaptive_source_sweep.sh) in `cc74875`.
The [validation report](../../../docs/validation/adaptive-source-resources.md)
records reproduction commands, tolerances, CUDA checks and
[20 CPU configurations](../../../docs/validation/adaptive-source-cpu.jsonl).
In the activated tinylens_gpu environment,
`taskset -c 0-7 benchmarks/adaptive_source_sweep.sh cpu` completed with all
38 trials valid. From benchmarks, `pytest -q test_adaptive_source_resources.py`
passed all five tests. The GPU guard rejected a forced CPU backend.

CUDA driver initialization returned 3 even with individual device UUIDs.
No GPU measurements were obtained. Remaining work on a working CUDA host
is to run `CUDA_VISIBLE_DEVICES=0 benchmarks/adaptive_source_sweep.sh gpu`,
retain the rows, review device memory peaks, convergence, precision and
stage timings against these controls, and publish the GPU findings before
resolving. No driver, device or system configuration was changed.

Resumed by `t3/qualify-gpu-pixelization` from integration tip `9b088cf`.

Resolved on `t3/qualify-gpu-pixelization`. Implementation `f45ecb0`
preserves fixed SLQ probe layout under batched GPU JIT. Regression
`28cfb55` compares public scores with eager evaluation. Evidence commit
`898c70c` includes the [report](../../../docs/validation/adaptive-source-resources.md),
[initial rows](../../../docs/validation/adaptive-source-gpu-before.jsonl)
and [corrected rows](../../../docs/validation/adaptive-source-gpu.jsonl).

In tinylens_gpu with preallocation disabled, the synchronized JAX JIT
matrix product returned 512 on the RTX 3090. From the repository root,
`CUDA_VISIBLE_DEVICES=GPU-6decf90f-efc9-95e1-752c-73a9dd583f9a benchmarks/adaptive_source_sweep.sh gpu`
ran before and after the fix. After SIGTERM at 14 complete corrected rows,
the remaining six commands ran in order on the same device. All 20 corrected
configurations matched CPU inputs and PCG counts, all 38 trials converged
with valid scores and all 92 stage records had ten synchronized samples.
The high-strength full-probe float32 absolute score error was 0.00054.
The low-budget estimates missed the 0.01 target. Large-grid measurements
qualify resources and convergence only.

From `benchmarks/`, `pytest -q test_adaptive_source_resources.py`
passed 5 tests. From `tests/`, `pytest -q --tb=short test_dynamic_slq.py`
passed 17 GPU cases on the corrected library. The extended
`pytest -q test_dynamic_slq.py::test_accelerated_prior_and_budget_error`
failed both cases on GPU at `9b088cf` and passed both on GPU and CPU
with the fix. Integration at `9b088cf` was already merged.
