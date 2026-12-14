# 22: Measure GPU cost, scaling and numerical stability

**What to build:** Give users reproducible performance and precision measurements for choosing grids, solvers and evidence estimators.

**Blocked by:** 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** claimed

- [ ] Record GPU and software configuration, inputs, precision, seeds and budgets. Separate compilation from warmed, synchronized steady-state timings.
- [ ] Measure memory and throughput over grid and batch sizes, including geometry refresh, projection, iterative convergence and dynamic determinant costs.
- [ ] Compare dense and operator accuracy where feasible, quantify high-strength stability and check large-grid memory scaling.
- [ ] Publish reproduction commands, summaries and justified numerical tolerances. Keep timing assertions in the benchmark suite.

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
