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
