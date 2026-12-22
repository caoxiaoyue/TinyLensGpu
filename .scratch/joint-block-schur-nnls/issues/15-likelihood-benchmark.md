# 15: Matched full-likelihood performance qualification

**What to build:** Show the end-to-end cost of adding lens light using a fair source-only baseline and separate attribution of projection and solver gains.

**Blocked by:** 09: Ordered source projection for dense fits; 10: Automatic selection and backwards compatibility; 11: JIT and batched joint fits; 13: Compensated host sampling and proposal rejection

**Status:** ready-for-agent
**State:** resolved

- [x] Compare pure-source, standard joint and block-Schur joint likelihoods with identical hardware, shared proposal parameters, grid, precision, projection and PSF. Warm up, synchronize and interleave runs.
- [x] For the representative 30×30 source and 40-component double-MGE posterior workload require joint/source-only time per proposal ≤1.5× at batches 1, 4, 8 and 16; report progress toward 1.3×.
- [x] Report proposal provenance, validity, corrections, throughput, per-proposal and tail times; distinguish projection-only, solver-only and complete likelihood timings. Do not count invalid fast results as speedups or place timing gates in core tests.

## Comments

- Claimed on main after 8c2753a. GPU timings run separately from numerical qualification.
- `python benchmarks/joint/likelihood.py --case matched` RTX 5080, JAX 0.7.1, 256 weighted posterior draws without replacement (seed 4294 from final_matched; frozen FP32 CSV), five rounds. First run exceeded gate at batch 8 (1.50119). Split the energy FFI inputs to avoid the large design copy, preserving accumulator order. Re-run ratios 1.41333/1.46633/1.47110/1.45145. Source and joint valid throughout, no retries; standard 0 valid, not a speedup. 1.3 aspirational target not reached. See docs/validation/joint-{before-split,likelihood,projection,fused}.txt. Four public component/sampling regressions passed after split.
