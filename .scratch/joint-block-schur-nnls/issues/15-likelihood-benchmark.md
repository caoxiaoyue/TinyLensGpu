# 15: Matched full-likelihood performance qualification

**What to build:** Show the end-to-end cost of adding lens light using a fair source-only baseline and separate attribution of projection and solver gains.

**Blocked by:** 09: Ordered source projection for dense fits; 10: Automatic selection and backwards compatibility; 11: JIT and batched joint fits; 13: Compensated host sampling and proposal rejection

**Status:** ready-for-agent
**State:** open

- [ ] Compare pure-source, standard joint and block-Schur joint likelihoods with identical hardware, shared proposal parameters, grid, precision, projection and PSF. Warm up, synchronize and interleave runs.
- [ ] For the representative 30×30 source and 40-component double-MGE posterior workload require joint/source-only time per proposal ≤1.5× at batches 1, 4, 8 and 16; report progress toward 1.3×.
- [ ] Report proposal provenance, validity, corrections, throughput, per-proposal and tail times; distinguish projection-only, solver-only and complete likelihood timings. Do not count invalid fast results as speedups or place timing gates in core tests.
