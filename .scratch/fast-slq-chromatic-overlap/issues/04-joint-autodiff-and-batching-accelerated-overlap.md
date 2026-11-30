# 04: Support joint semi-linear inversion, autodiff, and batched chunking on accelerated Overlap

**What to build:** A modeler running accelerated `evidence_logdet="overlap"` can fit joint semi-linear inversion models, differentiate moving-mass and adaptive-regularization objectives cleanly with `jax.grad` and `vmap(jax.grad)`, and evaluate batched sampler calls through recalibrated default chunking.

**Blocked by:** [03 — Accelerate source-only Overlap evidence with ChromaticOverlap](03-accelerate-source-only-overlap-evidence.md)

**Status:** ready-for-agent
**State:** claimed

**Spec:** [Parent specification](../spec.md)

- [ ] Joint semi-linear inversion under accelerated `evidence_logdet="overlap"` enforces unit-amplitude lens-light bases and positive `lens_light_regularization` per established ADRs, preserves Exact QR Schur over the physical source–lens-light cross curvature block, and matches dense small-grid joint references within `1e-10`.
- [ ] Continuous moving-mass scans verify $C^1$ smoothness (`max_d2_kink` without truncation discontinuities), and Float64 `jax.grad` / `vmap(jax.grad)` agree with central finite differences across moving mass, dynamic `adaptive_reg_rho` and `log_lambda_reg`, and joint models in both `compact_gemm` and `masked_gemm` paths.
- [ ] Primary linear solve failures and auxiliary evidence failures (including forced `compact_k` overflow) remain cleanly isolated and produce invalid-gradient signals when evidence computation fails.
- [ ] Automatic `default_vectorized_chunk_size` for `"overlap"` is recalibrated above `1` after removing the sequential window scan, honoring explicit `vectorized_chunk_size` overrides and matching scalar proposals across arbitrary batch sizes including remainder batches.
- [ ] Compiled forward and reverse workspace assertions confirm bounded window-batched allocations without legacy sequential-scan (`prod == 1`) assumptions and with unit-chunk assertions updated to match the qualified automatic policy.

## Comments

- Claimed on integration/fast-slq-chromatic-overlap (assigned to implementer 04 worktree).
