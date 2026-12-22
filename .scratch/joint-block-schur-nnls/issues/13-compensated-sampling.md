# 13: Compensated host sampling and proposal rejection

**What to build:** Preserve small likelihood differences in compatible CPU sampling adapters and reject failed proposals reliably.

**Blocked by:** 10: Automatic selection and backwards compatibility; 11: JIT and batched joint fits

**Status:** ready-for-agent
**State:** open

- [ ] Keep mixed-precision JAX likelihoods FP32 while retaining the score and correction separately for default host FP64 combination. Add position terms exactly once.
- [ ] Check cancellation-sensitive scalar and batched values against independent high-precision sums through the likelihood builder and host adapter without global x64.
- [ ] An invalid solve maps to negative infinity only for that proposal at the sampling boundary; diagnostics remain available. Verify unaffected existing precision and sampler routes.
