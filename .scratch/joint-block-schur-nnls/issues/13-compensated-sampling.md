# 13: Compensated host sampling and proposal rejection

**What to build:** Preserve small likelihood differences in compatible CPU sampling adapters and reject failed proposals reliably.

**Blocked by:** 10: Automatic selection and backwards compatibility; 11: JIT and batched joint fits

**Status:** ready-for-agent
**State:** resolved

- [x] Keep mixed-precision JAX likelihoods FP32 while retaining the score and correction separately for default host FP64 combination. Add position terms exactly once.
- [x] Check cancellation-sensitive scalar and batched values against independent high-precision sums through the likelihood builder and host adapter without global x64.
- [x] An invalid solve maps to negative infinity only for that proposal at the sampling boundary; diagnostics remain available. Verify unaffected existing precision and sampler routes.

## Comments

- Claimed on main after 03c39f8.
- `cd tests && pytest -q test_joint_sampling.py test_joint_selection.py test_prior.py`: 111 passed, RTX 5080 tinylens_gpu. Exact math.fsum comparison on captured words including cancellation with −105.5; independent compilations with nsub=2 can differ in projection (observed 3.82e-6), checked separately from word summation. Invalid width isolated; traced FP32 retained.
