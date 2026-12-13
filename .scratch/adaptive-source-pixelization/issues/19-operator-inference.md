# 19: Verify operator gradients, cache reuse and batched inference

**What to build:** Run complete operator likelihoods in repeated, differentiated and batched inference without stale geometry, priors or evidence.

**Blocked by:** 12 Qualify dense score gradients and precision, 16 Score dynamic source priors with SLQ, 17 Support Overlap, block and evidence-floor approximations, 18 Recover non-negative sources and foregrounds with operator solvers

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare full score gradients with dense references and finite differences under matched solver constraints and estimator settings. Account for active-set changes and stochastic error.
- [ ] Vary mass, reference, axes, projection size, envelope and strengths independently. Compare warm and cold results and confirm valid fixed-geometry reuse.
- [ ] Check JIT and batched inference against individual evaluations in both precisions, with and without foreground light.
- [ ] Verify all applicable solver and evidence combinations retain matrix-free execution and expose invalid or unconverged outcomes.

## Comments

Claimed on `t3/ticket-19-adaptive-pixelization` at integration tip `de84792`.
