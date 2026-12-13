# 17: Support Overlap, block and evidence-floor approximations

**What to build:** Offer the existing local evidence estimators and applicable accelerated variants for adaptive source models with explicit approximation semantics.

**Blocked by:** 14 Recover sources with matrix-free PCG

**Status:** ready-for-agent
**State:** claimed

- [ ] Exercise Overlap, block and evidence-floor paths with the selected physical prior, boundary weights and source scaling.
- [ ] Compare contributions and final scores with independent local calculations and dense evidence on small grids. Report approximation errors at named budgets.
- [ ] Test moving geometry and brightness, tile boundaries, warm versus cold evaluations and score gradients. Reject unsupported inputs without switching priors.

## Comments

Claimed by Codex on `t3/implement-issue-17` from integration `bcac5eb`.
