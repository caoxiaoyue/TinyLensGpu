# 16: Score dynamic source priors with SLQ

**What to build:** Evaluate both prior and posterior log determinants for mass-dependent source models using SLQ and its applicable accelerated variants.

**Blocked by:** 14 Recover sources with matrix-free PCG

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare individual determinant terms and combined evidence with dense values at recorded probe seeds, budgets and precision settings.
- [ ] Exercise moving geometry, both weightings and changes to luminosity strength. Reuse static prior information only while its dependencies remain fixed.
- [ ] Verify fixed-probe score gradients and quantify estimator error as the budget changes without dense production factorizations.

## Comments

Claimed by `t3/implement-slq-pixelization` from integration tip `490ec1c`.
