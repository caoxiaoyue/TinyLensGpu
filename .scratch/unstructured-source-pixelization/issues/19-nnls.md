# 19: Constrain dense source coefficients

**What to build:** Allow fixed-node dense fits to enforce nonnegative amplitudes with NNLS and report the unconstrained-curvature evidence approximation.

**Blocked by:** [03 Recover local slopes with linear MLS](03-linear-mls.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 14, 27

- [ ] Compare feasibility, optimality and objective with an independent small constrained solution. Show the difference between nonnegative nodes and rendered intensities at both MLS orders.
- [ ] Check stable active-set derivatives and invalid gradient reporting when stability fails.

## Comments

Claimed on `t3/nnls-source-pixelization` from integration tip `6c1d3dd`.
