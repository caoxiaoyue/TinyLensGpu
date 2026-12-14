# 03: Recover local slopes with linear MLS

**What to build:** Let a dense fit opt into first-order compact Wendland MLS and compare it to normalized order zero on the same fixed grid.

**Blocked by:** [02 Reconstruct a fixed scattered source with Cholesky](02-fixed-dense.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 13, 14, 15

- [ ] Measure slope recovery on analytic fields and show finite behavior near collinearity with dimensionless slope-only stabilization. Meet 1e-10 FP64 constant and weight-sum targets.
- [ ] Demonstrate signed interpolation without clipping and distinguish insufficient coverage from a dark source.

## Comments

Claimed on `t3/implement-linear-mls` at integration tip `f92b332`.
