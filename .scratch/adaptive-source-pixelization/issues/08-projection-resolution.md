# 08: Decouple brightness projection from source resolution

**What to build:** Let modelers estimate local regularization strengths at a different resolution while retaining the chosen source nodes and image integration.

**Blocked by:** 06 Reconstruct on a dynamic MixCDF source grid

**Status:** ready-for-agent
**State:** claimed

- [ ] Default projection to source resolution and verify that equal resolutions reproduce direct projection.
- [ ] Project the normalized reference on the same coordinate map and interpolate brightness in computational coordinates before either envelope is applied.
- [ ] Compare coarse and fine projections with independent calculations, checking endpoints, invalid sizes, gradients and zero-strength behavior.
- [ ] Verify that varying projection resolution alone preserves the imaging matrix, source degrees of freedom and seed distribution.

## Comments

Claimed by `t3/implement-issue-08` from integration commit `d8cc576`.
