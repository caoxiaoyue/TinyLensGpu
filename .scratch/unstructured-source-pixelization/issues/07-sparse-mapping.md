# 07: Reproduce dense fits with bounded local mapping

**What to build:** Replace exhaustive production mapping with chunked spatial queries and fixed-width gather and adjoint scatter for both MLS orders. Retain exhaustive evaluation as a small reference.

**Blocked by:** [03 Recover local slopes with linear MLS](03-linear-mls.md), [04 Fit a moving source grid from supplied anchors](04-dynamic.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 13, 16, 17

- [ ] Compare mapping, fitted image and gradients to full-node calculations for moving and frozen grids. Meet 1e-10 FP64 mapping and PSF/subpixel adjoint targets.
- [ ] Verify bin crossings, duplicate nodes, capacity invariance and bounded large-input storage. Detect overflow before using truncated weights.

## Comments

Claimed on `t3/sparse-mapping-adjoint` at integration tip `883b810`.
