# 23: Inspect native nodes and continuous source maps

**What to build:** Query and rasterize InversionResult for all three grid families using native interpolation. Display raster, node and overlay views.

**Blocked by:** [03 Recover local slopes with linear MLS](03-linear-mls.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 2, 33, 34, 35

- [ ] Check coordinate orientation, arbitrary points, validity and agreement with native predictions. Preserve square-grid behavior and distinguish unsupported samples from zero.
- [ ] Demonstrate transparent invalid regions, node overlays and caustics with a non-square node count.

## Comments

Claimed on `t3/implement-pixelization-queries` from integration tip `6c1d3dd`.
