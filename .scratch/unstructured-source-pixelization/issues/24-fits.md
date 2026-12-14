# 24: Export native FITS and inspect coverage

**What to build:** Export native coordinates, intensities and areas with units and reconstruction metadata. Expose coverage and capacity diagnostics separately from rendering.

**Blocked by:** [08 Preserve gradients and diagnose inadequate coverage](08-coverage.md), [23 Inspect native nodes and continuous source maps](23-queries.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 32, 35, 36

- [ ] Round-trip SOURCE_NODES, optional IMAGE_ANCHORS and SOURCE_IMAGE with SOURCE_VALID. Reproduce queries and preserve invalid locations.
- [ ] Report scalar counts, neighbor use and area statistics. Generate density, area, support, neighbor and coverage maps on demand without routine likelihood overhead.

## Comments

Claimed on `t3/fits-interpolation-diagnostics` from integration tip `8aa5366`.
