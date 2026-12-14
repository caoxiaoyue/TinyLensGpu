# 05: Reconstruct with automatic magnification-based placement

**What to build:** Let users fit a dynamic grid by specifying a total node budget without a reference image, pilot lens or assumed source center. Generate deterministic uniform image-plane CVT anchors once.

**Blocked by:** [04 Fit a moving source grid from supplied anchors](04-dynamic.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 1, 3, 7, 8

- [ ] Changing noise, an unused brightness reference or nsub alone preserves anchors. Check eligible area sampling and projected density on a known lens.
- [ ] Exercise irregular seed masks, exclusions and PSF halo rendering without allocating automatic anchors to halo-only pixels.

## Comments

Claimed on `t3/magnification-pixelization` at integration tip `883b810`.
