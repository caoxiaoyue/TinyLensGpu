# 09: Recover a source with calibrated physical node areas

**What to build:** Extend zeroth-order reconstruction to nonuniform samples using sparse compact KDE area estimates and positive area-normalized intensity penalties.

**Blocked by:** [07 Reproduce dense fits with bounded local mapping](07-sparse-mapping.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 18, 19, 20

- [ ] Measure known integrals and recovery over resolution, boundaries, density contrasts and duplicate nodes. Retain reproducible estimator and normalization comparisons.
- [ ] Dilation by κ scales areas by κ². Verify constant energy, prior action, mass gradients and determinant invariance against the spec.

## Comments

Claimed on `t3/sparse-kde-area-prior` at integration tip `3f263cf`.
