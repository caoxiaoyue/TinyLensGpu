# 06: Fit bright knots without losing faint arcs

**What to build:** Offer brightness, excess-SNR and custom placement with a uniform mixing component. Measure and correct the relationship between CVT weights and achieved anchor density.

**Blocked by:** [05 Reconstruct with automatic magnification-based placement](05-magnification.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 4, 5, 6, 21

- [ ] Compare equal weights, spatially varying noise, mixed and endpoint settings, and uniform fallback at zero total weight. Reject invalid weights or reference data.
- [ ] Demonstrate independent seed reference and adapt-image fallback on separated knots and faint emission. Record placement reproducibility and density error.

## Comments

Claimed on `t3/brightness-pixelization` at integration tip `f6d6f23`.
