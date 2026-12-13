# 12: Qualify dense score gradients and precision

**What to build:** Provide a quantified dense reference for gradient-based inference with moving grids and adaptive prior normalization.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare derivatives of the image, penalty, determinant terms and full score with finite differences in mass, log strength and luminosity strength at smooth points.
- [ ] Exercise dynamic and fixed maps, separate projection resolutions, both interpolation families and both weighting modes. Check one-sided behavior at parameter boundaries.
- [ ] Compare float32 and float64 at high strength and on compact sources. Record justified tolerances and explicit handling for invalid or non-finite evaluations.
- [ ] Check JIT and batched values and derivatives against individual dense evaluations.

## Comments

Claimed by t3/ticket-12-source-pixelization from integration commit 6fbb3b8.
