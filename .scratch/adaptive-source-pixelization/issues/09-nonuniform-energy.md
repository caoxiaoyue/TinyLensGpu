# 09: Integrate all supported priors on MixCDF grids

**What to build:** Evaluate physical brightness, gradient and curvature penalties on the actual non-uniform axes while supporting pixel-unit comparisons on identical nodes.

**Blocked by:** 04 Verify all uniform-grid prior combinations, 06 Reconstruct on a dynamic MixCDF source grid

**Status:** ready-for-agent
**State:** open

- [ ] Verify interval slopes, differences of adjacent slopes divided by control widths, transverse integration and endpoint widths against independent non-uniform examples.
- [ ] Check linear and quadratic fields, axis exchange, reflected grids, area normalization and the uniform limit for both weighting choices.
- [ ] Compare dense and matrix-free actions, geometry derivatives, physical scale invariance and independent anchor contributions across orders.
- [ ] Show that changing physical spacings at fixed node values leaves pixel-unit differences unchanged when luminosity weights are fixed.
