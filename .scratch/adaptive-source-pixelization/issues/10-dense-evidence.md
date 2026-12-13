# 10: Deliver dense Cholesky reconstruction and exact evidence

**What to build:** Fit a pixelized source through the dense probability model with every supported grid, update mode, prior family and projection resolution.

**Blocked by:** 07 Freeze a reference MixCDF source grid, 08 Decouple brightness projection from source resolution, 09 Integrate all supported priors on MixCDF grids

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare recovered physical brightness, PSF-convolved image, residuals, regularization and total score with independent small-system solutions.
- [ ] Verify the transformed design and precision in scaled coordinates against the physical solve, including both determinants and the global strength exactly once.
- [ ] Confirm trial-dependent geometry or weighting updates prior normalization correctly and fixed-grid reuse agrees with cold evaluations.
- [ ] Exercise both interpolation families and preserve the explicit historical replay.

## Comments

Claimed by `t3/ticket-10-cholesky-evidence` at integration base `5938922`.
