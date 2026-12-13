# 21: Preserve source model choices across stages and exports

**What to build:** Allow a staged fit to transfer, diagnose and reproduce its source model, geometry and strength conventions across backends.

**Blocked by:** 13 Calibrate regularization strength priors and anchors, 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** claimed

- [ ] Round-trip physical axes or reproducible reference geometry, update mode, grid settings, reference provenance, masks, projection, interpolation and integration settings.
- [ ] Record order, geometry, weighting, envelope, strengths, calibrated ranges, solver and evidence settings with the result.
- [ ] Verify stage transfer and cache invalidation when settings change. Prevent silently reinterpreting prior strengths or legacy records with missing metadata.
- [ ] Replay an explicit historical fit and a new adaptive fit from their recorded configurations.

## Comments

Claimed by `t3/adaptive-pixelization-diagnostics` at integration commit `f274ce8`.
