# 06: Reconstruct on a dynamic MixCDF source grid

**What to build:** Place a fixed number of source nodes using observed arcs and the trial lens, including when luminosity-weighted regularization is disabled.

**Blocked by:** 05 Unify fixed and dynamic uniform source geometry

**Status:** ready-for-agent
**State:** claimed

- [ ] Expose the static MixCDF settings with mixing fraction 0.85, 24 kernels per axis, bandwidth multiplier 1.2, seed signal-to-noise threshold 2 and power 2. Keep them outside the sampled vector.
- [ ] Preserve each detector pixel's total seed weight under subsampling and respect distinct masks. Document and test missing references, sparse seeds and zero usable weight.
- [ ] Verify normalized marginal maps, monotone finite axes, endpoints, forward and inverse round trips, concentration near bright arcs and the uniform limit at zero mixing.
- [ ] Check both interpolations and mass derivatives through tracing, extent, density and inverse mapping under JIT with fixed array shapes.

## Comments

Claimed by `t3/implement-issue-06` from integration commit `2a49b1c`.
