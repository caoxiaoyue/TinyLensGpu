# 04: Verify all uniform-grid prior combinations

**What to build:** Allow modelers to vary geometry, order and luminosity weighting independently on a uniform grid with a consistent physical energy.

**Blocked by:** 02 Apply geometric-mean derivative weighting in pixel units, 03 Integrate source-scale normalized energy on uniform grids

**Status:** ready-for-agent
**State:** claimed

- [ ] Exercise pixel-unit and metric energy, node and derivative weighting, and all three orders through the public source regularization interface.
- [ ] Compare quadratic forms and operator products with direct sums. Verify symmetry, positive definiteness with anchors and the expected interior null modes.
- [ ] Test zero and high strengths, both envelopes, scale and extent gradients, and single application of the global strength.
- [ ] Reject invalid selections explicitly and retain the historical combination without changing defaults.

## Comments

- Claimed by `t3/source-regularization-interface` at integration tip `b7f4db3`.
