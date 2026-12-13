# 02: Apply geometric-mean derivative weighting in pixel units

**What to build:** Let users of uniform source grids choose derivative or node weighting for pixel-unit regularization at every order.

**Blocked by:** 01 Unify source prior actions and preserve historical fits

**Status:** ready-for-agent
**State:** claimed

- [ ] With node strengths equal to squared amplitude factors, weight each squared difference by the geometric mean of all participating strengths, including all three curvature nodes.
- [ ] Apply the same rule to endpoint values and endpoint differences at both ends of each axis. Verify reflection symmetry and corner counts.
- [ ] Test constant brightness with spatially varying strength, zero-order equivalence and reduction to the unweighted prior at zero strength.
- [ ] Check both envelopes, physical and scaled coordinates, and strength derivatives against independent calculations. Preserve the node-weighted replay.

## Comments

Claimed by `t3/adaptive-source-pixelization-02` from integration commit `405c3aa`.
