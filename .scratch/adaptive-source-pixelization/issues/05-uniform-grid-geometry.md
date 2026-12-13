# 05: Unify fixed and dynamic uniform source geometry

**What to build:** Give modelers consistent physical axes and source coordinates for uniform grids while preserving existing mapping and observation behavior.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** open

- [ ] Recover the existing physical axes, extents, orientation, node ordering and image predictions for fixed and dynamic boxes.
- [ ] Verify that fixed physical nodes stay stationary as trial rays move, and dynamic boxes retain their mass derivatives.
- [ ] Exercise bilinear and cubic Hermite mappings, distinguish seed, support and detector masks, and check JIT and batched results against single evaluations.
- [ ] Keep current defaults and explicit fixed-box behavior reproducible.
