# 15: Support GMG and block preconditioning for moving priors

**What to build:** Keep iterative reconstruction stable when physical spacing or projected brightness changes during inference.

**Blocked by:** 14 Recover sources with matrix-free PCG

**Status:** ready-for-agent
**State:** open

- [ ] Verify GMG coarse actions and block approximations against small reference systems for non-uniform axes and changing strengths.
- [ ] Compare converged physical solutions with dense and basic PCG results, including high-strength float32 cases and a float64 reference.
- [ ] Record iterations and convergence after mass and weight changes. Verify numerical stabilization leaves the model precision unchanged.
