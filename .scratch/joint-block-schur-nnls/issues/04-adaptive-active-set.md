# 04: Active-set prediction and adaptive work sizes

**What to build:** Reduce work on joint proposals with different numbers of zero source intensities without changing the accepted solution.

**Blocked by:** 03: Robust corrections and explicit solve failures

**Status:** ready-for-agent
**State:** open

- [ ] Use prediction only to initialize constraints; verify problems whose final zero set differs from the prediction.
- [ ] Exercise dynamic sizes, zero versus free principal blocks and safely redundant lower bounds on sparse, dense and transition cases. Retain all variables in the final audit and full determinant.
- [ ] Compare scores, reconstructions and feasibility with the reference and robust baseline. Record matched warmed-up timings by zero-set regime separately from routine correctness tests.
