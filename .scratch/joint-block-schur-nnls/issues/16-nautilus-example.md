# 16: End-to-end MGE example and Nautilus sampling

**What to build:** Run the existing MGE demonstration from model assembly through a complete Nautilus fit and inspectable science products without requiring global x64.

**Blocked by:** 09: Ordered source projection for dense fits; 13: Compensated host sampling and proposal rejection

**Status:** ready-for-agent
**State:** open

- [ ] Update the maintained example in place, using explicit FP32 inputs and automatic eligible selection. Confirm the new solver actually runs, with compensated host scoring.
- [ ] Complete at least one real Nautilus sampling run. Record configuration, inputs, seed, versions, proposal count, corrections and failures, distinguishing numerical rejection from other invalid proposals.
- [ ] Check posterior outputs, component reconstruction, residuals, exported results and plots; verify representative saved scores by replay. Keep example assembly regressions independent of core tests.
