# 16: End-to-end MGE example and Nautilus sampling

**What to build:** Run the existing MGE demonstration from model assembly through a complete Nautilus fit and inspectable science products without requiring global x64.

**Blocked by:** 09: Ordered source projection for dense fits; 13: Compensated host sampling and proposal rejection

**Status:** ready-for-agent
**State:** resolved

- [x] Update the maintained example in place, using explicit FP32 inputs and automatic eligible selection. Confirm the new solver actually runs, with compensated host scoring.
- [x] Complete at least one real Nautilus sampling run. Record configuration, inputs, seed, versions, proposal count, corrections and failures, distinguishing numerical rejection from other invalid proposals.
- [x] Check posterior outputs, component reconstruction, residuals, exported results and plots; verify representative saved scores by replay. Keep example assembly regressions independent of core tests.

## Comments

- Claimed on main after 8c2753a; use isolated example data/output and a separate GPU process.
- RTX 5080, JAX 0.7.1, Nautilus 1.0.6. CPU sim_data.py (42); GPU TINYLENS_NLIVE=80 TINYLENS_NEFF=200 python fit_joint.py (40719), then python check_fit.py. See docs/validation/joint-nautilus.txt. 8,832 calls, 8,827 returned, no solver or other invalids; 675 free and 6,874 face corrections. Top-eight replay error ≤5.70e-5. Checked eight-panel plot and numerical products (structured residual along upper arc, not a claim of perfect recovery). 14 selected example export/plot tests passed.
