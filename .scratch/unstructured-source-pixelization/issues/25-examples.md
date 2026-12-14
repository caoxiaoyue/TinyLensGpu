# 25: Run simulated lens inference from a clean checkout

**What to build:** Deliver dense magnification and brightness examples and a simple operator workflow for mock generation, single-step inversion, L-BFGS-B, joint fitting and FITS export.

**Blocked by:** [06 Fit bright knots without losing faint arcs](06-brightness.md), [17 Optimize a lens with matrix-free evidence](17-slq.md), [21 Fit joint operator models with block-Schur coupling](21-operator-joint.md), [24 Export native FITS and inspect coverage](24-fits.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 30, 36, 37

- [ ] Run documented commands using seeded, regenerable data. Confirm JIT value and gradient improve the objective and recover known parameters from a displaced start.
- [ ] Exercise assembly and exported products in the separate example suite. Document reference choices, masks, solver limits and coverage failures.

## Comments

Claimed on `t3/verify-pixelization-examples` from integration `2ca3e6e`.
