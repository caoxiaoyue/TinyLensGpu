# 26: Qualify end-to-end gradient accuracy

**What to build:** Measure dense and operator likelihood gradients over the specified lens and prior parameters on matched data, geometry, active sets and probes.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [22 Constrain source and foreground amplitudes](22-joint-positive.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 11, 29, 30, 31, 32

- [ ] Meet FP64 relative error below 1e-4 against step-converged differences, FP32 median relative difference below 1% versus FP64 and direction cosine above 0.999 on informative gradients.
- [ ] Report component and norm errors, near-zero and invalid cases, support and bin crossings and coincident-node approaches. Separate SLQ bias from AD error.

## Comments

Claimed on `t3/implement-gradient-verification` from integration `0285ca5`. The approved verification interfaces are the compiled public scalar likelihood (total derivative) and evaluate() (geometry, solver validity and active sets). Matched dense scores isolate determinant approximation error.
