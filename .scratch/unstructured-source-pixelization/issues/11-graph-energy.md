# 11: Fit with weighted graph differences

**What to build:** Run the same dense scientific problem using weighted graph differences with physical spacing, area correction and weak normalized zeroth-order anchoring.

**Blocked by:** [09 Recover a source with calibrated physical node areas](09-areas.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 18, 19, 20

- [ ] Verify constant modes before damping and a proper prior after damping on disconnected samples. Measure analytic energy convergence and near-duplicate behavior.
- [ ] Check sparse action to 1e-9 and dilation to 1e-8 in FP64, including prior normalization and evidence gradients.

## Comments

Claimed on `t3/implement-graph-energy` from integration `1044ca7`.
