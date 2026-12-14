# 10: Fit with integrated MLS gradient energy

**What to build:** Run dense reconstructions with area-weighted physical MLS gradients and a weak normalized zeroth-order term, including its determinant contribution.

**Blocked by:** [09 Recover a source with calibrated physical node areas](09-areas.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 18, 19, 20

- [ ] Measure analytic field convergence, spurious low modes and damping sensitivity for disconnected and coincident nodes.
- [ ] Check sparse prior action against explicit precision to 1e-9 and energy dilation to 1e-8 in FP64. Record evidence and derivative checks.

## Comments

Claimed on `t3/implement-mls-energy` from integration tip `1044ca7`.
