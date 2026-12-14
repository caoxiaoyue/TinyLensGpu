# 15: Run both first-order priors through PCG

**What to build:** Fit the two candidate physical priors through the same sparse source operator and compare against their dense solutions.

**Blocked by:** [12 Compare first-order priors on matched reconstructions](12-compare-priors.md), [14 Reconstruct large sources with implicit PCG](14-pcg.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 18, 19, 25

- [ ] Validate source, image, prior energy, residual and gradients for both candidates on identical inputs.
- [ ] Vary interpolation and prior radii and capacities independently. Demonstrate bounded storage and correct prior-neighborhood overflow diagnostics.

## Comments

Claimed on `t3/operator-priors` from integration `13307db`.
