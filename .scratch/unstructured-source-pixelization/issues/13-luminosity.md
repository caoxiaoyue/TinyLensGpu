# 13: Control sampling and luminosity priors independently

**What to build:** Fit dense models with derivative or node weighting independently of placement. Retain reference projection controls, envelopes, explicit strength priors and rho.

**Blocked by:** [06 Fit bright knots without losing faint arcs](06-brightness.md), [12 Compare first-order priors on matched reconstructions](12-compare-priors.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 21, 22, 23

- [ ] Exercise all four placement and prior combinations with shared and separate images. At zero rho recover uniform regularization.
- [ ] Compare multi-node strength aggregation during support changes against the geometric-mean principle. Validate prior action, normalization and derivatives on both candidates.

## Comments

Claimed on `t3/luminosity-pixelization` from integration `13307db`.
