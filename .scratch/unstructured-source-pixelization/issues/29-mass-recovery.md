# 29: Measure lens mass bias and optimizer reliability

**What to build:** Compare mass inference for the four grid configurations and both candidate priors across the approved synthetic scenes, noise levels, resolutions and initializations.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [25 Run simulated lens inference from a clean checkout](25-examples.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 23, 30, 38

- [ ] Measure EPL slope and Einstein radius bias and scatter, evidence drift, solver failures and optimizer recovery. Count stationary failed starts separately from successful fits.
- [ ] Report paired uncertainty, strength clipping over the initial prior range and sensitivity to luminosity aggregation. Retain inputs and commands to reproduce recommendations.

## Comments

Claimed on `t3/mass-recovery-study` from integration `91ffac6`.
