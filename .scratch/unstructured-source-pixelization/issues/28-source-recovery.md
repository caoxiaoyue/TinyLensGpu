# 28: Measure source reconstruction quality

**What to build:** Compare both placement modes and both prior candidates to uniform and MixCDF cubic Hermite on paired synthetic scenes with known source truth.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [25 Run simulated lens inference from a clean checkout](25-examples.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 6, 15, 18, 38

- [ ] Cover all six morphologies and the three lens families with matched PSF, masks, integration and noise. Measure residuals, source errors, peaks, total and local flux, including faint bridges.
- [ ] Report uncertainty, failures and resolution trends at matched node budget, runtime and quality. Recommend area, mixing, support and prior damping settings.

## Comments

Claimed on `t3/source-recovery-evaluation` from integration `91ffac6`.
