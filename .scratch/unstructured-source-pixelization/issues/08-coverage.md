# 08: Preserve gradients and diagnose inadequate coverage

**What to build:** Adapt compact radii continuously to local density and source scale. Explain why a trial cannot be rendered without turning holes into dark regions.

**Blocked by:** [07 Reproduce dense fits with bounded local mapping](07-sparse-mapping.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 15, 17, 32

- [ ] Sweep across support boundaries and near coincidences. Check gradients and scale invariance. Preserve faint bridges and pre-PSF mask semantics for every required subray.
- [ ] Distinguish insufficient normalization, candidate overflow and active overflow at setup and evaluation. Increasing capacity fixes storage failures without changing valid results.

## Comments

Claimed on `t3/adaptive-interpolation-supports` at integration tip `3f263cf`.
