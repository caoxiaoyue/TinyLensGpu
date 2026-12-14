# 22: Constrain source and foreground amplitudes

**What to build:** Complete dense joint NNLS and operator PNPG for source-only and joint fits with the same positivity and approximate evidence conventions.

**Blocked by:** [19 Constrain dense source coefficients](19-nnls.md), [21 Fit joint operator models with block-Schur coupling](21-operator-joint.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 14, 26, 27, 32

- [ ] Compare feasibility, optimality and recovery between backends for mixed active and free components. Preserve both interpolation orders.
- [ ] Verify implicit gradients where the active set is stable, report invalid gradients otherwise and document determinant limitations.

## Comments

Claimed on `t3/joint-positive-pixelization` at integration `2ca3e6e`.
