# 21: Fit joint operator models with block-Schur coupling

**What to build:** Reproduce dense joint inference using matrix-free PCG, spatial source preconditioning and the physical Schur determinant correction.

**Blocked by:** [16 Compare spatial block Jacobi with Jacobi](16-preconditioning.md), [17 Optimize a lens with matrix-free evidence](17-slq.md), [20 Recover foreground light and a scattered source together](20-dense-joint.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 25, 26, 29

- [ ] Compare both sets of amplitudes, residuals, evidence differences and gradients against the dense joint reference.
- [ ] Verify preconditioner damping leaves the physical objective and undamped determinant correction unchanged. Exercise joint failure reporting.

## Comments

Claimed on `t3/joint-operator-pixelization` at integration `33cc6f6b`.
