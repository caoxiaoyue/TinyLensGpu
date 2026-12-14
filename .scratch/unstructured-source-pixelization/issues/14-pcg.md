# 14: Reconstruct large sources with implicit PCG

**What to build:** Deliver matrix-free source-only reconstruction and derivatives with a zeroth-order prior and Jacobi preconditioning through the operator reconstruction interface.

**Blocked by:** [08 Preserve gradients and diagnose inadequate coverage](08-coverage.md), [09 Recover a source with calibrated physical node areas](09-areas.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 16, 25, 30, 32

- [ ] Reach 1e-5 FP64 relative source agreement with Cholesky on well-conditioned problems. Report true residuals and iterations on moving and fixed grids.
- [ ] Verify implicit gradients and forward and adjoint failure behavior. Demonstrate absence of global pairwise, mapping, prior and curvature matrices.

## Comments

Claimed on `t3/pcg-source-pixelization` at integration tip `8aa5366`.
