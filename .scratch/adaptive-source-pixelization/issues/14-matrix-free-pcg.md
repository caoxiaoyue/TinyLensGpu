# 14: Recover sources with matrix-free PCG

**What to build:** Use the operator backend to reconstruct unconstrained physical source brightness on fixed and dynamic grids without materializing dense source matrices.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare prior and full curvature actions, diagonals and basic preconditioned solves with matched dense references across orders, grid types and weights.
- [ ] Verify residual stopping criteria, reconstructed images, penalty terms and visible non-convergence behavior for small iteration budgets.
- [ ] Demonstrate a large-grid JIT solve with bounded matrix-free storage and retain the historical path.

## Comments

Claimed by Codex on `t3/ticket-14-shared-prior` from integration commit `6fbb3b8`.
