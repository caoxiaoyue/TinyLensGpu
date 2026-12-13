# 18: Recover non-negative sources and foregrounds with operator solvers

**What to build:** Extend PNPG, Schur APG and supported joint operator solves to the new source grids and priors.

**Blocked by:** 11 Support dense positivity and joint semi-linear inversion, 15 Support GMG and block preconditioning for moving priors

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare constrained source-only and joint solutions with dense NNLS, including active constraints, physical amplitudes, residuals and objective values.
- [ ] Compare unconstrained joint solves against dense Cholesky and retain the source–lens-light cross-curvature, unit-amplitude foreground bases and separate foreground penalty.
- [ ] Verify block-Schur preconditioning under weak and strong regularization. Damping must leave the physical objective unchanged.
- [ ] Exercise convergence diagnostics and failure reporting on fixed and dynamic grids.

## Comments

- Claimed by Codex on `t3/implement-18-pnpg-schur-apg` from integration tip `6d66448`.
