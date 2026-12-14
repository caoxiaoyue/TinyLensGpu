# 16: Compare spatial block Jacobi with Jacobi

**What to build:** Allow a source-only solve to use spatial blocks and report convergence as node density and lens parameters vary.

**Blocked by:** [15 Run both first-order priors through PCG](15-operator-priors.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 25, 39

- [ ] Show both preconditioners reach the same physical solution and gradients at matched tolerance, including across regrouping.
- [ ] Measure iterations, memory and synchronized cost on paired configurations. Record limitations for ill-conditioned cases.

## Comments

Claimed on `t3/pixelization-preconditioning` from integration `03f620b`.
