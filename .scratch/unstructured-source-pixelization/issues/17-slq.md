# 17: Optimize a lens with matrix-free evidence

**What to build:** Expose a JIT-compatible scalar operator likelihood with differentiable prior and curvature SLQ log determinants, fixed probes, seed, count and depth.

**Blocked by:** [15 Run both first-order priors through PCG](15-operator-priors.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 28, 29, 30, 32

- [ ] Compare scores, differences and gradients to exact dense results across probe budgets. Separate fixed-probe AD checks from approximation error. Share compatible probes.
- [ ] Check repeated calls, compiled reuse and evidence-only failure with valid source retention. Exercise first-order mass and log-strength gradients.

## Comments

Claimed on `t3/implement-slq-pixelization-1` from integration `03f620b`.
