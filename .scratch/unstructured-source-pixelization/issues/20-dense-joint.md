# 20: Recover foreground light and a scattered source together

**What to build:** Solve the dense joint system with unit-amplitude foreground bases, separate positive foreground precision and full coupling.

**Blocked by:** [04 Fit a moving source grid from supplied anchors](04-dynamic.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 26, 29

- [ ] Recover source and lens amplitudes and compare model, cross terms, exact joint evidence and gradients against an explicit small system.
- [ ] Reject invalid bases and precision. Verify source masks leave foreground light intact and source-only results unchanged.

## Comments

Claimed on `t3/dense-joint-cholesky` at integration tip `883b810`.
