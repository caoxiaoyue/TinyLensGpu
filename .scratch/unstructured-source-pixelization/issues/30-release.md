# 30: Select defaults and qualify the integrated release

**What to build:** Select defaults from convergence, scientific recovery and resource evidence. Publish the supported API, calibrated settings, limitations and migration guidance.

**Blocked by:** [26 Qualify end-to-end gradient accuracy](26-gradients.md), [27 Qualify GPU memory and runtime](27-gpu.md), [28 Measure source reconstruction quality](28-source-recovery.md), [29 Measure lens mass bias and optimizer reliability](29-mass-recovery.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 2, 23, 31, 37, 38, 39

- [ ] Record decisions on placement, support, area, damping, prior, weighting, strength, preconditioning, probes and capacities. Expose only a qualified first-order default. Report unresolved failures if neither candidate qualifies.
- [ ] Rerun the agreed numerical, scientific and GPU gates with shipped defaults. Verify old and new core, example and benchmark suites in separate processes in an isolated copy without disposable experiments.

## Comments

Claimed on `t3/release-source-pixelization` from integration `1ba12bb9`.
