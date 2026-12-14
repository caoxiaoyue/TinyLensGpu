# 04: Fit a moving source grid from supplied anchors

**What to build:** Run dense inversion and differentiate the public likelihood while supplied image-plane anchors follow the trial lens. Freeze the projected coordinates for a controlled replay.

**Blocked by:** [02 Reconstruct a fixed scattered source with Cholesky](02-fixed-dense.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 9, 10, 11, 12, 29

- [ ] Check SIS positions and mass derivatives against analytic or converged references. Frozen nodes stay fixed while rays move.
- [ ] Coincident nodes keep their order and count. Reject conflicting geometry inputs. Parameter-only changes reuse the compiled likelihood.

## Comments

Claimed on `t3/dynamic-source-pixelization` at integration tip `f92b332`.
