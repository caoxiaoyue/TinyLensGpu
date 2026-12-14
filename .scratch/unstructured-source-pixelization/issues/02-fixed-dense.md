# 02: Reconstruct a fixed scattered source with Cholesky

**What to build:** Fit a small image through the public dense model with supplied fixed nodes, normalized zeroth-order Wendland interpolation and an area-normalized zeroth-order prior. Use a small full-node reference search until sparse lookup lands.

**Blocked by:** [01 Preserve non-square source results](01-results.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 1, 14, 20, 24, 33

- [ ] Expose immutable configuration, total node count and fixed grid inputs. Reject ambiguous counts and incompatible grid settings while keeping square constructors valid.
- [ ] A controlled equal-area fixture reproduces constants and nonnegative inputs. Compare native areas, source, PSF-blurred image, objective and exact evidence to an independent explicit system.
- [ ] Keep this early path explicitly scoped to the supported configuration. Do not silently substitute it for later first-order defaults.

## Comments

Claimed on `t3/implement-fixed-dense-pixelization` at integration tip `130f9fe`.
