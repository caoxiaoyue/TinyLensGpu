# 01: Preserve non-square source results

**What to build:** Allow InversionResult consumers to read flat coefficients and explicit scattered coordinates without inferring square axes. Preserve existing result construction.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 2, 33

- [ ] A synthetic result with a non-square count retains ordered coordinates and coefficients. Mismatched lengths fail clearly.
- [ ] Uniform and MixCDF evaluation, grid access and replay retain their existing shapes and values.

## Comments

Claimed on `t3/implement-source-pixelization-results` from integration tip `59f656f`.
