# 11: Support dense positivity and joint semi-linear inversion

**What to build:** Recover non-negative sources and jointly fit foreground light under the new priors with the dense backend.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare dense NNLS with independent constrained solutions, including active zero components and physical amplitude recovery.
- [ ] Verify joint unconstrained and constrained predictions, residuals, prior blocks and scores using unit-amplitude lens-light bases and the separate lens-light penalty.
- [ ] Show that source scaling never rescales foreground amplitudes and source-only behavior is recovered when foreground bases are absent.

## Comments

Claimed by `t3/ticket-11-source-pixelization` at integration base `6fbb3b8`.
