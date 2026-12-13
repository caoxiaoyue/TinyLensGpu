# 13: Calibrate regularization strength priors and anchors

**What to build:** Provide defensible strength ranges and relative boundary penalties for each geometry and order, with a reproducible historical option.

**Blocked by:** 10 Deliver dense Cholesky reconstruction and exact evidence

**Status:** ready-for-agent
**State:** claimed

- [ ] Measure interior and anchor contributions across resolutions, extents and representative sources, including zero and second order without a reference multiplier.
- [ ] Compare fitted strengths, boundary hits and correlations with mass slope under candidate ranges and check fixed-strength and stage-transfer scenarios.
- [ ] Document selected ranges and anchor conventions, preserve explicit user choices and verify that the selected settings reproduce the recorded calibration.
- [ ] Retain model configurations and numerical evidence for the adopted calibration without changing the global model defaults yet.

## Comments

Claimed by `t3/implement-ticket-13` at integration base `46a8ef6`.
