# 23: Measure slope recovery and resolution drift in paired simulations

**What to build:** Determine how the selected model affects mass inference and source recovery, distinguishing sampling error, prior effects and forward-model mismatch.

**Blocked by:** 13 Calibrate regularization strength priors and anchors, 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** claimed

- [ ] Retain regenerable inputs, fixed noise identifiers, noiseless controls and a separate replication set. Cover compact and extended sources, offsets, true slopes, noise levels and foreground treatment.
- [ ] Compare both grids, energy conventions, all orders, both weightings and projection resolutions with the final normalization and anchor rules. Record the comparison matrix and any coverage limits.
- [ ] Exercise bilinear interpolation at four subpixels per axis, finer integration, cubic Hermite, source refinement and matched versus truncated support.
- [ ] Refit nuisance parameters consistently. Record starts, constraints, prior clipping, failures and precision checks. Quantify signed slope bias, RMSE, paired drift, uncertainty, peak and aperture recovery, dark leakage and residuals.
- [ ] Publish reproducible results and limitations. Distinguish profile peaks from posterior calibration and resolution stability from truth recovery.

## Comments

Claimed by `t3/implement-adaptive-pixelization-23` at integration base `f274ce8`.
