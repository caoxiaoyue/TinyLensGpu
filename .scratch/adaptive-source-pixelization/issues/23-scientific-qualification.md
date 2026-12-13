# 23: Measure slope recovery and resolution drift in paired simulations

**What to build:** Determine how the selected model affects mass inference and source recovery, distinguishing sampling error, prior effects and forward-model mismatch.

**Blocked by:** 13 Calibrate regularization strength priors and anchors, 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** resolved

- [x] Retain regenerable inputs, fixed noise identifiers, noiseless controls and a separate replication set. Cover compact and extended sources, offsets, true slopes, noise levels and foreground treatment.
- [x] Compare both grids, energy conventions, all orders, both weightings and projection resolutions with the final normalization and anchor rules. Record the comparison matrix and any coverage limits.
- [x] Exercise bilinear interpolation at four subpixels per axis, finer integration, cubic Hermite, source refinement and matched versus truncated support.
- [x] Refit nuisance parameters consistently. Record starts, constraints, prior clipping, failures and precision checks. Quantify signed slope bias, RMSE, paired drift, uncertainty, peak and aperture recovery, dark leakage and residuals.
- [x] Publish reproducible results and limitations. Distinguish profile peaks from posterior calibration and resolution stability from truth recovery.

## Comments

Claimed by `t3/implement-adaptive-pixelization-23` at integration base `f274ce8`.

Implementation `ae044065d9b190bb6b66c17fc411a972a46ac6e9` retains the
[scan](../experiments/qualification.py), [504 fits](../experiments/qualification.csv),
[paired reducer](../experiments/recovery_summary.py) and
[144 summaries](../experiments/recovery.csv). The
[validation report](../../../docs/validation/source-recovery.md) gives
the matrix, nuisance fits, limits, numerical checks and reproduction commands.

CPU verification passed. Ran the report's environment setup, then
`python qualification.py --write` and all four report commands. The second
scan reproduced all 504 fits, the summary diff was empty, eight dense
and one operator checks passed, and six noiseless sensitivity scans
selected the injected radius. No slope or strength bounds were hit.
From the repository root with the same environment, 16 regressions passed.

```bash
cd tests
pytest -q --tb=short test_strength_calibration.py \
  test_dense_source_evidence.py::test_dense_joint_physical_fit
```

Baseline replication slope bias was +0.0044 ± 0.0178 (SE), RMSE 0.0442,
and paired drift −0.0089. Truncation produced equal mean drift with RMSE
0.1075. The 0.04 slope spacing hid offsets up to 0.02 in the noiseless
rescan. These small signed Gaussian profile fits use three independent
noise fields per set and leave posterior calibration and GPU work open.
