# 20: Recover foreground light and a scattered source together

**What to build:** Solve the dense joint system with unit-amplitude foreground bases, separate positive foreground precision and full coupling.

**Blocked by:** [04 Fit a moving source grid from supplied anchors](04-dynamic.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 26, 29

- [x] Recover source and lens amplitudes and compare model, cross terms, exact joint evidence and gradients against an explicit small system.
- [x] Reject invalid bases and precision. Verify source masks leave foreground light intact and source-only results unchanged.

## Comments

Claimed on `t3/dense-joint-cholesky` at integration tip `883b810`.

Implementation `31276430933d88145afe921addfbab930952c040` enables the
existing full joint dense design, Cholesky solve and exact evidence for
unstructured grids. The first explicit reference test failed at the
source-only constructor guard before the change. Merge `534d0b1` includes
ticket 19 from integration `c2fc081`, retaining fixed source-only NNLS.
Follow-up `c4dae11` documents the contract and checks frozen joint replay
and both NNLS restrictions.

[Joint tests and independent system](../../../tests/test_unstructured_joint.py)
generate a 4×4 ramp with varying noise, asymmetric PSF, nsub=2, one fit
exclusion and first-row source suppression before convolution. Five
anchors follow a centered SIS at Einstein radius 0.42. The reference uses
order-zero Wendland interpolation, inverse KDE areas, zero-order strength
2.5 and two circular unit-flux Gaussians with foreground precision 0.37.
NumPy traces subrays, SciPy directly convolves all seven columns, and a
general solve and explicit determinant ratio give the joint reference.
The source mask leaves foreground columns unchanged. The tests also check
the source-only reference and reject dynamic or scaled flux and nonpositive
or nonfinite foreground precision.

At `3127643` on CPU in FP64, comparing `fit().evaluate()` with
`explicit_system(0.42)` gave maximum absolute differences below 4.2e-15
for source coefficients, 1.4e-15 for foreground amplitudes, 1.2e-15 for
the model image and 8.1e-15 for log evidence (−4.9301051974). The whitened
cross block differed by less than 1.1e-14. The compiled public likelihood
gradients for Einstein radius and log strength were −3.10917296 and
−1.22132211. Both agreed with independent central differences at 1e-5
and 5e-6 to within 4.5e-9 relative error.

From the prepared checkout without `workspace/`:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
pytest -q --tb=short test_unstructured_joint.py test_unstructured_nnls.py test_unstructured_dense.py test_unstructured_dynamic.py test_unstructured_mls.py test_unstructured_result.py test_pixelized_inversion.py::test_dense_evaluate_matches_call_and_forward_outputs
pytest -q --tb=short test_unstructured_joint.py
```

The first run passed all 87 cases at `534d0b1`. The second passed all
10 joint cases with the expanded replay check in `c4dae11`. The final
`git merge integration/unstructured-source-pixelization` reported already
up to date at `c2fc081`.
