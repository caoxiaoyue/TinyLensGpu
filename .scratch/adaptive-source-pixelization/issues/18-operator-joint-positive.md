# 18: Recover non-negative sources and foregrounds with operator solvers

**What to build:** Extend PNPG, Schur APG and supported joint operator solves to the new source grids and priors.

**Blocked by:** 11 Support dense positivity and joint semi-linear inversion, 15 Support GMG and block preconditioning for moving priors

**Status:** ready-for-agent
**State:** resolved

- [x] Compare constrained source-only and joint solutions with dense NNLS, including active constraints, physical amplitudes, residuals and objective values.
- [x] Compare unconstrained joint solves against dense Cholesky and retain the source–lens-light cross-curvature, unit-amplitude foreground bases and separate foreground penalty.
- [x] Verify block-Schur preconditioning under weak and strong regularization. Damping must leave the physical objective unchanged.
- [x] Exercise convergence diagnostics and failure reporting on fixed and dynamic grids.

## Comments

- Claimed by Codex on `t3/implement-18-pnpg-schur-apg` from integration tip `6d66448`.

Implementation `14d25119f0a42f27a6ddf157780f8aae67d37a33` enables the
[operator solvers](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py)
to use the shared proposal-dependent source precision. Jacobi remains
source-only PCG. After merging ticket 16 at `31e73fd`, joint PCG on the
dynamic fixture exposed a missing Schur correction of 6.114147 log units.
Implementation `be73ca676f9fe849ddf8e06454932237784a5082` applies the
[physical penalty rows](../../../TinyLensGpu/utils/inversion/metric_energy.py)
to the source responses for the undamped QR determinant correction.

[Regression cases](../../../tests/test_operator_joint_positive.py) use the
[shared masked observation](../../../tests/test_dense_source_evidence.py)
with a 6×6 detector, 2×2 subpixels, 4×4 MixCDF source, 3×3 projection,
first-order metric energy, rho 2.3, shear γ₁ 0.13 and two unit-flux
Gaussian foreground bases with precision 4 when fitting jointly.
Fixed grids use reference γ₁ 0.1.

- Eight float64 JIT NNLS fits at λ 3.7 use GMG with dynamic derivative
  weighting or width-2 blocks with fixed geometry and node weighting.
  PNPG ran 1000 iterations and Schur APG reported 2–3 iterations with
  tolerance 1e-8. Maximum convergence metric was 4.86e-9. Compared with
  dense NNLS, maximum absolute errors were 2.98e-6 in source brightness,
  5.94e-6 in normalized residuals and 2.22e-6 in χ² plus both penalties.
  Both solvers matched SciPy NNLS active sets exactly and objectives
  within 1e-12 relative. Dense interior-point iterates approach active
  bounds from above, so the dense objective comparison uses rtol 2e-8.
- Fixed-grid derivative-weighted joint PCG with singleton source blocks
  and rtol 1e-11 converged in 32 and 17 iterations at λ 0.001 and 10000.
  The corresponding undamped approximate Schur minimum eigenvalues were
  −5374.52 and +471.12 before jitter. Both solutions match dense Cholesky
  within atol 1e-8 for sources and 1e-9 for foregrounds, with full physical
  normal-equation residuals below 1e-7 per coefficient.
- Dynamic joint SLQ (seed 17, all 16 sublattices, 16 steps) matched dense
  scaled prior and curvature log determinants within 1e-8 absolute and
  scores within 1e-7 for PCG, PNPG and Schur APG. These small-grid checks
  do not qualify large-grid estimator errors.
- Six float32 JIT zero-budget solves across all three solvers and both
  update modes reported nonconvergence, positive residual metrics and
  zero source, foreground and image outputs.

CPU verification after merging integration tip `31e73fd` passed 19 ticket
cases and 22 related regressions. CUDA was unavailable.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short --disable-warnings -s test_operator_joint_positive.py
pytest -q --tb=short --disable-warnings -s \
  test_pixelized_operator.py::test_joint_inversion_rejects_non_unit_or_dynamic_lens_basis \
  test_pixelized_operator.py::test_joint_inversion_rejects_invalid_lens_light_regularization \
  test_pixelized_operator.py::test_operator_pnpg_joint_matches_dense_nnls_objective \
  test_pixelized_operator.py::test_operator_pnpg_joint_nonconvergence_penalizes_evidence \
  test_schur_apg_solver.py::test_operator_schur_apg_failure_contract_and_validation \
  test_schur_apg_solver.py::test_schur_apg_damped_schur_refresh_updates_lens_active_set_non_polish \
  test_overlap_evidence.py::test_joint_overlap_exact_qr_schur_uses_physical_cross_block_under_damped_preconditioner \
  test_overlap_evidence.py::test_joint_operator_default_matches_explicit_slq \
  test_dynamic_slq.py::test_tiny_score
```

Merged integration tip `e1fda82` (ticket 17) in `ed623de` and reran the
first pytest command above. All 19 cases passed. An additional float64
check repeated the dynamic joint PNPG score fixture with block_size=2
and evidence_logdet set to overlap and block in turn. Both reported valid
fits and scores and matched dense NNLS source pixels within atol 1e-5.
Operator minus dense log evidence was +1.53e-9 for Overlap and +4.31348
for block. The latter uses the approximate preconditioner determinant.
