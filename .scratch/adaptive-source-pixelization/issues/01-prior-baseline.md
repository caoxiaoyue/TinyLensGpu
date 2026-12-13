# 01: Unify source prior actions and preserve historical fits

**What to build:** Give dense and matrix-free users one definition of the existing pixel-unit prior. Establish a reproducible baseline before introducing new choices.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

- [x] Compare all three orders against independent unit-index difference sums with the historical symmetric anchors, including corners.
- [x] Verify dense products, matrix-free actions and quadratic energies agree for uniform strength and node weighting with both brightness envelopes.
- [x] Reproduce a historical reconstruction, penalty and evidence with fixed inputs and recorded tolerances. Keep existing defaults and physical amplitude semantics unchanged.

## Comments

- Claimed by `t3/implement-ticket-01` from integration baseline `eddd504`.
- Implemented in `837ca12fe27152e95e8ed2fe8e3f4a919e8de2c2`. [Independent difference sums](../../../tests/test_regularization.py) cover 2×2 and 5×5 grids, all orders, uniform and both node envelopes, matrix products, factor norms, quadratic forms, reflection and positive definiteness.
- [Historical replay](../../../tests/test_congruence_adaptive_regularization.py) uses the fixed SIE fixture at `eddd504`, seed 123, 16×16 image, 4×4 uniform source, fixed box, cubic Hermite, nsub=2, second order, asinh node weighting, rho=1.5 and log strength 5.5. CPU float64 reference energy including strength before the Gaussian half factor was 511.20264461413143. Exact Cholesky log evidence was 131.64145384394033 and PCG block log evidence was 134.81381990219325. The test records the physical source vector and allows relative error 1e-7 plus absolute error 1e-8 for source values to accommodate iterative and reduction errors.
- Verified on CPU in `tinylens_gpu` with 118 passing tests. Run from the repository root in Bash.

```bash
source ~/anaconda3/bin/activate
conda activate tinylens_gpu
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD"
cd tests
pytest -q test_regularization.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit \
  test_gmg_preconditioner.py::{test_unified_stencils_and_precomputed_reg_data_match_direct_and_autodiff,test_extreme_rho_float32_stencils_and_grad_do_not_overflow,test_reg_stencils_1d_factor_and_dense_2d_consistency_including_n1} \
  test_evidence_floor.py::{test_operator_deduplicates_curvature_operator_and_reuses_uniform_reg,test_reg_matvec_matches_matvec_free_across_orders_and_adaptation}
```
