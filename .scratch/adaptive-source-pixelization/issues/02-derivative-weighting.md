# 02: Apply geometric-mean derivative weighting in pixel units

**What to build:** Let users of uniform source grids choose derivative or node weighting for pixel-unit regularization at every order.

**Blocked by:** 01 Unify source prior actions and preserve historical fits

**Status:** ready-for-agent
**State:** resolved

- [x] With node strengths equal to squared amplitude factors, weight each squared difference by the geometric mean of all participating strengths, including all three curvature nodes.
- [x] Apply the same rule to endpoint values and endpoint differences at both ends of each axis. Verify reflection symmetry and corner counts.
- [x] Test constant brightness with spatially varying strength, zero-order equivalence and reduction to the unweighted prior at zero strength.
- [x] Check both envelopes, physical and scaled coordinates, and strength derivatives against independent calculations. Preserve the node-weighted replay.

## Comments

Claimed by `t3/adaptive-source-pixelization-02` from integration commit `405c3aa`.

Implemented in `036eefdaa3bbf4e749a7a71676c8c06cbf96962b`. Choose
`adaptive_reg_weighting="derivative"` on `FiniteDifferenceRegularization`.
The default remains `"node"` for historical replay. [Row strengths](../../../TinyLensGpu/utils/inversion/_derivative_weighting.py)
are independent of geometric spacing and area.

[Independent pixel sums and gradient checks](../../../tests/test_derivative_weighting.py)
cover 2×2 and 5×5 reflections, constant brightness, endpoint and corner
counts, all three orders, both envelopes, physical and scaled coordinates,
factors, blocks, bands and exact normalization. Luminosity strength derivatives
use a right difference at zero and a central difference at rho 2 with step
1e-5. Both [historical node-weighted fits](../../../tests/test_congruence_adaptive_regularization.py)
passed with ticket 01 tolerances unchanged.

Verified 140 tests passed on CPU in 141.45 seconds, including 22 new cases.
Run from the repository root in Bash.

```bash
source ~/anaconda3/bin/activate
conda activate tinylens_gpu
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD"
cd tests
pytest -q test_derivative_weighting.py test_regularization.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit \
  test_gmg_preconditioner.py::{test_unified_stencils_and_precomputed_reg_data_match_direct_and_autodiff,test_extreme_rho_float32_stencils_and_grad_do_not_overflow,test_reg_stencils_1d_factor_and_dense_2d_consistency_including_n1} \
  test_evidence_floor.py::{test_operator_deduplicates_curvature_operator_and_reuses_uniform_reg,test_reg_matvec_matches_matvec_free_across_orders_and_adaptation}
```

After merging integration tip `6539168`, `pytest -q test_derivative_weighting.py test_uniform_metric_energy.py` in the same environment passed all 38 cases.
