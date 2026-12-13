# 04: Verify all uniform-grid prior combinations

**What to build:** Allow modelers to vary geometry, order and luminosity weighting independently on a uniform grid with a consistent physical energy.

**Blocked by:** 02 Apply geometric-mean derivative weighting in pixel units, 03 Integrate source-scale normalized energy on uniform grids

**Status:** ready-for-agent
**State:** resolved

- [x] Exercise pixel-unit and metric energy, node and derivative weighting, and all three orders through the public source regularization interface.
- [x] Compare quadratic forms and operator products with direct sums. Verify symmetry, positive definiteness with anchors and the expected interior null modes.
- [x] Test zero and high strengths, both envelopes, scale and extent gradients, and single application of the global strength.
- [x] Reject invalid selections explicitly and retain the historical combination without changing defaults.

## Comments

- Claimed by `t3/source-regularization-interface` at integration tip `b7f4db3`.
- Implemented in `4f7945d7392e8462502885912a42590da2661bfe`. [PixelizedSourceModel.regularization](../../../TinyLensGpu/PhysicalModel/LensImage/Pixelized/Light/pixelized_source.py) binds the [uniform source precision](../../../TinyLensGpu/utils/inversion/metric_energy.py) with global strength included. Dense and operator image fits reject unsupported choices until their integration tickets. Historical defaults remain pixel units, second order and node weighting.
- [Independent NumPy sums](../../../tests/test_uniform_source_prior.py) check the interior, anchors, matrix and action on a 4 × 4 grid with extent 4 × 2.5 for metric energy. Tests cover all 12 combinations with rho 0 and 12, both envelopes, reflection, null modes, symmetry and Cholesky. JIT gradients at rho 2 match central differences in projected brightness, rho and box bounds (step 1e-5, relative tolerance 2e-7). At global strength 1e4 the energy and log-strength derivative both equal 1e4 times the unit-strength energy.
- CPU verification from the repository root passed 113 tests including both [historical fits](../../../tests/test_congruence_adaptive_regularization.py). After adding reflection, sampled global strength and infinite-rho rejection checks, the second command passed 76 tests including all 57 new cases. Integration tip `b7f4db3` was already merged.

```bash
source ~/anaconda3/bin/activate
conda activate tinylens_gpu
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD"
cd tests
pytest -q test_uniform_source_prior.py test_uniform_metric_energy.py \
  test_derivative_weighting.py test_pixelized_source_model.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit
pytest -q test_uniform_source_prior.py test_pixelized_source_model.py
```
