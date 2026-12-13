# 09: Integrate all supported priors on MixCDF grids

**What to build:** Evaluate physical brightness, gradient and curvature penalties on the actual non-uniform axes while supporting pixel-unit comparisons on identical nodes.

**Blocked by:** 04 Verify all uniform-grid prior combinations, 06 Reconstruct on a dynamic MixCDF source grid

**Status:** ready-for-agent
**State:** resolved

- [x] Verify interval slopes, differences of adjacent slopes divided by control widths, transverse integration and endpoint widths against independent non-uniform examples.
- [x] Check linear and quadratic fields, axis exchange, reflected grids, area normalization and the uniform limit for both weighting choices.
- [x] Compare dense and matrix-free actions, geometry derivatives, physical scale invariance and independent anchor contributions across orders.
- [x] Show that changing physical spacings at fixed node values leaves pixel-unit differences unchanged when luminosity weights are fixed.

## Comments

- Claimed by `t3/implement-issue-09` from integration commit `54675b4`.
- Implementation `1adaddbf0021bd35b7f0dfe27283b393f7c53044` binds the [source precision](../../../TinyLensGpu/utils/inversion/metric_energy.py) through [PixelizedSourceModel.regularization](../../../TinyLensGpu/PhysicalModel/LensImage/Pixelized/Light/pixelized_source.py). Supply physical `source_axes=(x_axis, y_axis)`, a MixCDF `source_grid`, or its map-bearing `source_bbox`. A plain extent cannot specify a metric MixCDF prior. Pixel units ignore spacing. The image likelihood integrations remain separate tickets.
- The [non-uniform regressions](../../../tests/test_nonuniform_energy.py) compare local polynomial fits and independent boundary sums on a 4 × 4 grid spanning 6 × 2 with pow1, rho 2 and unit strength. For all orders and both weightings, dense and matrix-free actions agree and JIT energy gradients in all eight axis coordinates match central differences (float64, step 1e-5, rtol 2e-7, atol 1e-8). Checks include axis exchange, reflection, dilation by 7.3, concentrated and zero-mixing grids, corner impulses and unchanged pixel-unit actions with fixed weights.
- CPU verification passed 156 tests, including all 28 new cases. Integration tip `54675b4` was already merged.

```bash
source ~/anaconda3/bin/activate
conda activate tinylens_gpu
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD"
cd tests
pytest -q --disable-warnings --tb=short test_nonuniform_energy.py \
  test_uniform_metric_energy.py test_uniform_source_prior.py \
  test_derivative_weighting.py test_pixelized_source_model.py test_dynamic_mixcdf.py
```
