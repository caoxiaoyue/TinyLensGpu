# 07: Freeze a reference MixCDF source grid

**What to build:** Allow comparisons of trial lenses on the same physical MixCDF nodes and coordinate map constructed from a reference lens.

**Blocked by:** 06 Reconstruct on a dynamic MixCDF source grid

**Status:** ready-for-agent
**State:** resolved

- [x] Match dynamic geometry at the reference lens and retain both axes and the map when trial mass changes.
- [x] Show that ray positions, predicted images and active brightness projections still respond to the trial lens.
- [x] Test mass gradients with fixed geometry, reject incomplete fixed-grid references and distinguish a fixed box from a frozen MixCDF map.

## Comments

- Claimed by `t3/implement-issue-07` from integration tip `d8cc576`.

Implemented in `6ce83ec349bd27ea5563a188dbccb2d70e07b437`. Merged integration
tip `54675b4` in `03734bd`. Both image models and SimulatorConfig accept
`fixed_source_grid=reference_result.source_grid`. The
[grid builder](../../../TinyLensGpu/ForwardSimulation/LensImage/_source_grid.py)
checks both axes against the supplied marginal maps. The original placement
image can be omitted when luminosity weighting is off. Active weighting
still requires an adaptation image.

The [MixCDF regressions](../../../tests/test_dynamic_mixcdf.py) compare a
7×7 source at 2×2 subpixel integration with shear changing from 0.137 to
0.21. Dense and operator fits retain the same physical coordinates and
off-node maps while the rays, model image and regularization scales respond.
For the dense pixel-unit second-order node prior with rho 0.5, JIT float64
log-evidence derivatives at shear 0.171 agree with centered differences
(step 1e-6, atol 2e-6, rtol 2e-5) for both interpolation families.

CPU verification from the repository root. The broader run at `03734bd`
passed 68 tests with 10 slow cases deselected. After merging integration
`ec671af` in `a78c005`, all seven fixed MixCDF cases passed again.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short test_dynamic_mixcdf.py test_uniform_source_geometry.py test_dynamic_source_bbox_autodiff.py test_pixelized_source_interpolation.py test_operator_source_interpolation.py test_pixelized_source_support_mask.py -m "not slow"
pytest -q --tb=short test_dynamic_mixcdf.py -k fixed_mixcdf
```
