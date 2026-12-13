# 06: Reconstruct on a dynamic MixCDF source grid

**What to build:** Place a fixed number of source nodes using observed arcs and the trial lens, including when luminosity-weighted regularization is disabled.

**Blocked by:** 05 Unify fixed and dynamic uniform source geometry

**Status:** ready-for-agent
**State:** resolved

- [x] Expose the static MixCDF settings with mixing fraction 0.85, 24 kernels per axis, bandwidth multiplier 1.2, seed signal-to-noise threshold 2 and power 2. Keep them outside the sampled vector.
- [x] Preserve each detector pixel's total seed weight under subsampling and respect distinct masks. Document and test missing references, sparse seeds and zero usable weight.
- [x] Verify normalized marginal maps, monotone finite axes, endpoints, forward and inverse round trips, concentration near bright arcs and the uniform limit at zero mixing.
- [x] Check both interpolations and mass derivatives through tracing, extent, density and inverse mapping under JIT with fixed array shapes.

## Comments

Claimed by `t3/implement-issue-06` from integration commit `2a49b1c`.

Implemented in `b5d2cc5` and `68a4b0e`, with integration tip `b7f4db3`
merged in `27b71a5`. [MixtureCDFConfig and the marginal maps](../../../TinyLensGpu/utils/lensing/mixture_cdf.py)
use smooth seed deposition and truncated Gaussian kernels. The bandwidth
multiplier is measured in kernel intervals. Quantiles use bisection with
implicit differentiation through the normalized CDF. The uniform component
requires a mixing fraction below one.

The [shared grid builder](../../../TinyLensGpu/ForwardSimulation/LensImage/_source_grid.py)
uses native `adapt_image` and `noise_map` even at zero luminosity strength.
An empty seed mask or missing reference raises an error. Zero excess signal
uses the uniform map on the traced extent. For an isolated off-center seed,
the minimum extent accounts for floating-point precision and kernel density.
The returned bounds retain the map for source-light sampling while preserving
four-bound and six-field result unpacking.

[Dynamic geometry tests](../../../tests/test_dynamic_mixcdf.py) exercise
native seed totals at 1, 2 and 4 subpixels per axis, distinct masks,
float32 node separation, marginal round trips, and JIT reconstruction on
both backends. With a 7×7 source, 2×2 integration and one dynamic shear,
the dense image and physical x-axis derivatives match centered differences
at step 1e-5 for both interpolation families (atol 2e-6, rtol 2e-5).

CPU verification from the repository root. The broader run began during
implementation with nine MixCDF cases and passed 99 tests with 10 slow
cases deselected. At `68a4b0e` the final geometry run passed all 22 cases
(14 MixCDF and 8 uniform).

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short test_dynamic_mixcdf.py test_uniform_source_geometry.py test_pixelized_source_interpolation.py test_pixelized_source_support_mask.py test_dynamic_source_bbox_autodiff.py test_operator_source_interpolation.py test_pixelized_source_utils.py test_pixelized_source_model.py -m "not slow"
pytest -q --tb=short test_dynamic_mixcdf.py test_uniform_source_geometry.py
```
