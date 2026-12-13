# 05: Unify fixed and dynamic uniform source geometry

**What to build:** Give modelers consistent physical axes and source coordinates for uniform grids while preserving existing mapping and observation behavior.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

- [x] Recover the existing physical axes, extents, orientation, node ordering and image predictions for fixed and dynamic boxes.
- [x] Verify that fixed physical nodes stay stationary as trial rays move, and dynamic boxes retain their mass derivatives.
- [x] Exercise bilinear and cubic Hermite mappings, distinguish seed, support and detector masks, and check JIT and batched results against single evaluations.
- [x] Keep current defaults and explicit fixed-box behavior reproducible.

## Comments

Claimed by `t3/implement-ticket-05` from integration base `eddd504`.

Implemented in `555b424`. [UniformSourceGrid](../../../TinyLensGpu/utils/lensing/mapping.py)
provides physical axes, x-fastest coordinates and interpolation for both backends.
[InversionResult.source_grid](../../../TinyLensGpu/ObservationModel/LensImage/inversion_result.py)
uses the returned box without changing the result tuple. Implicit dense mapping
now infers its extent from seed rays, matching inversion. Explicit boxes and
interpolation defaults are unchanged.

[Geometry regressions](../../../tests/test_uniform_source_geometry.py) cover
distinct masks, both interpolations, affine brightness and its derivative,
and dense and operator predictions under JIT and vmap. For a unit half-width
seed patch and positive trial shear, the upper y node has derivative one on
the dynamic square and zero on the fixed grid. Images change in both cases.

CPU verification from the repository root at `555b424` passed 90 tests
with 10 slow cases deselected. After merging integration tip `405c3aa`
in `98f7372`, the final command passed all 8 geometry tests.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q -m "not slow" test_uniform_source_geometry.py test_pixelized_source_interpolation.py test_pixelized_source_support_mask.py test_dynamic_source_bbox_autodiff.py test_operator_source_interpolation.py test_pixelized_source_utils.py test_pixelized_source_model.py --tb=short
pytest -q test_uniform_source_geometry.py --tb=short
```
