# 08: Decouple brightness projection from source resolution

**What to build:** Let modelers estimate local regularization strengths at a different resolution while retaining the chosen source nodes and image integration.

**Blocked by:** 06 Reconstruct on a dynamic MixCDF source grid

**Status:** ready-for-agent
**State:** resolved

- [x] Default projection to source resolution and verify that equal resolutions reproduce direct projection.
- [x] Project the normalized reference on the same coordinate map and interpolate brightness in computational coordinates before either envelope is applied.
- [x] Compare coarse and fine projections with independent calculations, checking endpoints, invalid sizes, gradients and zero-strength behavior.
- [x] Verify that varying projection resolution alone preserves the imaging matrix, source degrees of freedom and seed distribution.

## Comments

Claimed by `t3/implement-issue-08` from integration commit `d8cc576`.

Implemented in `4f69394` with integration tip `54675b4` merged in `533b032`.
[PixelizedSourceModel](../../../TinyLensGpu/PhysicalModel/LensImage/Pixelized/Light/pixelized_source.py)
accepts `adaptive_reg_projection_n`, an integer node count per side of at least
two, defaulting to the source count. The [shared projector](../../../TinyLensGpu/ObservationModel/LensImage/_pixelized_regularization.py)
reuses the fitted imaging stencil at equal resolution. Other sizes trace
the fitted subpixels on the same map, apply the existing support and
coverage rules, and bilinearly sample normalized brightness in computational
coordinates before applying either envelope.

[Independent projection checks](../../../tests/test_adapt_image.py) compare both
backends against NumPy ray sums and SciPy interpolation including the corners
of a 5×5 source with 2×2 subpixels. They cover 2, 5 and 8 projection nodes
per side, both interpolation families and both envelopes. The initial
2×2 case failed at all 25 nodes before the separate projection was wired in.
[Dynamic MixCDF checks](../../../tests/test_dynamic_mixcdf.py) compare a 4×4
projection on a 7×7 source against a direct 4×4 reconstruction and check
the JIT dense log-evidence shear gradient against a centered difference
(step 1e-5, rtol 2e-5, atol 2e-6). At zero strength the 42×49 design,
physical grid and source solution are unchanged.

CPU verification from the repository root. The broader run started at
`533b032` and passed all 145 selected tests with 14 slow cases excluded. After merging
integration commit `ec671af` in `7256b08`, all six projection tests passed
again.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short test_adapt_image.py test_dynamic_mixcdf.py test_uniform_source_prior.py test_pixelized_source_support_mask.py test_uniform_source_geometry.py test_pixelized_source_model.py -m 'not slow'
pytest -q --tb=short test_adapt_image.py test_dynamic_mixcdf.py -k projection
```
