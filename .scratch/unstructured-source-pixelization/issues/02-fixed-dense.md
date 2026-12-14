# 02: Reconstruct a fixed scattered source with Cholesky

**What to build:** Fit a small image through the public dense model with supplied fixed nodes, normalized zeroth-order Wendland interpolation and an area-normalized zeroth-order prior. Use a small full-node reference search until sparse lookup lands.

**Blocked by:** [01 Preserve non-square source results](01-results.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 1, 14, 20, 24, 33

- [x] Expose immutable configuration, total node count and fixed grid inputs. Reject ambiguous counts and incompatible grid settings while keeping square constructors valid.
- [x] A controlled equal-area fixture reproduces constants and nonnegative inputs. Compare native areas, source, PSF-blurred image, objective and exact evidence to an independent explicit system.
- [x] Keep this early path explicitly scoped to the supported configuration. Do not silently substitute it for later first-order defaults.

## Comments

Claimed on `t3/implement-fixed-dense-pixelization` at integration tip `130f9fe`.

Implementation `451df8d08ace80cc6f5fd85ad981e4a665bd4952` supports small,
source-only, fixed Cholesky fits. Supply `source_grid_type="unstructured"`,
`n_nodes`, `unstructured_config=UnstructuredConfig(mls_order=0)` and
`regularization_type="zero-order"` on the source, plus
`fixed_source_grid=UnstructuredGrid(nodes, areas)` on the dense model.
First-order defaults require later tickets and are rejected here.

[Maintained tests and explicit system](../../../tests/test_unstructured_dense.py)
generate a 4×4 ramp, varying noise, one masked pixel, asymmetric PSF, shear
(0.1, 0.05), nsub=2, three nodes and strength 2.5. A NumPy loop traces each
subray and integrates normalized Wendland weights. SciPy direct convolution,
fit selection, whitening, a diagonal area prior, a general solve and two
log determinants supply an independent FP64 reference. Both equal and unequal
areas have mean 0.36 and interpolation radius 1.8. CPU maximum absolute
differences across both fixtures were 5.14e-16 or less for coefficients,
4.45e-16 for the image, 4.45e-15 for the objective and 8.89e-16 for log evidence
(upper bounds rounded up). Reproduce with `fit(UnstructuredGrid(NODES, areas)).evaluate_with_diagnostics()`
and `explicit_system(areas)` in the test module under `jax.experimental.enable_x64()`.
The objective adds diagnostic chi-square and source regularization energy.
The tests also exercise constant reproduction, nonnegative basis weights,
invalid configurations and changing shear under JIT.

The reference uses full-node support search with radius
`bandwidth_scale * sqrt(mean area)`. Without supplied areas, the provisional
inverse KDE uses the centered RMS radius divided by sqrt(N) times
`reg_bandwidth_scale`. A unit-circumradius equilateral triangle yields
3π/7 per node and matches the independent fit. Adaptive support, sparse
capacities and general area calibration remain with later tickets.

From this checkout without `workspace/`, run each suite separately.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_dense.py test_unstructured_result.py test_pixelized_inversion.py::test_diagnostics_match_evaluate_and_report_unrequested_none test_pixelized_inversion.py::test_diagnostics_adaptive_regularization_scale test_dynamic_mixcdf.py::test_mixcdf_keeps_six_field_inversion_and_four_bound_unpacking test_pixelized_replay.py
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_dense.py test_unstructured_result.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_pixelized_source_model.py test_pixelized_replay.py test_dynamic_mixcdf.py test_pixelized_inversion.py::test_fixed_source_bbox_keeps_evidence_and_reconstruction_on_that_grid test_pixelized_inversion.py::test_design_matrix_shape_matches_unmasked_pixels_and_source_grid
```

At the implementation commit, all 68 CPU checks and all 50 CUDA checks
(RTX 3090) passed. The broader square regression run launched before the
diagnostic shape change passed all 54 cases, including uniform, MixCDF
and replay. The final CPU run above rechecked square diagnostics and replay.
`git merge integration/unstructured-source-pixelization` reported already
up to date at `130f9fe`.
