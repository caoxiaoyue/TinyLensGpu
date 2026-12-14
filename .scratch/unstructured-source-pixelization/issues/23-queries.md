# 23: Inspect native nodes and continuous source maps

**What to build:** Query and rasterize InversionResult for all three grid families using native interpolation. Display raster, node and overlay views.

**Blocked by:** [03 Recover local slopes with linear MLS](03-linear-mls.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 2, 33, 34, 35

- [x] Check coordinate orientation, arbitrary points, validity and agreement with native predictions. Preserve square-grid behavior and distinguish unsupported samples from zero.
- [x] Demonstrate transparent invalid regions, node overlays and caustics with a non-square node count.

## Comments

Claimed on `t3/implement-pixelization-queries` from integration tip `6c1d3dd`.

Implementation `fda03ce220a8147494284bcc59418b921a9e6cbb` adds
`result.evaluate_source(x, y)` and `result.rasterize_source((rows, columns), extent=...)`.
Both return brightness and validity, with NaN for unsupported samples.
Raster extents are pixel edges in (xmin, xmax, ymin, ymax) order. Row zero
is at the bottom. Static interpolation settings survive JIT without changing
six-field result or four-bound unpacking. Scattered queries chunk the current
full-node Wendland reference.

[Query checks](../../../tests/test_source_queries.py) use a 2×2 analytic
bilinear ramp and an asymmetric 2×4 raster. A 5×5 ramp with unit noise,
delta PSF, zero shear, nsub=1 and a 4×4 uniform or MixCDF source checks
off-node cubic Hermite values against public source light for both backends.
Defaulting to bilinear failed all four comparisons before the metadata fix.
The scattered 3×3 ramp uses the same optics, three nodes of area 0.36,
bandwidth scale 2.5 and four queries per chunk. Both MLS orders match
the reconstructed detector at 1e-10 absolute tolerance in FP64, including
points beyond the node extent. A dark reconstruction separates zero from
uncovered samples.

[Plot checks](../../../tests/test_pixelized_source_plot.py) pass a result as
`source_image` to `plot_pixelized_source_results`. A 20×40 default raster
view of three nodes with area 0.01 verifies opaque zero and transparent
gaps. The `nodes` and `overlay` views check physical locations with a
64×64 caustic search for a centered SIE (Einstein radius 0.6, e1=0.2,
e2=0.03). The nodes view also checks signed coefficients.

Run from this checkout without `workspace/`, in separate pytest processes.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MPLBACKEND=Agg
(cd tests && pytest -q --tb=short --disable-warnings test_source_queries.py test_pixelized_source_plot.py test_unstructured_result.py test_unstructured_mls.py test_dynamic_mixcdf.py::test_mixcdf_keeps_six_field_inversion_and_four_bound_unpacking test_dynamic_mixcdf.py::test_operator_and_source_light_use_reconstructed_coordinate_map test_pixelized_replay.py test_visualizer.py)
(cd examples/tests && pytest -q --tb=short --disable-warnings test_pipeline_source_export.py::test_simple_plot_overlay_uses_fitted_parameters test_pipeline_source_export.py::test_pipe_plot_overlay_uses_fitted_parameters)
(cd tests && pytest -q --tb=short --disable-warnings test_source_queries.py test_pixelized_source_plot.py test_unstructured_dynamic.py::test_sis_nodes_follow_mass_through_an_ordered_coincidence)
(cd tests && pytest -q --tb=short --disable-warnings test_source_queries.py test_pixelized_source_plot.py test_unstructured_nnls.py::test_constrained_fit_matches_augmented_least_squares)
```

On RTX 3090 the first two runs started before merging ticket 04 and passed
53 core and 7 example checks. The third passed 12 checks after merging
`883b810` at `e048f25`. The final run passed 13 checks after merging
`c2fc081` at `12954d2`, retaining ticket 19's NNLS diagnostics alongside
the interpolation metadata. A final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date.
