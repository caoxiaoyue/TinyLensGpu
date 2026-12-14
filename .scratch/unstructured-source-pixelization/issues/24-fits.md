# 24: Export native FITS and inspect coverage

**What to build:** Export native coordinates, intensities and areas with units and reconstruction metadata. Expose coverage and capacity diagnostics separately from rendering.

**Blocked by:** [08 Preserve gradients and diagnose inadequate coverage](08-coverage.md), [23 Inspect native nodes and continuous source maps](23-queries.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 32, 35, 36

- [x] Round-trip SOURCE_NODES, optional IMAGE_ANCHORS and SOURCE_IMAGE with SOURCE_VALID. Reproduce queries and preserve invalid locations.
- [x] Report scalar counts, neighbor use and area statistics. Generate density, area, support, neighbor and coverage maps on demand without routine likelihood overhead.

## Comments

Claimed on `t3/fits-interpolation-diagnostics` from integration tip `8aa5366`.

Implementation `4eaa405` adds [native FITS I/O](../../../TinyLensGpu/ObservationModel/LensImage/source_fits.py)
through `TinyLensGpu.ObservationModel.write_source_fits` and `read_source_fits`.
Provide the data intensity unit. Coordinates are physical offsets in arcsec.
The reader returns a source-only InversionResult. Use Astropy for the optional
anchor table and paired raster extensions. Query FP64 products with JAX x64
enabled.

[Round-trip checks](../../../tests/test_source_fits.py) use three nodes,
unequal areas, signed coefficients, both MLS orders and bandwidth scale
2.25. Off-node queries preserve validity and brightness to 1e-12 absolute.
A zero field on a 2×4 raster checks the FITS pixel centers and missing
samples. Width one reproduces active overflow. Missing capacity metadata
raises instead of silently substituting a different width.

[Diagnostics checks](../../../tests/test_unstructured_coverage.py) use a
zero-shear 3×3 detector with a single required ray, unit noise, delta PSF,
nsub=1 and three nodes of area 0.25. JIT grid_diagnostics reports two
active neighbors and total area 0.75. On a separate unequal-area grid,
result.grid_diagnostic_maps(x, y) returns the density envelope sum, support
radius, normalized kernel average of node areas, candidate and neighbor
counts, overflow flags and coverage. The maps reuse chunked searches only
on request and need no intensity or slope fit.

After merging integration `8f9173c` at `e9c3fe7`, a manual FP64 check used
[the five supplied anchors](../../../tests/test_unstructured_dynamic.py),
SIS(0.5, 0, 0), nsub=2, a 4×4 ramp arange(16)/10, scale 0.4, noise 0.2,
delta PSF, linear MLS interpolation and first-order MLS energy with damping
0.007 and strength 2.5. JIT evaluate returned log evidence −21.95000898.
Writing anchors and an 11×13 raster, then querying the native table on
linspace(−3, 3, 13) × linspace(−3, 3, 11) preserved all validity flags
(84 supported) and gave maximum absolute brightness difference 0.

Verification in the prepared checkout without workspace/ on RTX 3090 GPU 2,
using separate processes for core and example regressions.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
(cd tests && pytest -q test_source_fits.py test_unstructured_coverage.py test_source_queries.py test_unstructured_result.py test_unstructured_sparse.py test_unstructured_areas.py test_pixelized_source_plot.py --tb=short --disable-warnings)
(cd examples/tests && pytest -q --tb=short --disable-warnings test_pipeline_source_export.py::test_simple_plot_overlay_uses_fitted_parameters test_pipeline_source_export.py::test_pipe_plot_overlay_uses_fitted_parameters)
(cd tests && pytest -q --tb=short --disable-warnings test_source_fits.py test_unstructured_coverage.py -k 'fits or summarize or maps_show')
```

The broad run started before merging ticket 10 and passed all 54 core
checks. All seven example checks passed. The focused command passed six
checks after ticket 10 and again after merging ticket 11 through integration
`77900fe` at `51c9109`. No operator code changed in this ticket.
