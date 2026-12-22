# Reconstruct a source on scattered nodes

Use scattered nodes to experiment with local resolution on separated images.
**Neither first-order prior qualifies as a default for lens mass inference.**
The [integrated qualification](../validation/unstructured-release.md) records
coverage failures, strength clipping, slope bias and FP32 gradient errors.
For small images with a reliable arc reference, include
[MixCDF](adaptive-source.md) as a comparison. All qualification used simulations.

## Start with a dense reference

Run this from the repository root. The [SIS example](../../examples/unstructured/README.md)
also demonstrates brightness placement, a joint foreground, an operator
comparison and L-BFGS-B optimization. Here the mass starts at truth.
The graph choice is explicit and applies only to this demonstration.

```python
import jax
import numpy as np
from examples.unstructured.run import mock
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, SIS
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.utils.lensing import UnstructuredConfig

jax.config.update("jax_enable_x64", True)
image, noise, psf, mask = mock(joint=False)
mass = SIS(0.55, 0., 0.)
mass.theta_E.to_dynamic()
source = PixelizedSourceModel(
    source_grid_type="unstructured", n_nodes=32,
    unstructured_config=UnstructuredConfig(
        weighting="uniform", seed=41, bandwidth_scale=5, reg_bandwidth_scale=4,
        max_neighbors=32, max_reg_neighbors=32, chunk_size=64,
        first_order_method="graph", first_order_damping=0.001,
    ),
    log_lambda_reg=np.log(10.),
)
source.log_lambda_reg.to_dynamic()
model = PixelizedImageProbModel(
    image, noise, psf, 0.08,
    PhysicalModel(lens_mass=[mass], source_light=[source]),
    mask=mask, nsub=1,
)
theta = model.get_values()
check = jax.jit(model.grid_diagnostics)
assert check(theta)["valid"]
result, diagnostics = model.evaluate_with_diagnostics(theta)
assert diagnostics.valid and diagnostics.evidence_valid
score, gradient = jax.jit(jax.value_and_grad(model))(theta)
assert np.isfinite(gradient).all()
nodes, areas = result.source_grid
values, valid = result.rasterize_source((80, 80), extent=(-1, 1, -1, 1))
```

## Migrate a square fit

* Existing uniform and MixCDF constructors keep `n` per side. To compare
  at equal dimension, replace `n=k` with `n_nodes=k**2`, set
  `source_grid_type="unstructured"` and supply an immutable
  `unstructured_config`. KDE area estimation needs at least two
  nodes with nonzero spatial extent. For `n_nodes=1`, pass a fixed
  `UnstructuredGrid` with an explicit positive finite area.
  Remove square interpolation, MixCDF settings, bounding-box controls
  and square-grid preconditioners. Rebuild after changing static inputs.
* Use metric energy. Set `regularization_type="zero-order"` for the
  area-normalized intensity penalty, or explicitly choose
  `first_order_method="graph"` or `"mls"` for the default derivative
  order. Omitting that choice raises a construction error. There is no
  second order, pixel-unit penalty or implicit switch to zero order.
  Linear MLS **interpolation** is independent of the prior method.
* Refit strength and check sensitivity to resolution. A custom
  `log_lambda_reg=ParamU(...)` takes precedence. With a scalar or
  `None`, the option named `strength_prior="calibrated"` currently gives
  a **trial** uniform natural-log prior from ln(0.001) to ln(100000)
  for scattered grids. Historical uses ln(10000) as its upper end.
  Check both bounds, especially the lower one. Fixed strengths are
  preserved. Do not transfer a fitted strength across changed conventions.
* Keep `result.source_pixels` flat. Entry i belongs to
  `result.source_grid.nodes[i]` in physical (x, y) order and
  `result.source_grid.areas[i]`. Coincident nodes remain separate.
  The bounding box describes extent. Use `evaluate_source(x, y)` or
  `rasterize_source` on all three grid families. Both return brightness
  and validity, with NaN outside coverage. Raster row zero is at the bottom.
  A failed solve invalidates all queries and prevents `write_source_fits`
  from exporting placeholder intensities. An evidence-only failure still
  permits queries and export when the reconstruction is valid.

## Placement and support

Set `weighting="uniform"` for equal image-area placement without a reference. The same image-plane
anchors are back-projected at every proposal, independent of noise and
`nsub`. Pass either `image_plane_anchors` of shape (N, 2) to replay them
or `fixed_source_grid=result.source_grid` to freeze the fitted projection.
You can also supply `UnstructuredGrid(nodes=..., areas=...)` from
`TinyLensGpu.utils.lensing`. Omit areas to estimate them. Rays still move.

The default `weighting="brightness"` uses `power=1` and `mixing_fraction=0.8`.
Use a foreground-cleaned `adapt_image` or override it for placement only with
`source_seed_image`. At fixed mass on the 32² mocks, start with `power=1`,
`mixing_fraction=0.5`, `seed=41`, bandwidths 5 and 8 and full small-grid
capacities. The earlier fraction 0.8 and power 2 can leave gaps.
Brightness raises positive intensity to the chosen power. SNR
(`"snr"`) divides by positive noise and subtracts `snr_threshold`
(default 2) before clipping and exponentiation. Both fall back to
`adapt_image`. For `"custom"` supply nonnegative finite
`source_seed_weights`. The fraction mixes normalized weights into uniform
sampling. Zero total weight restores uniform placement.

True pixels in `mask` are excluded from the likelihood. `arc_mask` controls
both automatic anchor placement and pre-PSF source emission. Its active region
defaults to the fit and may be smaller. Explicit anchors and fixed nodes bypass
placement, not emission masking. Coverage is required on arc subrays only;
convolution can still spread light to other fitted pixels.

## Solves and failure handling

* Dense Cholesky gives the exact Gaussian determinants. Compare the
  operator using `PixelizedImageProbModelOperator` from
  `TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator`.
  PCG uses Jacobi by default. Try `preconditioner_type="block"` with
  `block_size` nodes per spatial block (default 10). Joint fits use
  unit-amplitude lens-light bases and separate positive
  `lens_light_regularization` (default 1e-3), with block-Schur coupling
  in the operator. By default `evidence_mode="source_only"` uses the joint
  residual but only source energy and determinants. Select `"joint"` to
  score the lens prior and full curvature as well. No GMG, Schur APG, warm-start source, overlap or
  block evidence is available for scattered nodes.
* Use fixed SLQ probes for both determinants. Start with
  `slq_probe_count=16`, `slq_lanczos_steps=24`, `slq_seed=42` only
  as a convergence experiment. Compare scores, changes and gradients
  against Cholesky while increasing both budgets. A stable derivative
  of a fixed-probe score can still point in the wrong direction.
  Prefer FP64, check central differences and inspect true solver residuals.
* For nonnegative coefficients choose dense `solver_type="nnls"` or
  operator `"pnpg"`. Only `mls_order=0` guarantees nonnegative interpolation.
  Linear MLS admits signed weights. Constrained evidence uses unconstrained
  curvature. Require a stable active set for reverse-mode differentiation.
  Set finite nonnegative PNPG tolerances and use nonnegative integer
  iteration budgets. A zero solve budget is useful for testing failure handling.
* Inspect `initial_grid_diagnostics` when initialized and call
  `grid_diagnostics(theta)` across the intended mass prior. Candidate and
  active overflow require larger `max_neighbors` for interpolation or
  `max_reg_neighbors` for KDE and regularization. Recompile and recheck.
  Uncovered rays with sufficient storage require reconsidering placement,
  count or support. Increasing support changes the model. A rejected
  proposal due to storage must never define the posterior boundary.
* Inspect `valid`, `invalid_reason`, `evidence_valid`,
  `evidence_invalid_reason` and `gradient_valid` on diagnostics.
  An unchecked gradient is reported as None. A failed determinant can
  leave a useful reconstruction. Discard penalized scores and their
  gradients. Use `result.grid_diagnostic_maps(x, y)` for local coverage,
  radius, density, area and neighbor counts.

Pass the result as `source_image` to
`TinyLensGpu.visualizer.plot_pixelized_source_results` for a raster with
transparent gaps or set `source_view="nodes"` or `"overlay"`.
Use `show_caustics=True` with the fitted lens mass for caustics.
`TinyLensGpu.ObservationModel.write_source_fits(path, result, intensity_unit=...)`
writes SOURCE_NODES with X, Y, INTENSITY and AREA in native order.
Optional `raster_shape` adds SOURCE_IMAGE and SOURCE_VALID.
Pass matching `image_plane_anchors` for IMAGE_ANCHORS.
`read_source_fits(path)` restores source queries. Retain the observation,
mass, masks, prior and solver settings separately for inference replay.
Square-grid stage checkpoint replay does not reconstruct scattered
placement or arbitrary linked parameter functions. Save the image-plane
anchors and rebuild the model explicitly.

## Budget a large GPU fit

For the [2048² supplied-anchor test](../validation/unstructured-release.md#gpu-capacity)
on one dedicated 24 GiB RTX 3090, set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_CLIENT_MEM_FRACTION=0.92`
before importing JAX. The graph run with 20,000 nodes and constructor
budgets peaked at 22,812 MiB. MLS ran out of PCG iterations. The
narrower graph configuration used 7,672 MiB and changes both the
physical support and SLQ approximation. Check coverage and convergence
again for your observation. Do not use a memory setting or a finite
gradient as evidence of scientific accuracy.
