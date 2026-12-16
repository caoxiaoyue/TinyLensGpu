# Support unstructured source pixelization in both inversion backends

**Mask decision superseded by [ADR 0009](0009-unify-pixelized-source-arc-mask.md):**
automatic placement and pre-PSF source emission now share the arc mask.
Only arc subrays require source coverage.

**Placement default superseded:** To make the same arc reference usable when
switching between MixCDF and unstructured grids, both now default to
`weighting="brightness"` and `power=1`. This replaces the uniform default
and the statement below that `adapt_image` alone never enables weighting.
Automatic anchors now require a reference unless `weighting="uniform"` or
`"custom"` is selected. Use `"uniform"` for the original magnification-only
behavior. The optional `source_seed_image` override and the independent
regularization prior are unchanged. See the [migration guide](../guides/adaptive-source.md).

TinyLensGpu will add `unstructured` alongside `uniform` and `mixture_cdf` in
`PixelizedSourceModel`. Scattered source nodes allow local refinement around
separated images without extending refinement along entire coordinate axes.
Wendland moving least squares provides compact interpolation support without
requiring a triangulation as the lens mass model changes.

## Consequences

- Specify the total number of source nodes independently of any grid side
  length. Dense and operator inversions will share the same node geometry,
  interpolation weights and regularization definition. The dense backend
  provides a reference for validating the sparse operator at small sizes.
- Default to uniform sampling per unit image-plane area. Magnification
  then determines the source sampling density within the observed region.
  This default requires neither a reference brightness map nor a pilot lens
  model or an assumed source center.
- Default to a dynamic source grid. Hold image-plane anchors fixed and
  differentiate their back-projections with respect to lens mass parameters.
  A fixed source grid can instead use nodes back-projected once through
  a reference mass model.
- Brightness weighting of anchor placement and luminosity weighting of
  regularization are independent. Each can use its own reference and
  weighting rule. This preserves the separation of modeling choices in
  [ADR 0004](0004-use-separable-mixture-cdf-source-pixelization.md).

## Image-plane anchor placement

Generate anchors once with a reproducible weighted centroidal Voronoi
tessellation in the image plane. Use deterministic initialization and Lloyd
iterations with a fixed seed for any random draws. This preprocessing may
run on the CPU. The tessellation does not define source-plane connectivity.
Keep placement independent of forward subpixel integration so that changing
`nsub` alone preserves the anchors and the requested source node count.

Use the fitted pixels by default. An explicit `source_seed_mask` can narrow
the placement region. Pixels added only for PSF convolution do not receive
anchors automatically. Preserve the independent `source_support_mask`
for pre-convolution rendering.

For N eligible equal-area pixels, target a sampling probability of
`(1 - alpha) / N + alpha * w_i / sum(w)` per pixel. Account for the
difference between Lloyd objective weights and the desired anchor density.
Support the following choices for w, independent of the likelihood weights.

- `uniform` uses unit weights even when noise varies.
- `brightness` uses `max(I, 0)^p` from a supplied reference image.
- `snr` uses `max(I / sigma - t, 0)^p` from a reference and noise map.
- `custom` accepts a supplied weight map.

Allow alpha from zero to one. Use 0.8 as the provisional starting value for
brightness or SNR weighting pending calibration. Zero total weight falls back
to uniform image-plane sampling. The uniform contribution preserves sampling
in faint regions when bright arcs dominate the reference.

Accept explicit image-plane anchors for dynamic back-projection or explicit
source-plane nodes for a fixed grid. These inputs are mutually exclusive
and each bypasses automatic placement.

## Interpolation coverage

Require valid interpolation at every ray needed to render the source,
including rays outside the fit region that contribute through the PSF.
The existing image-plane `source_support_mask` can explicitly suppress
source light before convolution. Anchor selection alone never suppresses
source light.

Allow the compact interpolation radius to grow smoothly in sparsely
sampled regions. Report unresolved coverage as an invalid evaluation.
Do not infer a physical source boundary or attenuate brightness from
node density. A gap between bright clumps may contain faint emission,
and the inferred boundary would move with the trial lens mass model.

## Local reconstruction

Use a compact Wendland C² kernel. Default to first-order moving least
squares (MLS) and offer normalized zeroth-order kernel weights. Linear MLS
can produce signed weights even for a positive kernel. Nonnegative node
amplitudes guarantee nonnegative interpolated brightness only with the
zeroth-order option. Clipping rendered brightness would break linearity.

Use dimensionless local coordinates and stabilize only the fitted slopes.
This trades exact linear reproduction for stability near collinear nodes.
Preserve constant brightness wherever interpolation is valid and report
unreliable normalization as insufficient coverage. Keep coincident nodes
distinct to preserve the source degrees of freedom and the lens mapping.

Estimate local density with a smooth kernel inside a larger search radius.
Adapt the interpolation radius continuously to density and scale both radii
with the source coordinates. Differentiate through coordinates and radii.
Using a ranked neighbor distance as the bandwidth could introduce gradient
jumps when the neighbor ordering changes.

## Sparse execution

Use spatial bins, chunked queries and fixed-width index and weight arrays.
Capacity controls storage only. Increasing sufficient capacity must leave
the result unchanged. The operator backend must avoid global ray-to-node
and node-to-node distance matrices. Use the existing FP32 and FP64 controls.

Provide capacity diagnostics at initialization. Check candidate and active
neighbor capacities separately at evaluation time. Mark overflows invalid
and distinguish them from insufficient coverage. Truncating a nonzero
weight would change the model. Increasing capacity may require recompilation.

## Inversion and evidence

Both backends support source-only and joint lens-light inversion under
the existing [block-Schur](0001-use-block-schur-for-joint-operator-inversion.md)
and [unit-amplitude basis](0002-require-unit-amplitude-lens-light-bases.md)
contracts. The initial unstructured solver choices are Cholesky (default)
and NNLS for dense inversion, PCG (default) and PNPG for operator inversion.
Constrained fits retain the unconstrained curvature determinant as an
approximation. This does not integrate the truncated Gaussian exactly.

Evaluate both the prior and curvature determinants with dense Cholesky
or matrix-free stochastic Lanczos quadrature (SLQ). Hold probes fixed
throughout an inference run, share them across compatible source terms
and expose the seed, probe count and Lanczos depth. Validate evidence
differences and gradients alongside absolute values. Fixed probes reduce
variation between evaluations but do not eliminate approximation error.

Compare Jacobi and spatial block Jacobi on the source problem before
choosing defaults. Joint operator inversion retains the Schur coupling.
Spatial grouping affects preconditioning only. Defer Schur APG and the
overlap and block determinant approximations for unstructured grids.

Support first-order reverse-mode differentiation through the full model,
including the [geometry-dependent prior](0008-regularize-scattered-source-nodes-by-physical-area.md)
and its normalization. Use implicit differentiation for iterative solves
and require locally stable active sets for constrained derivatives.
Retain explicit strength priors and test the existing calibrated range
across node counts, morphologies and noise levels before adopting it.

Reject configuration errors at construction. Distinguish invalid geometry,
capacity overflow, solver failure, invalid determinants and unreliable
gradients in diagnostics. Preserve a successful reconstruction if only
evidence fails. Resolve capacity failures within the intended prior by
resizing storage to avoid introducing artificial exclusions in inference.

## Public inputs and reconstruction

Keep `PixelizedSourceModel(n=...)` for square grids. Use the mutually
exclusive `n_nodes` for the total count with `source_grid_type="unstructured"`.
Group optional placement, MLS, bandwidth and execution settings in an
immutable `UnstructuredConfig`. Retain existing source prior parameters.

For brightness or SNR placement, use `source_seed_image` when supplied
and otherwise fall back to `adapt_image`. Regularization continues to use
`adapt_image`. Supplying it alone never enables weighted placement.
Custom placement uses `source_seed_weights`. Accept explicit dynamic
anchors as `image_plane_anchors` and fixed nodes as
`fixed_source_grid=UnstructuredGrid(nodes=...)`. Coordinate pairs are (x, y).

Keep `InversionResult.source_pixels` flat. Its `source_grid` carries the
corresponding node coordinates and areas for an unstructured reconstruction.
A bounding box describes the coordinate extent only. Expose scalar coverage,
capacity, neighbor and area summaries through `grid_diagnostics` and compute
detailed diagnostic maps on demand.

Provide `evaluate_source` and `rasterize_source` on results for all three
grid types using the reconstruction's interpolation rule. Distinguish
uncovered queries from measured zero brightness with a validity mask or
NaN. Default to rasterized plots with transparent invalid regions and
offer native node plots and overlays.

Keep FITS export outside the inversion kernels. Store the native solution
in a `SOURCE_NODES` table with coordinates, intensities and areas. Record
units, coordinate conventions and interpolation configuration. Optionally
include `IMAGE_ANCHORS` and a `SOURCE_IMAGE` raster with its `SOURCE_VALID`
mask. A raster alone cannot preserve the fitted degrees of freedom.
