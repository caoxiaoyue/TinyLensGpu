# Normalize physical source regularization energy by source scale

TinyLensGpu will use metric energy regularization as the default source
regularization geometry for uniform and adaptive source grids, with
first-order regularization as the default derivative order. The energy
will incorporate physical node spacing, the corresponding source-plane
integration measure, and source-scale normalization so that a uniform
rescaling of source-plane coordinates preserves the interior regularization
energy. Pixel-unit regularization will remain explicitly available for
historical reproducibility and controlled comparisons.

## Considered Options

- Pixel-unit regularization preserves historical grid-index semantics but
  assigns different physical smoothness measures to different regions
  of a non-uniform source grid.
- The previously retired angular regularization scaled finite differences
  by physical spacing without a corresponding integration measure and
  source-scale normalization, introducing dependence on the source-grid
  extent and resolution.
- Metric energy regularization defines a common physical smoothness
  measure across source grids while requiring geometry-dependent prior
  operators and evidence calculations.

## Consequences

The normalization will have no additional reference-resolution constant
to match historical pixel-unit regularization strengths. Regularization
strengths and their priors therefore require calibration under the chosen
energy definition, particularly for zero- and second-order regularization.

Boundary anchoring remains a separately defined contribution to the prior.
Source-scale invariance of the interior energy does not establish unbiased
lens-mass inference or convergence under changes in source-grid resolution.
