# Use geometric-mean derivative weighting for luminosity-weighted regularization

TinyLensGpu will use derivative weighting as the default form of
luminosity-weighted source regularization, with the local strength of each
difference penalty given by the geometric mean of the regularization
strengths at its participating source nodes. This choice allows the
brightness reference to control local smoothness while avoiding an
additional preference for source brightness distributions that compensate
for spatial changes in the reference amplitude scale. Node weighting will
remain explicitly available as a distinct physical prior and for
historical reproducibility.

## Considered Options

- Node weighting imposes smoothness on amplitude-scaled source brightness.
  It provides a useful brightness-shape prior and permits efficient
  separation of the adaptive scaling from the base precision, but
  spatial variations in the reference scale can influence the preferred
  source morphology.
- Center weighting evaluates second-order regularization strength at the
  central source node. Paired reconstruction experiments found no
  consistent scientific advantage over geometric-mean weighting across
  the tested source configurations.
- Geometric-mean derivative weighting applies a common rule to zero-,
  first-, and second-order penalties, including symmetric boundary
  anchoring, while preserving the distinction between luminosity and
  geometric integration weights.

## Consequences

Derivative weighting can leave faint, locally constant brightness
plateaus less constrained and makes the prior precision depend on the
adaptive brightness distribution even in amplitude-scaled coordinates.
Source reconstruction, prior normalization, evidence evaluation, and
differentiation must consistently account for that dependence.

The brightness projection resolution may be selected independently of
the source reconstruction resolution. Changes in either resolution
require numerical and scientific validation.
