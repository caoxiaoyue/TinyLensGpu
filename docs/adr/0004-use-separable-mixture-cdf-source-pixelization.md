# Use separable mixture CDFs for adaptive source pixelization

TinyLensGpu will support adaptive source pixelization through separable
mixture CDFs that redistribute physical source nodes while preserving
rectilinear grid topology and a fixed number of source degrees of freedom.
This choice preserves local interpolation, predictable GPU memory usage,
and differentiable dependence on the lens mass model at the cost of less
spatially localized adaptation than fully two-dimensional irregular meshes.
Source-grid adaptation, dependence on the lens mass model, and
luminosity-weighted regularization will remain independent modeling choices.

## Considered Options

- Triangulated and Voronoi source meshes offer more localized spatial
  adaptation but introduce mass-dependent connectivity and more complex
  differentiation and execution behavior.
- Conditional two-dimensional CDF mappings can concentrate resolution
  around individual brightness concentrations but introduce non-orthogonal
  physical grid geometry and additional coupling in the physical
  regularization energy.
- Separable mixture CDFs preserve rectilinear geometry and the existing
  local grid structure, with some loss of efficiency for sources whose
  brightness distributions have strongly correlated spatial coordinates.

## Consequences

Dynamic source grids must retain the dependence of their physical node
positions on lens mass parameters throughout differentiation. Fixed source
grids remain available as an explicit modeling choice with a different
physical geometry contract.
