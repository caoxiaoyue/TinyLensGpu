# Use one arc mask for pixelized source geometry and emission

The fitted pixels answer which observations constrain the model. The arc
pixels answer where lensed source light can originate before convolution.
Use one fixed `arc_mask` for automatic source-grid construction and pre-PSF
source emission in both inversion backends. It defaults to the fit and cannot
add pixels outside the fit. `True` excludes a pixel in either mask.

With a dynamic, untrimmed rectangular source box, rays allowed to emit but
not used to infer the box could enter and leave it as the mass slope varied.
That changes both the residual and the curvature determinant. An independent
render mask made this easy to introduce unintentionally. The [controlled
scan](../validation/arc-mask-slope.md) shows the effect for one mock, not a
universal guarantee of unbiased slopes. Fixed grids and deliberate trimming
can still lose coverage.

This supersedes the independent placement and rendering masks in ADR 0007.
Scattered nodes do not have the same rectangular boundary. We choose a
consistent interface over the ability to illuminate a larger region than is
sampled. Explicit anchors and fixed nodes still bypass automatic placement.
The arc mask does not set brightness weights, constrain foreground light or
clip the convolved prediction. Allow enough room for faint arcs in both the
fit and the arc selection: even PSF halo pixels outside the fit no longer emit
pixelized source light. Refit legacy configurations unless their geometry
and pre-convolution rendering are demonstrably equivalent.
