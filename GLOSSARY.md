# TinyLensGpu Lens Modeling

This context defines the modeling language used for strong-lens image reconstruction and inference.

## Language

**Singular Isothermal Sphere (SIS)**:
A circularly symmetric singular isothermal mass profile parameterized by an Einstein radius and lens center, without ellipticity parameters. It is a first-class mass profile rather than an SIE configuration.
_Avoid_: Circular SIE, SIE wrapper

**SIE circular limit**:
The lensing behavior approached by a Singular Isothermal Ellipsoid as both ellipticity components tend to zero; it must agree with the corresponding SIS away from the shared central singularity.
_Avoid_: SIS approximation

**Subhalo mass component**:
An additional localized mass profile inferred alongside the main lens mass and external shear, with its own center and mass or lens-strength parameter.
_Avoid_: Main-lens SIS, circular main lens

**Joint semi-linear inversion**:
A single linear inversion that solves pixelized lensed-source intensities and parametric lens-light component intensities together, conditional on the nonlinear model parameters. Its regularization precision is block diagonal, with source regularization on the source pixels and weak zero-order regularization on the lens-light intensities.
_Avoid_: Lens-light subtraction, separate source/lens-light fitting

**Lens-light intensity**:
The linear amplitude of one unit-amplitude parametric lens-light basis component in a joint semi-linear inversion.
_Avoid_: Lens-light pixel, lens-light nonlinear parameter

**Unit-amplitude lens-light basis**:
A parametric lens-light component whose sole internal intensity parameter is static and equal to one, leaving its fitted lens-light intensity as the only amplitude scale.
_Avoid_: Dynamically normalized lens-light component, doubly scaled lens-light component

**Robust mixture prior**:
A Bayesian inference prior that combines a bounded informative core with a broad component on the same physical support, preserving nonzero prior mass away from the core estimate. It changes the posterior and evidence measure rather than acting only as a sampling proposal.
_Avoid_: Search hint, proposal distribution, physical-model improvement

### Source pixelization

**Arc mask**:
A fixed image-plane selection defining where pixelized lensed source light may originate before PSF convolution and where automatic source-grid construction samples the image. The selected pixels are a nonempty subset of the fitted pixels. The arc mask does not restrict foreground lens light or where blurred light is measured.
_Avoid_: Source-plane mask, separate seed and support masks

**Source grid**:
The set of locations in the physical source plane at which the surface brightness of a pixelized source is represented.
_Avoid_: Image grid, detector grid

**Uniform source pixelization**:
A source representation whose **Source grid** has constant physical spacing along each coordinate axis.
_Avoid_: Fixed source pixelization

**Adaptive source pixelization**:
A source representation whose **Source grid** has spatially varying physical resolution according to the distribution of observational constraints on the source.
_Avoid_: Adaptive regularization, adaptive image sampling

**MixCDF source pixelization**:
An **Adaptive source pixelization** with a rectilinear **Source grid** whose physical sampling density is determined by the marginal distributions of weighted, back-projected image positions along the two source-plane axes.
_Avoid_: Irregular triangulation, Voronoi pixelization

**Unstructured source pixelization**:
An **Adaptive source pixelization** whose **Source grid** consists of scattered nodes without a prescribed mesh connectivity.
_Avoid_: Delaunay pixelization, Voronoi pixelization

**Image-plane anchor**:
An image-plane location whose back-projection through a lens mass model defines a node of an **Unstructured source pixelization**.
_Avoid_: Source node, detector pixel

**Magnification-based source pixelization**:
An **Adaptive source pixelization** in which uniform sampling per unit image-plane area produces a source sampling density governed by the absolute magnifications of the images within the sampled region.
_Avoid_: Uniform source pixelization

**Brightness-weighted source pixelization**:
An **Adaptive source pixelization** in which a reference brightness distribution further concentrates image-plane sampling in bright regions before back-projection.
_Avoid_: Luminosity-weighted regularization, brightness-weighted likelihood

**Dynamic source grid**:
A **Source grid** whose physical node positions depend on the lens mass model being evaluated.
_Avoid_: Adaptive source grid when referring only to mass-model dependence

**Fixed source grid**:
A **Source grid** whose physical node positions remain unchanged as the lens mass model varies.
_Avoid_: Uniform source grid, fixed grid resolution

### Source regularization

**Pixel-unit regularization**:
A source prior whose smoothness measure is defined in grid-index coordinates, with neighboring source nodes treated as separated by one grid interval.
_Avoid_: Angular regularization, physical energy regularization

**Metric energy regularization**:
A source prior defined by an area-integrated measure of source brightness or its spatial derivatives in physical source-plane coordinates, normalized by the source-grid extent.
_Avoid_: Angular regularization, pixel-unit regularization

**Source node area**:
The physical source-plane area represented by a node of the **Source grid** when integrating a field over the source plane.
_Avoid_: Image pixel area, interpolation support area

**Source-scale normalization**:
The normalization of a source regularization energy that preserves its value under a uniform rescaling of the source-plane coordinates and the corresponding brightness distribution.
_Avoid_: Flux normalization, grid-resolution normalization

**Luminosity-weighted regularization**:
A source prior whose local regularization strength depends on a reference brightness distribution, allowing greater brightness variation in brighter regions and favoring stronger smoothing in fainter regions.
_Avoid_: Adaptive source pixelization, brightness-weighted likelihood

**Node weighting**:
A form of **Luminosity-weighted regularization** that imposes smoothness on the source brightness after local amplitude scaling.
_Avoid_: Derivative weighting, edge weighting

**Derivative weighting**:
A form of **Luminosity-weighted regularization** that weights the penalty on source brightness or its spatial derivatives by the local regularization strength associated with the participating source nodes.
_Avoid_: Node weighting, edge weighting when referring to all derivative orders
