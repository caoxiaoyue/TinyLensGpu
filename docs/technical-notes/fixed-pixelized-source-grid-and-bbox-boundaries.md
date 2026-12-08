# Fixed pixelized-source grids and source-bbox boundary behavior

## Scope and conclusion

> **Update / Supersession notice:** The earlier recommendation in this note to
> freeze `fixed_source_bbox` during free lens-mass inference (along with the
> retired detached-bbox and angular-unit regularization approaches) is
> **superseded**. Dynamic source boxes (`fixed_source_bbox=None`) with unified
> pixel-unit regularization and full reverse-mode autodiff through inferred
> bounds are now the recommended default for lens-mass inference.

This note records the design discussion around source-grid construction in a
parametric-to-pixelized strong-lens modeling pipeline. It covers source-grid
construction, why freezing `fixed_source_bbox` biases free mass-slope
(`gamma`) inference, the scientific prior introduced by a fixed source bounding
box, out-of-bounds lens-mapping behavior, and the limited role of zero-valued
ghost pixels.

The main conclusions are:

1. The current default infers a square source-plane bounding box from
   image-plane seed pixels ray-traced through the current lens mass model, with
   reverse-mode gradients propagating through the inferred bounds and unified
   pixel-unit regularization.
2. **Do not freeze `fixed_source_bbox` for free lens-mass inference** (especially
   when measuring radial mass slope `gamma` or MST-degenerate parameters).
   Studies on the `pix_src_epl_sh_lens_light` EPL + shear + Sersic mock
   (`40x40` bilinear/Hermite source, pixel-unit regularization,
   `source_support_mask = source_seed_mask`, `source_bbox_padding = 0.0`)
   demonstrate that freezing `fixed_source_bbox` traps `gamma` recovery between:
   - **tight fixed boxes** (e.g., inferred from an SIE stage), which trigger
     positive `gamma` bias via ray escape beyond the fixed boundary even when
     `source_support_mask` is enabled; and
   - **wide fixed boxes** covering the full mass prior, which break MST
     covariance on fixed pixel spacing: under first-order regularization, 2D
     gradient energy cancels area scaling while the noise Occam volume expands
     with active pixels (`N_eff`) and biases `gamma` low on Gaussian/extended
     sources, whereas compact sources suffer coarse-grid discretization error and
     flip sign.
   These systematic biases persist across free or fixed `lambda_reg`, higher
   grid resolution (`n -> 80`, where second-order curvature bias saturates),
   and `cubic_hermite` interpolation. Strong luminosity-weighted adaptive
   regularization mitigates outer ray-escape bias but still leaves luminous-core
   scale breaking weaker than dynamic boxes.
3. **Never compare marginal evidence (`log Z`) across different source-box
   definitions** (dynamic vs. fixed, or different fixed widths), because changing
   pixel scale and ray coverage alters the implicit source-plane prior volume.
4. Reserve `fixed_source_bbox` strictly for fixed-mass reconstructions on a
   prescribed coordinate frame, controlled numerical/autodiff verification, or
   explicitly justified fixed-frame comparisons (e.g., localized subhalo
   comparisons prior to dedicated dynamic-bbox validation).
5. The lens-mapping operator should remain finite and linear in source-pixel
   amplitudes. Out-of-domain source brightness should be zero; clamping,
   extrapolating, renormalizing partial weights, and inserting NaNs are all
   undesirable.
6. A zero-valued ghost ring only changes behavior within one source-grid
   spacing of the bbox. It can replace a jump in model brightness with a
   continuous linear taper, but it does not recover gradients once rays lie
   beyond the halo. It is optional and is not a substitute for an explicit
   source-coverage constraint.
7. Model admissibility belongs in the likelihood, using fixed arc/seed pixels
   and an explicit coverage diagnostic or signed-distance penalty. It should
   not be an accidental consequence of zero rows in the mapping matrix.

## Current source-grid construction

[`SimulatorConfig`](../../TinyLensGpu/ForwardSimulation/LensImage/config.py#L131-L212)
contains two image-plane masks:

- `mask` selects pixels used by the data likelihood;
- `source_seed_mask` selects pixels used to infer the source-plane bbox.

Both use `True` to mean excluded. If `source_seed_mask` is omitted, it defaults
to `mask`. A separately supplied seed mask must have an active region contained
within the active data region and should isolate the lensed arc.

The dense simulator and matrix-free operator ray-trace active seed pixels
through the current mass model. With the default settings,
[`infer_source_bbox`](../../TinyLensGpu/utils/lensing/mapping.py#L319-L367):

1. takes the absolute minimum and maximum of the seed-ray source coordinates
   (`source_bbox_outlier_frac=0`);
2. optionally adds fractional padding of each coordinate span on each side
   (default `source_bbox_padding=0.0`);
3. enforces a small nonzero span for point-like inputs; and
4. expands the shorter dimension to produce a square bbox.

[`build_source_grid`](../../TinyLensGpu/utils/lensing/mapping.py#L254-L262)
then constructs `n` nodes per axis with

\[
    x_j = \operatorname{linspace}(x_{\min}, x_{\max}, n),\qquad
    y_k = \operatorname{linspace}(y_{\min}, y_{\max}, n).
\]

The nodal spacing is therefore

\[
    \Delta x_s = \frac{x_{\max}-x_{\min}}{n-1},\qquad
    \Delta y_s = \frac{y_{\max}-y_{\min}}{n-1}.
\]

The bbox is inferred from seed pixels, but the final lens mapping is built for
all active image pixels or subpixels. In the dense path this happens in
[`PixelizedLensSimulator.design_matrix`](../../TinyLensGpu/ForwardSimulation/LensImage/pixelized.py#L384-L411).

### Dynamic source grids preserve MST covariance and support full autodiff

The dense `PixelizedImageProbModel` and operator `PixelizedImageProbModelOperator`
now default to inferred dynamic source bboxes (`fixed_source_bbox=None`), keep
reverse-mode gradients enabled through the inferred bounds, and apply unified
pixel-unit regularization. Under radial slope changes or mass-sheet scaling, an
inferred dynamic box scales proportionally with the lensed source rays, preserving
source-grid pixel resolution, effective degrees of freedom (`N_eff`), and the
optimal regularization strength `log_lambda_reg` across the mass posterior.

Fixed-mass models still infer and cache the geometry once at construction even
when `fixed_source_bbox` is omitted. Passing `fixed_source_bbox` explicitly is
retained only for fixed-mass prescribed-frame reconstructions, controlled
numerical comparisons, or explicit source-support priors; `infer_source_bbox`
returns either the stored `fixed_source_bbox` or the square bbox inferred from
the current seed rays.

### Fixed-grid cache (when `fixed_source_bbox` is supplied or `mass_fixed=True`)

When `fixed_source_bbox` is supplied, or when every lens-mass component is
fixed (`mass_fixed=True`) so the inferred bbox is invariant, the dense evidence
model stores the uniform finite-difference matrix `Q0_sym` and its evidence
determinant `logdet(Q0_sym)`, using negative infinity when the matrix is not
positive definite. On a cache hit, evidence reads that determinant without
calling `slogdet` again. Adaptive source regularization uses node scaling on
the reference `adapt_image` brightness projected onto the current proposal
stencil; weighted priors vary cleanly with dynamic `adaptive_reg_rho` or
dynamic mass. `log_lambda_reg` stays outside the cache: each evaluation uses
`lambda * Q0_sym` (or `D Q0_sym D` via whitened coordinates `z = D s`) and
includes `0.5 * N_source * log(lambda)`.

A second tier is filled when that cached grid exists and every lens-mass
component and every unit-amplitude lens-light basis is fixed. An empty mass
list or an empty lens-light list counts as fixed. The tier stores the joint
design matrix `M` (sub-pixel aggregation and PSF convolution included), the
data Gram matrix `M^T C^{-1} M`, and the data right-hand side
`M^T C^{-1} d`. Later solves add `lambda * R` on the source block and the
weak lens-light regularization on the lens-light intensities, then run the
configured Cholesky or non-negative solver. The Cholesky factor is not stored.
Lens-light intensities remain solved amplitudes. If any mass component or any
lens-light basis is dynamic, none of those three arrays is stored; the
regularization cache still applies when the grid is fixed or mass is fixed, and
the design matrix is built again from the current mass and bases.

Fixedness follows the operator rule, including transitive dependencies. A
parameter is fixed when it is not dynamic, and a pointer counts as fixed only
when it has children and those children are fixed. A pointer with no children,
or a pointer driven by a dynamic parameter, does not freeze the
lens mapping. The cache is filled in the
constructor and is not invalidated later. Changing a fixed physical value, a
parameter mode, the observations, or the bbox requires a new evidence model
and a newly compiled likelihood.

[`PixelizedLensSimulator.design_matrix`](../../TinyLensGpu/ForwardSimulation/LensImage/pixelized.py#L384-L411)
stays a function of the current mass and the bbox it is given. It does not
read the evidence-model cache. The position-likelihood penalty stays outside
the cached solve, and a non-finite evidence value is still replaced by the
existing large negative penalty.

## Historical motivation for freezing the source grid (superseded for free mass)

With a fixed number of source pixels, a lens-dependent bbox changes all of the
following between mass proposals:

- source-grid center and extent;
- physical source-pixel spacing;
- the location and shape of every bilinear source basis function;
- which four source nodes neighbor each ray-traced image position;
- finite-difference regularization scaling; and
- evidence terms that depend on the regularization and curvature matrices.

Historically, freezing `fixed_source_bbox` was motivated by avoiding non-differentiable
bbox jumps and keeping one fixed source basis across proposals. However, as
summarized above, once pixel-unit regularization and dynamic-bbox autodiff are
in place, freezing `fixed_source_bbox` during free lens-mass inference breaks
MST covariance and introduces systematic `gamma` biases that cannot be cured by
marginalizing `log_lambda_reg`, refining `n`, or switching to `cubic_hermite`.
Therefore, **free lens-mass inference must use dynamic inferred source grids**;
use `fixed_source_bbox` only when lens mass is fixed or when a shared fixed
source coordinate frame is explicitly required.

## Building a fixed bbox from a parametric source fit

A preliminary parametric fit jointly constrains the lens mass and approximate
source center, scale, ellipticity, and orientation. These source results can be
used to construct the fixed coordinate system for the later pixelized source.

The repository already provides
[`source_bbox_from_center_reff`](../../TinyLensGpu/utils/lensing/mapping.py#L292-L316):

\[
    h = f_R R_e,
\]

\[
    B = [c_x-h,c_x+h]\times[c_y-h,c_y+h].
\]

Here `radius_factor=f_R` specifies the **half-width** in units of effective
radius. `radius_factor=3` gives a box with half-width \(3R_e\) and full side
length \(6R_e\); it does not give a full side length of \(3R_e\).

### Prefer a posterior envelope over a point estimate

A box formed from posterior-median center and radius ignores uncertainty in
both. A more robust handoff uses samples from the joint parametric posterior:

1. compute a source footprint for each posterior sample;
2. propagate center, radius, axis ratio, and orientation uncertainty;
3. take a high credible envelope, such as 99% or 99.5%;
4. take the union over multiple source components;
5. expand the result to the square required by the current grid; and
6. add a numerical guard margin.

A posterior-predictive isophote tied to the data's detectable surface-brightness
threshold is more meaningful than a universal multiple of \(R_e\). A Sersic
profile has infinite support, and the fraction of light enclosed by a fixed
multiple of \(R_e\) depends strongly on Sersic index.

Ellipticity also matters. TinyLensGpu uses an area-preserving circularized
coordinate transform in
[`ellipse2circle_transform`](../../TinyLensGpu/utils/geometry/transforms.py#L170-L197).
For an isophote at circularized radius \(kR_e\), the approximate semi-major and
semi-minor axes are

\[
    a = \frac{kR_e}{\sqrt q},\qquad b = kR_e\sqrt q.
\]

A simple conservative square can therefore use \(kR_e/\sqrt q\) rather than
\(kR_e\) as its geometric half-extent. A rotated-ellipse or posterior-predictive
footprint avoids the extra area of that worst-case square.

### A larger bbox reduces resolution at fixed `n`

For square half-width \(h\),

\[
    \Delta\beta = \frac{2h}{n-1}.
\]

Increasing the safety factor while holding `n` fixed lowers source-plane
resolution and changes regularization scaling. If a wider posterior envelope
is required, `n` may also need to increase to preserve the intended
\(\Delta\beta\). A bbox cannot be made arbitrarily conservative at zero cost.

## A fixed bbox is either numerical support or a physical prior

Two uses of a fixed bbox should be distinguished.

### Numerical coordinate frame

The bbox is deliberately wide enough that every scientifically plausible mass
proposal keeps relevant arc rays away from its edge. The bbox then acts mainly
as a fixed discretization choice and should have negligible influence on the
mass posterior.

### Source-support prior

A mass proposal is penalized or rejected when relevant rays leave the bbox.
The stage-one parametric source estimate is then an informative prior on source
position and extent:

\[
    p(\theta_{\rm mass})=0
    \quad\text{when the implied source violates the adopted support.}
\]

This may be intentional, but it should not be described as a purely numerical
optimization. Mass-sheet and related source-position transformations can map
nearly equivalent image configurations to sources with different positions or
scales. A fixed support can suppress those degeneracies and narrow or bias the
mass posterior. Parametric model mismatch, clumpy sources, multiple source
components, extended low-surface-brightness emission, and wavelength-dependent
morphology create additional failure modes.

The precise interpretation of an out-of-bbox proposal is therefore:

> The proposal is inconsistent with the source-support prior inherited from
> the preliminary parametric fit.

It is not, without that prior, a proof that the mass model is physically wrong.

## Current out-of-bounds lens mapping

[`lens_mapping_operator_bilinear_from`](../../TinyLensGpu/utils/lensing/mapping.py#L95-L117)
computes normalized coordinates

\[
    u_x=\frac{\beta_x-x_{\min}}{\Delta x_s},\qquad
    u_y=\frac{\beta_y-y_{\min}}{\Delta y_s},
\]

and considers a point valid when

\[
    0\le u_x\le n-1,\qquad 0\le u_y\le n-1.
\]

Valid points receive the usual four bilinear weights. Invalid points receive
four zero weights. Neighbor indices are clipped only to keep gathers and
scatters in bounds; zero weights ensure that invalid points do not contribute
to edge source pixels. The resulting dense mapping row is zero, as covered by
[`test_out_of_bounds_rays_produce_zero_rows`](../../tests/test_pixelized_source_utils.py#L107-L121).

A zero row means zero **pre-PSF source contribution** for that image-plane
sample. The final convolved image pixel can still receive flux from neighboring
image pixels through the PSF.

### Why a zero row is reasonable but insufficient

Zero is the appropriate terminal source-brightness condition if the finite
source grid represents compact support. The mapping matrix remains finite and
linear in source amplitudes. However, a high-S/N arc ray outside the grid then
has no direct mapping derivative with respect to lens parameters. Its residual
can be large without providing a useful direction for returning to the grid.
PSF mixing, lens light, noise, and other in-bounds pixels can also partially
absorb the discrepancy. A zero row is therefore forward-model semantics, not a
complete mass-model rejection policy.

## Rejected boundary behaviors

### Coordinate clamping

Clamping \(\beta\) into the bbox assigns every outside ray to the nearest edge
source nodes. This piles arbitrary outside area onto the source boundary,
encourages bright edge pixels, and lets an incorrect mass proposal continue to
fit data. It should not be used.

### Linear extrapolation

The grid contains no justified morphology outside its support. Extrapolation
can create negative or unbounded surface brightness and makes predictions
depend strongly on edge values. It should not be used.

### Renormalizing partial weights

If only some interpolation neighbors are represented, their remaining weights
should not be rescaled to sum to one. Renormalization redistributes missing
outside flux into edge pixels and is another form of clamping.

### NaN or exceptions in the mapping matrix

NaNs propagate into \(L^T C^{-1}L\), Cholesky factors, iterative solvers, and
evidence values. JIT-compiled code also cannot use ordinary exceptions as a
per-proposal control path. The mapping should always return finite arrays;
likelihood validity is a separate concern.

## Zero-valued ghost pixels

A ghost construction extends the regular grid by one knot spacing and fixes
all added source values to zero. The ghost values are not linear parameters and
do not require new mapping-matrix columns.

For the current nodal grid, the natural ghost width is one source spacing:

\[
    h_{\rm ghost,x}=\Delta x_s,\qquad
    h_{\rm ghost,y}=\Delta y_s.
\]

Choosing a different width defines a separate tapering convention rather than
ordinary equally spaced bilinear interpolation.

### One-dimensional behavior

Let the final solved source node have value \(s_e\) at \(x_{\max}\). With the
current hard cutoff,

\[
    I(x_{\max})=s_e,\qquad I(x_{\max}+\epsilon)=0,
\]

so the model value is discontinuous whenever \(s_e\ne0\).

Place a fixed zero ghost node at

\[
    x_g=x_{\max}+\Delta x_s.
\]

For \(t=(x-x_{\max})/\Delta x_s\) in \([0,1]\), interpolation against that ghost
node gives

\[
    I(x)=(1-t)s_e.
\]

The corresponding rows over the solved source vector change continuously:

```text
x = xmax          -> [..., 1.0]
x = xmax + 0.2 dx -> [..., 0.8]
x = xmax + 0.9 dx -> [..., 0.1]
x >= xmax + dx    -> [..., 0.0]
```

Weights associated with out-of-range ghost indices are omitted, not clipped to
an active source column. Consequently, row sums are one in the original grid,
between zero and one in the ghost halo, and zero beyond the halo. They must not
be renormalized.

### What the ghost ring improves

The ghost ring changes only the one-spacing interval immediately outside the
original grid. It replaces a jump in model brightness with a continuous taper
and retains a direct interpolation gradient within that interval:

\[
    \frac{\partial I}{\partial x}=-\frac{s_e}{\Delta x_s}.
\]

This changes a discontinuous function into a continuous, piecewise-linear one.
That is a genuine numerical improvement when rays cross a boundary whose edge
source value is nonzero.

### What the ghost ring does not improve

At the outside ghost boundary,

\[
    \lim_{x\to x_g^-}\frac{\partial I}{\partial x}
      =-\frac{s_e}{\Delta x_s},\qquad
    \lim_{x\to x_g^+}\frac{\partial I}{\partial x}=0.
\]

The gradient is still discontinuous. Beyond the halo, the mapping row and its
direct position gradient are both zero. A ghost ring therefore cannot recover
an optimizer from a proposal whose relevant rays lie far outside the grid.

This remaining derivative kink is usually less severe than a jump in the model
value. Standard bilinear interpolation is already continuous but only
piecewise differentiable at every internal cell boundary. Nevertheless, the
far-outside zero-gradient plateau remains and must be handled separately.

### Smooth tapers and zero boundary rings

A cubic smoothstep such as

\[
    w(t)=1-3t^2+2t^3
\]

can make the taper derivative vanish at its endpoints. More elaborate Hermite
or spline constructions can match an interior slope as well. These approaches
change the source basis near the edge and still produce a zero-gradient region
once the compact-support taper ends. The extra complexity is not justified
unless measured boundary artifacts require it.

An alternative is to fix the outermost source-node ring itself to zero and
solve only for the interior nodes. Standard interpolation then approaches zero
before reaching the bbox edge, so a hard zero outside is value-continuous. This
uses up one source node on each side and may require increasing `n` to preserve
interior resolution.

If the bbox is conservative and reconstructed edge brightness is already
negligible, the hard-cutoff discontinuity is also negligible. In that common
case, neither external ghost nodes nor a fixed zero boundary ring adds much
value.

## Separate mapping from source-coverage validity

The mapping module should have a narrow responsibility:

- build finite interpolation weights and indices;
- return zero source contribution outside the adopted support; and
- expose coverage information without deciding whether a lens model is valid.

A useful result would retain information already computed at the interpolation
stage, conceptually:

```python
MappingResult(
    weights=weights,
    indices=indices,
    inside=inside,
    coverage=coverage,
)
```

For hard-zero interpolation, `coverage` may be Boolean. With a zero ghost or
taper, a useful scalar is

\[
    c_i=\sum_j L_{ij},
\]

which is one inside, between zero and one in the taper, and zero outside.

The likelihood should consume this diagnostic through an explicit coverage
policy. It should not inspect all active data pixels: background pixels can
legitimately map outside a compact source grid. Coverage should be evaluated
on a fixed arc/seed selection, possibly weighted by preliminary parametric
source flux or observed source signal-to-noise.

One aggregate diagnostic is

\[
    C=\frac{\sum_i w_i c_i}{\sum_i w_i}.
\]

A stricter geometric diagnostic uses the signed distance from each seed ray to
the nearest bbox edge:

\[
    m_i=\min\left(
      \beta_{x,i}-x_{\min},
      x_{\max}-\beta_{x,i},
      \beta_{y,i}-y_{\min},
      y_{\max}-\beta_{y,i}
    \right).
\]

Here \(m_i>0\) is inside, \(m_i=0\) is on the boundary, and \(m_i<0\) is
outside. Expressing \(m_i\) in units of \(\Delta\beta\) makes guard margins
portable across grid resolutions.

### Gradient-based inference

For optimization or HMC, a smooth penalty should begin before important rays
reach the numerical edge. For example,

\[
    \log p_{\rm cov}
      =-\lambda_{\rm cov}\sum_i w_i
        \operatorname{softplus}\!\left(
          \frac{m_{\rm guard}-m_i}{\tau}
        \right)^2.
\]

Unlike compact-support interpolation, this signed-distance penalty can retain a
useful gradient when a ray lies well outside the bbox. A guard margin of one or
two source spacings is a reasonable starting point, subject to validation on
representative systems.

### Non-gradient samplers

Nested sampling can use a hard rejection or an extremely low likelihood once
weighted coverage crosses a declared threshold. A single-pixel `any(outside)`
rule is fragile because masks can contain contamination, PSF wings, or isolated
low-significance pixels.

In both cases the coverage term is an explicit source-support prior and should
be reported as such.

## Subpixel integration

When `nsub > 1`, some subpixels of a native image pixel may map inside the
source support and others outside. If outside source brightness is zero, the
native mapping remains the average over **all** subpixels:

\[
    L_{\rm native}
      =\frac{1}{n_{\rm sub}^2}\sum_k L_{{\rm sub},k}.
\]

The denominator must not be changed to the number of valid subpixels; doing so
would amplify the in-bounds contribution and violate image-pixel area
integration. The current subpixel aggregation uses the fixed `nsub ** 2` denominator in
[`_native_source_columns`](../../TinyLensGpu/ForwardSimulation/LensImage/_pixelized_psf.py#L252-L257)
and
[`average_subpixels`](../../TinyLensGpu/ForwardSimulation/LensImage/_pixelized_psf.py#L238-L244).

## Recommended staged design

A practical parametric-to-pixelized pipeline should use the following
separation of concerns:

1. Fit a parametric lens plus source model (Stage A) and build safeguarded
   arc/seed masks (`source_seed_mask` and `source_support_mask`).
2. For macro mass inference (SIE, EPL + shear, etc.), use **inferred dynamic
   source grids** (`fixed_source_bbox=None`, `source_bbox_padding=0.0`,
   `source_bbox_outlier_frac=0.0`) paired with pixel-unit regularization and
   `source_support_mask = source_seed_mask`.
3. Export the reference native PSF-convolved source arc (`adapt_image`) via
   `export_source_package(..., record_adapt_image=True)` and pass it to
   adaptive regularization stages via `adapt_image_kwargs(...)` (whose default
   `use_reference_bbox=False` keeps downstream source grids dynamic).
4. Fixed-mass stages (regularization calibration, lens-light refits) cache
   the inferred grid and mapping automatically without passing
   `fixed_source_bbox`.
5. Keep the mapping finite and linear. Use bilinear (or `cubic_hermite`)
   interpolation inside and zero source contribution outside. Do not clamp,
   extrapolate, renormalize, or insert NaNs.
6. Reserve `fixed_source_bbox` (or `use_reference_bbox=True`) strictly for
   fixed-mass prescribed-frame reconstructions, controlled numerical/autodiff
   checks, or explicitly justified fixed-frame comparisons (e.g., localized
   subhalo comparisons prior to dedicated dynamic-bbox validation), and monitor
   coverage/margin diagnostics whenever a fixed box is used.

## Validation and sensitivity checks

A fixed bbox is safe only if its scientific effect is measured. Recommended
checks include:

- repeat representative fits with posterior envelopes comparable to
  \(2.5R_e\), \(3R_e\), and \(4R_e\), increasing `n` as needed to keep
  \(\Delta\beta\) approximately fixed;
- compare lens-mass posteriors rather than only maximum likelihood;
- verify that significant reconstructed source flux does not accumulate in the
  outer one or two source-node rings;
- monitor the minimum signed margin and weighted coverage of fixed arc/seed
  pixels over posterior samples;
- test elongated, multi-component, and high-Sersic-index sources;
- test mass proposals near known source-scale degeneracies; and
- for gradient-based paths, compare automatic gradients against finite
  differences away from interpolation cell boundaries and inspect optimizer
  recovery from deliberately displaced proposals.

If the lens posterior moves materially when only the conservative bbox extent
changes at fixed source resolution, the bbox is functioning as an active prior
rather than a neutral numerical coordinate frame. That may be acceptable, but
it must be an explicit modeling decision.
