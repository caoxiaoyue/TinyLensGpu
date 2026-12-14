# Adaptive source pixelization and source regularization

**Status:** ready-for-agent
**State:** resolved

> **Completion note.** The [acceptance record](#comments) supersedes the
> planned status in Further Notes. The requirements and historical prototype
> caveats below remain unchanged.

## Problem Statement

A compact, highly magnified source may need many samples across a small bright feature. A uniform source grid with enough nodes to resolve it also spends memory and solve time on faint regions. Under-resolved structure can move the inferred mass slope even when the image residuals appear acceptable.

Changing the grid also changes the meaning of a pixel-unit smoothness penalty. A reference brightness map can further influence the recovered morphology when the prior smooths scaled brightness. Modelers need to control where they represent the source, what they penalize, and how strongly they penalize it. They need to tell numerical convergence apart from recovery of the true lens parameters.

## Solution

Offer MixCDF source pixelization alongside uniform source pixelization. Let either use a fixed or dynamic source grid. Give both a common first-order metric energy default and retain the historical pixel-unit definition. When modelers enable luminosity-weighted regularization, use geometric-mean derivative weighting by default and keep node weighting available explicitly.

A modeler can change the source resolution, brightness projection resolution and image integration accuracy independently. The selected prior must have the same meaning in reconstruction, evidence, differentiation and downstream modeling. Record the choices needed to reproduce a result.

## User Stories

1. As a lens modeler, I want a uniform source grid by default, so that I can fit a source without a brightness reference.
2. As a lens modeler, I want an adaptive source grid informed by the observed arcs, so that bright, multiply sampled regions can receive more nodes at fixed cost in source degrees of freedom.
3. As a lens modeler, I want to use MixCDF with luminosity weighting disabled, so that I can isolate the effect of node placement.
4. As a lens modeler, I want luminosity weighting on a uniform grid, so that I can isolate the effect of the prior.
5. As a lens modeler, I want a dynamic source grid that follows the trial lens, so that I can infer the mass with the grid response included.
6. As a lens modeler, I want to freeze the physical nodes of an adaptive grid at a reference lens, so that I can compare trial lenses on identical source coordinates.
7. As a researcher, I want to vary the concentration and smoothing of the reference distribution, so that I can study sensitivity to grid design.
8. As a researcher, I want to retain pixel-unit regularization, so that I can reproduce earlier inferences and compare coordinate conventions.
9. As a researcher, I want a physical energy on either grid, so that node density alone does not define the intended smoothing measure.
10. As a researcher, I want source-scale normalization, so that a change of source-plane scale alone preserves interior energy at corresponding nodes.
11. As a lens modeler, I want to penalize brightness, gradients or curvature, so that I can choose the order appropriate to the morphology.
12. As a lens modeler, I want local brightness to control smoothness without prescribing the shape of the source, so that a reference error need not directly enter a spatial derivative.
13. As a lens modeler, I want to retain the scaled-brightness prior, so that I can assess the benefit of its morphological preference.
14. As a lens modeler, I want either existing brightness envelope, so that I can study the trade-off between dark-region leakage and faint-wing recovery.
15. As a researcher, I want identical treatment of opposite boundaries, so that reflection of a source does not change its prior energy.
16. As a researcher, I want to coarsen the reference projection independently, so that I can resolve source structure without forcing the prior template to resolve the same scales.
17. As a lens modeler, I want independently adjustable image integration, so that I can identify subpixel sampling errors on fine source grids.
18. As a lens modeler, I want both supported source interpolations, so that comparisons can hold the interpolation family fixed.
19. As a researcher, I want calibrated strength priors for each energy convention, so that a bound on regularization strength does not silently drive the mass inference.
20. As an inference user, I want gradients of the full score with respect to mass and prior parameters, so that gradient-based optimization follows the evaluated objective.
21. As a lens modeler, I want an exact dense reference, so that I can quantify errors in iterative solutions and approximate evidence.
22. As a GPU user, I want matrix-free batched inference, so that adaptive geometry remains usable on large grids.
23. As a lens modeler, I want both non-negative and unconstrained source fits, so that I can compare the effect of positivity.
24. As a lens modeler, I want joint semi-linear inversion with foreground light, so that the source prior can be tested under realistic foreground uncertainty.
25. As a lens modeler, I want potential correction to use the same physical source representation, so that a downstream stage does not silently change my model.
26. As a pipeline user, I want fixed-grid reuse and correct invalidation, so that moving the lens or the prior cannot leave a stale score.
27. As a pipeline user, I want diagnostics and exports to carry the physical grid and prior choices, so that I can interpret a reconstruction and repeat a fit.
28. As a researcher, I want paired injection and recovery studies, so that I can distinguish bias, variance, resolution drift and optimizer effects.

## Implementation Decisions

### Public choices and migration

The following target contract implements ADRs 0004–0006. The baseline used uniform sampling, pixel-unit differences, second order and node weighting. The three changed defaults apply consistently to new calls. Existing arguments that explicitly select an order or a fixed box retain their meaning.

| Choice | Default | Supported alternative or constraint |
| --- | --- | --- |
| `source_grid_type` | `uniform` | `mixture_cdf` |
| Grid update | `dynamic` | `fixed` with explicit reference geometry |
| `regularization_geometry` | `metric_energy` | `pixel` on either grid |
| `regularization_type` | `first-order` | `zero-order` and `second-order` |
| `adaptive_reg_weighting` | `derivative` | `node` |
| `adaptive_reg_envelope` | `asinh` | `pow1` |
| `adaptive_reg_rho` | 0, disabled | Existing fixed and inferred non-negative strengths |
| Brightness projection resolution | Same as source | Independently specified per-axis node count |
| Source interpolation | `bilinear` | `cubic_hermite` |
| Image integration | Keep current library defaults | New MixCDF example uses `nsub=4` and bilinear interpolation |

- Expose model choices through the existing pixelized source and simulator configuration boundaries. Keep grid placement, update mode, prior geometry, order and luminosity weighting independent. Fail explicitly on invalid combinations or missing required data. Never substitute a different prior or use caller-specific defaults.
- Preserve the explicit historical combination of uniform sampling, pixel units, second order and node weighting, with the original envelope, strength, grid update and observation settings. Keep the historical symmetric boundary convention for this path. Do not restore the retired angular option or detached dynamic-box derivatives.
- Audit existing examples and pipelines individually. Pin historical settings for reproduction examples and document intentional migrations. Record resolved choices, reference provenance, grid axes or reproducible reference geometry, masks, projection resolution, interpolation, integration, strength priors and evidence settings in diagnostics and exported results. Document the default changes and how to repeat earlier analyses.

### Source geometry and brightness reference

- Use a static `MixtureCDFConfig` with mixing fraction 0.85, 24 kernels per axis, bandwidth multiplier 1.2, seed signal-to-noise threshold 2 and seed weighting power 2. These are configurable design values outside the sampled parameter vector.
- Use observed, masked arc information. Distribute the positive excess above the signal-to-noise threshold raised to the configured power over the native pixel's seed rays. Preserve its total weight as subpixel sampling changes. Back-project the rays under the relevant mass model. Multiple images contribute through their sampling density.
- Build one smooth normalized mixture CDF per physical axis on the source extent. Mix the brightness-informed CDF with a uniform component, with zero mixing fraction giving uniform sampling. Map rays forward into unit coordinates for interpolation and invert the maps at equally spaced computational nodes to obtain the physical axes. Require finite, strictly increasing nodes and valid endpoints. A zero total usable seed weight must have documented, tested handling without invalid normalization.
- Preserve the square node array, fixed topology, local interpolation and physical coordinate orientation. Use physical axes for spacing, reconstruction outputs and downstream source derivatives. Keep seed selection, pre-PSF source support and fitted detector mask distinct.
- A dynamic source grid differentiates through ray tracing, extent, density estimates, mappings, physical spacings and all dependent prior terms. A fixed source grid freezes physical nodes and the associated coordinate map. A fixed box alone cannot identify a fixed MixCDF grid. Trial rays still move, and a fixed grid alone does not freeze luminosity weights.
- Retain reference normalization, envelope definitions and the meaning of the node amplitude factor \(d_i\). If a separate projection resolution is supplied, project the normalized reference on that grid using the same coordinate map, then interpolate the projected brightness in computational coordinates before applying the envelope. Equal resolutions must reproduce the direct projection. A zero strength removes luminosity weighting without disabling adaptive source pixelization.

### Prior definition

Let \(s\) denote physical surface brightness, \(L^2=L_x L_y\) the area of the physical grid extent, and \(m\) the order. Use the quadratic-form convention \(E=s^\top R s\), with a factor of one half in the Gaussian negative log density. Include global strength \(\lambda\) exactly once. For metric energy the unweighted interior is

\[
 E_m=\lambda L^{2m-2}\int_\Omega \mathcal D_m(s)\,dA,\qquad
 \mathcal D_0=s^2,\quad
 \mathcal D_1=s_x^2+s_y^2,\quad
 \mathcal D_2=s_{xx}^2+s_{yy}^2 .
\]

- Use factors \(L^{-2},1,L^2\) respectively. No mixed second derivative or reference-resolution multiplier enters the energy. Do not tune a constant to reproduce pixel-unit strengths.
- On either axis let \(h_i=x_{i+1}-x_i\) and \(b_i=(h_{i-1}+h_i)/2\), with half the adjacent interval at endpoints. Use products of control widths for nodal areas. Integrate each first difference divided by its interval over that interval times the transverse control width. Square the derivative before applying its area. The resulting horizontal squared-difference coefficient is \(b^y_j/h^x_i\).
- At interior nodes use the difference of neighboring physical slopes divided by the local control width for each pure second derivative. Integrate its square with the nodal area. Apply the same rule after exchanging axes. Pixel-unit regularization keeps the historical unit-index stencils and measures.
- Node weighting evaluates the base energy on \(Ds\), where \(D=\operatorname{diag}(d_i)\). Derivative weighting evaluates each difference on \(s\) and multiplies its squared penalty by the geometric mean of the participating local strengths \(a_i=d_i^2\). For one, two and three nodes this gives \(a_i\), \(\sqrt{a_i a_j}\) and \((a_i a_j a_k)^{1/3}\). Keep these factors separate from geometry. Zero-order weighting agrees exactly between the two choices.
- Treat symmetric anchors separately from area integration. Retain the identity-only zero-order base in pixel units. For first order anchor both endpoint values along each axis. For second order also anchor the first difference at each end. Count contributions from both axes at corners. Apply the same weighting rule to each anchor according to its own participating nodes. Preserve the distinction between endpoint differences of scaled brightness and weighted differences of physical brightness.
- Calibrate and document the relative boundary strength and the default log-strength prior ranges by order and geometry. Check for prior clipping and stage-transfer errors. The former prototype's fixed factor of \(1/39^2\) for second-order interior energy is excluded. Keeping anchors unchanged while removing it can alter the shape of the prior as well as its overall strength.

### Inversion, evidence and derivatives

- Share physical axes, projected brightness and weighted difference semantics between dense matrices and matrix-free actions. Keep the dense Cholesky reference and dense NNLS, plus operator PCG, PNPG and Schur APG under their existing constraints. Preserve physical source output, positivity and joint lens-light amplitudes.
- In scaled coordinates \(z=Ds\), use the transformed design \(FD^{-1}\) and precision \(D^{-1}RD^{-1}\). For derivative weighting the transformed prior generally still depends on brightness. Validate regularization energies, both determinants, normalization and gradients against the same physical objective. An algebraic determinant cancellation does not make a changing prior static.
- Cover exact evidence and existing SLQ, Overlap, block and evidence-floor paths, including accelerated variants where applicable. Preserve their documented estimator semantics. Keep GMG, block and block-Schur preconditioning consistent with the active operator. Numerical damping must not change the physical prior. Retain the joint cross-curvature and unit-amplitude lens-light basis contracts of ADRs 0001 and 0002.
- Reuse only quantities whose dependencies remain fixed. Test mass, reference, geometry, projection, strength and envelope changes independently. Preserve valid static fast paths. Keep operator runs matrix-free with JAX JIT, batching, GPU execution and gradients through all moving terms. Extend the same source model to joint inversion and supported potential-correction workflows.

## Testing Decisions

Use the public dense and operator image probability models on shared observations as the primary comparison. Exercise the source model and regularization actions directly where an end-to-end score could hide a compensating error. Extend existing source-grid, symmetric precision, congruence, PSF support, interpolation evidence, joint inversion, SLQ and Overlap comparisons. Assert externally observable coordinates, actions, solutions, scores and gradients. Avoid assertions about private call order or internal array layouts.

| Phase | Acceptance evidence |
| --- | --- |
| 0. Design | Glossary, decisions, compatibility baseline and prototype limitations are recorded. |
| 1. Prior | Independent difference sums agree with quadratic forms for all orders, both weights and both geometries. Verify symmetry, positive definiteness with anchors, reflection, edge and corner counting, zero-order equivalence and zero-strength reduction. Constant physical brightness has zero interior derivative penalty for positive orders even with varying weights. |
| 2. Geometry | Test uniform and concentrated distributions, sparse or empty seeds, masks, monotonicity, inverse round trips, and fixed versus dynamic behavior. Verify linear slopes and quadratic curvature on non-uniform axes. Test coordinate rescaling at corresponding brightness samples with fixed weights separately from grid refinement. |
| 3. Dense | Compare independent small-system solves and log determinants in physical and scaled variables. Check reconstruction, residuals, penalty, normalization and total score separately. Compare automatic derivatives in mass, log strength and luminosity strength with finite differences at smooth points and one-sided checks at parameter boundaries. Exercise both interpolations and high strength. |
| 4. Operator | Compare operator actions and converged solutions with dense references under matching constraints. Evaluate positivity, convergence criteria, estimator error and gradient error at documented budgets and seeds. Compare warm and cold evaluations after changing each dependency. Include float32 stress and float64 references. |
| 5. Integration | Exercise source-only and joint inversions, fixed and dynamic geometry, potential correction, staged transfer, physical exports, explicit historical replay and new defaults. Verify that loading an earlier configuration cannot silently reinterpret its prior. |
| 6. Qualification | Report compilation separately from synchronized steady-state timings, memory, batch scaling, iterative convergence and dynamic determinant cost on named GPUs. Quantify numerical and scientific errors against recorded baselines and justify tolerances by precision and estimator. |
| 7. Delivery | Update examples, usage, API and migration guidance, publish reproducible qualification records with configuration and limitations, and verify the repository in isolation without disposable prototypes. |

For scientific qualification use paired noise draws, a separate replication set and noiseless controls. Include compact and extended morphologies, source offsets, several true mass slopes and signal-to-noise levels. Compare uniform and MixCDF grids, pixel and metric energies, orders, weighting choices and projection resolutions. Include the shipped bilinear example at four subpixels per axis, higher integration orders, cubic Hermite, and matched versus truncated support. Refit nuisance parameters under the same rules and record starts, bounds, convergence failures and foreground treatment.

Report signed slope bias relative to each truth, RMSE, paired resolution drift and uncertainty, source peak and aperture flux, dark-region leakage and residuals. Distinguish changes in the peak of a profiled score from posterior calibration. Report any remaining biases. Resolution stability alone cannot establish accuracy.

## Out of Scope

- Triangulated, Voronoi and conditional two-dimensional CDF grids.
- Sampling the MixCDF design parameters, detaching dynamic grid gradients or reviving angular regularization.
- A separate center-weighting option, mixed spatial second derivatives or reference-resolution strength matching.
- Changing the global interpolation or image integration defaults, an empirical universal slope correction, or a guarantee of unbiased mass inference.

## Further Notes

The approved defaults change the scientific model. This record describes planned behavior. Historical prototype results motivate the choices and supply comparison cases only. In particular, the former second-order normalization, boundary treatment and interpolation settings differ from the release target. Requalify the complete configuration before making performance or accuracy claims.

## Comments

Resolved on `integration/adaptive-source-pixelization` through `a7e3a74`.
All 25 [implementation tickets](issues/) are resolved with 93 checked
acceptance criteria. The [phase evidence](../../docs/validation/adaptive-source-release.md#evidence-by-phase)
covers design through qualification, including estimator errors and
recovery limits. Delivery includes the [example and migration guide](../../docs/guides/adaptive-source.md)
and [replay instructions](../../docs/guides/pixelized-replay.md).

The [final integration verification](../../docs/validation/adaptive-source-release.md#final-integration-verification)
records the archive commands and results. At `50b5898`, 549 of 550 selected
cases passed. After the calibration fixture correction, the failed case
passed within the 27-case CPU and GPU reruns at `a7e3a74`.
