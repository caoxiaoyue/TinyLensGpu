# Differentiable sparse unstructured source pixelization

**Status:** ready-for-agent
**State:** resolved

## Problem Statement

I want to infer a lens mass model from high-resolution images while reconstructing a source with compact knots, faint extended emission or widely separated components. A uniform source grid spends resolution across the whole field. MixCDF can refine entire coordinate strips when the constraints are localized in two dimensions. Dense response and curvature matrices limit the number of rays and source nodes I can fit on a GPU. I need gradients through the motion of the source nodes as well as through the inversion, and I need to know when geometry, solver error or a prior is affecting the mass inference.

## Solution

Offer unstructured source pixelization alongside uniform and MixCDF source pixelization. Back-project reproducible image-plane anchors to obtain magnification-based sampling by default. Optionally concentrate anchors using a reference image or weights. Reconstruct surface brightness with compact moving least squares (MLS), use a physically normalized sparse prior and expose the same result through dense and matrix-free inference. Let users compare the small dense reference with scalable GPU execution, optimize mass parameters by automatic differentiation and export the native reconstruction.

## User Stories

1. As a lens modeler, I want to specify a total node count so that I can budget arbitrary numbers of source degrees of freedom.
2. As an existing user, I want my square-grid constructors and inference workflows preserved so that I can compare models without migrating old analyses.
3. As a modeler, I want uniform image-plane sampling so that magnification can allocate resolution without a pilot fit or source-center assumption.
4. As an observer, I want brightness and signal-to-noise weighting separately so that varying noise does not silently redefine my intended sampling.
5. As a researcher, I want custom placement weights so that I can investigate alternative sampling strategies.
6. As a modeler, I want to mix uniform and weighted sampling so that faint arcs retain representation.
7. As an observer, I want independent fit, seed and rendering masks so that I can restrict anchor placement without suppressing PSF contributions.
8. As a numerical analyst, I want identical anchors when I change subpixel integration so that I can isolate integration error.
9. As a researcher, I want to supply image-plane anchors so that I can replay a dynamic source grid.
10. As a modeler, I want to freeze reference source coordinates so that I can isolate the effect of node motion.
11. As a lens modeler, I want the default dynamic source grid to follow every mass proposal so that gradients include node motion.
12. As a researcher, I want coincident nodes preserved so that multiple images do not change the fitted dimension.
13. As a modeler, I want linear MLS so that local slopes can be represented on irregular samples.
14. As a user of nonnegative inversion, I want normalized zeroth-order interpolation so that nonnegative coefficients imply nonnegative rendered source brightness.
15. As an observer, I want gaps in sampling distinguished from zero emission so that faint bridges between knots remain recoverable.
16. As a GPU user, I want bounded local storage so that I can fit high-resolution scenes on one GPU.
17. As a sampler user, I want overflow distinguished from bad physical parameters so that capacity limits cannot silently truncate my posterior.
18. As a scientist, I want source node areas in the prior so that locally increasing resolution does not simply multiply the penalty.
19. As a scientist, I want source-scale normalization so that a coordinate dilation alone preserves the interior energy.
20. As a modeler, I want proper priors on disconnected regions so that I can compute a finite prior determinant.
21. As a modeler, I want separate references for placement and luminosity-weighted regularization so that I can vary either effect independently.
22. As a researcher, I want both derivative and node weighting so that I can compare the physical assumptions of those priors.
23. As an inference user, I want an explicit strength prior so that calibration choices are reproducible.
24. As a scientist, I want a dense reference solve so that I can measure approximation error in the operator backend.
25. As a GPU user, I want matrix-free preconditioned solves so that the inversion avoids quadratic storage.
26. As an observer, I want joint semi-linear inversion so that foreground light uncertainty enters the source fit.
27. As a modeler, I want constrained and unconstrained solvers so that I can test sensitivity to positivity assumptions.
28. As a sampler user, I want fixed stochastic probes so that changing probes does not drive likelihood differences between proposals.
29. As a researcher, I want evidence gradients through both determinants so that the mass dependence of the prior is included.
30. As an optimizer user, I want a JIT-compiled scalar likelihood and reverse-mode gradients so that I can fit mass and prior parameters together.
31. As a researcher, I want FP32 and FP64 comparisons on identical inputs so that I can distinguish precision loss from finite-difference error.
32. As a user, I want separate solver, evidence and gradient diagnostics so that a determinant failure does not erase a valid reconstruction.
33. As an analyst, I want node coordinates, areas and coefficients together so that I can interpret the native result without assuming a square raster.
34. As an analyst, I want arbitrary coordinate queries and a validity-aware raster so that I can compare reconstructions at a common resolution.
35. As an observer, I want continuous maps, native node plots and overlays so that I can inspect sampling and source morphology together.
36. As a collaborator, I want a self-describing FITS export so that I can reproduce the interpolation and distinguish missing coverage from darkness.
37. As a new user, I want reproducible simulated examples so that I can run an inversion and optimize a lens without private data.
38. As a scientist, I want paired recovery studies so that I can assess lens slope bias, source recovery and sensitivity to resolution.
39. As a GPU user, I want synchronized runtime and memory measurements so that I can choose a feasible configuration.

## Implementation Decisions

### Public model and geometry

- Extend PixelizedSourceModel with source_grid_type="unstructured" and a total n_nodes. Keep n for square grids. Reject ambiguous counts, incompatible grid options and conflicting geometry inputs. Preserve existing Uniform and MixCDF defaults and behavior.
- Expose an immutable UnstructuredConfig for placement, mixing_fraction, power, snr_threshold, seed, mls_order, bandwidth_scale, reg_bandwidth_scale, max_neighbors, max_reg_neighbors and chunk_size. Keep physical prior parameters on the source model. Use existing precision controls.
- Build image-plane anchors once with deterministic weighted centroidal Voronoi placement and Lloyd relaxation. CPU setup is allowed. Correct for the difference between the CVT objective density and achieved sampling density. Neither forward nsub nor a pilot SIS determines automatic placement.
- Over N eligible equal-area pixels target probability (1−α)/N + α wᵢ/Σw. Uniform uses unit weights even with varying noise. Brightness uses max(I,0)^p, SNR uses max(I/σ−t,0)^p and custom uses source_seed_weights. Require finite nonnegative weights and positive finite noise where used. Accept α in [0,1], starting at 0.8 for brightness and SNR pending calibration. Zero total weight falls back to uniform image-plane sampling.
- Use source_seed_image for image-based placement, falling back to adapt_image. Regularization uses adapt_image independently. Its presence alone never switches on placement weighting. Preserve the native fit mask, source_seed_mask subset and pre-PSF image-plane source_support_mask semantics. PSF-only halo pixels do not automatically seed nodes.
- Default to dynamic back-projection of fixed anchors. Accept image_plane_anchors in (x,y) order or fixed_source_grid with UnstructuredGrid nodes, each replacing automatic placement. Allow a reference projection to be frozen. Preserve distinct coincident nodes. In fixed mode rays still follow the lens.

### Forward simulation and sparsity

- Use compact Wendland C² weights φ(r)=max(1−r,0)⁴(4r+1). Default to local linear MLS with dimensionless coordinates, a slope-only ridge and constant reproduction. Offer normalized order zero. Linear MLS admits signed weights. Constrained nodes imply nonnegative interpolated brightness only at order zero. Preserve linearity without clipping.
- Estimate continuous density in a larger envelope, then adjust physical support smoothly, expanding in sparse areas. Scale radii with source coordinates and differentiate through them. Neighbor rank cannot set the physical bandwidth. Require reliable normalization for every required subray, including PSF halo rays. Report insufficient coverage. Never turn weak sampling into brightness attenuation or an inferred source boundary.
- Use spatial bins, sorted local candidates, chunked queries and static-width gather/scatter tables. Separate interpolation and regularization radii and capacities. Check initial and runtime candidate and active capacities. Increasing sufficient storage must preserve predictions and derivatives. Never silently truncate. Avoid global ray-by-node and node-by-node distances, dense lens maps, response, curvature and prior matrices in operator execution.

### Source prior

- Follow ADRs 0005, 0006 and 0008. Start with smooth compact KDE area estimation. Calibrate using known fields, including boundary, coincident and nonuniform cases. Zeroth order uses Σ Aᵢsᵢ²/Σ Aᵢ with positive source node areas. Default first order targets the integral of squared physical gradient plus a calibrated weak dimensionless multiple of zeroth order. Include this term in both solve and prior normalization.
- Compare area-integrated MLS gradients with a weighted graph Laplacian under the same data and geometry. Prefer convergence, absence of spurious modes and reliable mass recovery. Break comparable scientific results by resource cost. Expose the validated winner initially. Record evidence and limitations if neither qualifies.
- Retain derivative weighting by default and optional node weighting, adaptive_reg_rho, projection controls and existing envelopes. Preserve geometric-mean derivative semantics for participating strengths. Validate how multi-node rows aggregate strengths as support changes. Keep luminosity weights distinct from physical integration measures. Test all four combinations of brightness-based placement on/off and luminosity weighting on/off.
- Preserve user-specified log_lambda_reg priors. Start calibration with a uniform prior on natural log strength corresponding to linear strengths 10⁻³ through 10⁵. Check boundary clipping before settling defaults.

### Inversion, differentiation and diagnostics

- Both probability models share node ordering, interpolation, prior and PSF semantics. Dense defaults to Cholesky and optionally NNLS. Operator defaults to PCG and optionally PNPG. Both support source-only and joint semi-linear inversion with unit-amplitude lens-light bases and separate positive lens-light precision per ADRs 0001 and 0002. Keep full cross-curvature and block-Schur coupling. Compare Jacobi and spatial block Jacobi for the source solve. Preconditioning cannot modify the physical objective.
- For whitened response F, prior precision R including strength, and curvature A=FᵀF+R, minus twice log evidence includes squared whitened residual, prior energy, logdet A minus logdet R and the existing likelihood normalization. Include joint terms consistently. Dense uses exact determinants. Operator uses stochastic Lanczos quadrature (SLQ), fixed configurable seed, probe count and depth, shared probes for compatible source terms and the joint Schur correction. Constrained scores use the unconstrained curvature approximation and must be labeled accordingly.
- Support JAX JIT and first-order reverse mode through the public likelihood, including mass-dependent coordinates, radii, areas, interpolation, luminosity weights and both determinants. Use implicit differentiation for iterative solves and check active-set stability for constrained gradients.
- Reject bad construction inputs. Distinguish invalid coverage, capacity overflow, solver failure, evidence failure and invalid gradients. Preserve a valid reconstruction on evidence-only failure. Report capacity failures separately and resize for the intended prior before inference. Expose inexpensive grid_diagnostics scalars for counts, coverage, neighbor use and area statistics. Detailed maps are opt-in.

### Results and delivery

- Extend InversionResult with an unstructured source_grid holding aligned (N,2) coordinates and N areas alongside flat source_pixels. Preserve model_image, log_evidence, lens_amplitudes and solver_info. A source_bbox describes extent only. Offer evaluate_source and rasterize_source across all three families using native interpolation, with NaN or explicit validity for unsupported queries.
- Default to raster plots with transparent invalid regions. Provide native scatter, node and caustic overlays and density, radius, area, neighbor and coverage diagnostics. Keep FITS outside inversion kernels. Preserve units, coordinate conventions, interpolation metadata and SOURCE_NODES (X, Y, INTENSITY, AREA). Optionally include SOURCE_IMAGE with SOURCE_VALID and IMAGE_ANCHORS.
- Deliver eight phases covering geometry, sparse mapping, prior candidates, dense inference, operator inference, constrained and joint inference, user workflows, then qualification and default selection. Carry both prior candidates through paired evaluation before selecting one.

## Testing Decisions

- Primary acceptance exercises the dense and operator evaluate() methods, InversionResult and public likelihood on the same observations. Assert scientific outputs, shape and coordinate contracts, errors and gradients. Avoid tests tied to private helper names, bucket layout or iteration order. Use focused mathematical checks only where public outputs cannot isolate an invariant. Exercise user workflows and file round trips at their public boundaries.
- Follow existing dynamic MixCDF, nonuniform energy, dynamic SLQ, matrix-free source, joint positivity and pixelized replay regressions. Extend the established adaptive resource measurements, source recovery studies and strength calibration practices. Keep library correctness, example assembly and timing in separate suites and processes. Preserve existing grid regressions and validate in an isolated checkout without disposable experiments.
- Use independent full-node interpolation and small explicit matrices as references. For well-conditioned FP64 problems target relative discrepancies ≤1e-10 for weight sums, constant reproduction, sparse mapping and adjoint identities, ≤1e-9 for prior action, ≤1e-5 for converged PCG versus Cholesky sources and ≤1e-8 for source-scale energy invariance. Use absolute tolerances near zero. Under coordinate dilation by κ verify areas scale by κ² while interpolation, energies, prior precision and prior log determinant are invariant. Exercise invalid and degenerate cases separately.
- Compare FP64 AD to step-converged central differences below 1e-4 relative error. Target median relative gradient difference below 1% and direction cosine above 0.999 for informative FP32 versus FP64 gradients with identical data, anchors, parameters and probes. Check Einstein radius, EPL slope, ellipticity, center, shear, log strength and luminosity dependence. Cross support and bin boundaries and approach coincident nodes. Verify fixed-probe derivatives separately from convergence of SLQ values, differences and gradients against exact determinants.
- Generate seeded extended and compact Sérsic, separated pair, multiple clumps, bright core with faint emission and caustic-crossing scenes. Include SIS and SIE with shear and EPL with shear and parametric lens light, PSF, noise, masks and subpixel integration. Compare uniform and MixCDF cubic Hermite against both unstructured placement modes with paired noise realizations, varied starts, resolutions and signal levels. Compare at equal degrees of freedom, similar runtime and similar reconstruction quality. Report slope and Einstein radius bias, recovery scatter, image residuals, source errors, total and local flux, peaks, prior clipping, evidence drift and optimizer success. Record failures and uncertainty.
- Benchmark square sides and node counts of 128/500, 256/2000, 512/5000, 1024/10000 and 2048/20000. Require valid operator evidence and gradients at 2048² with 20,000 nodes on one 24 GB GPU. Treat 4096² with 50,000 nodes as stress only. Record hardware, software, dtype, PSF, fit and halo masks, nsub, effective rays, capacities, compilation, synchronized warm forward and value-and-gradient times, peak memory, iterations and SLQ cost. Check parameter-only changes avoid recompilation.
- Demonstrate both placement modes, regenerable mocks, single-step inversion, JIT likelihood with L-BFGS-B lens optimization, joint lens light and native FITS export. Require actual objective improvement and parameter recovery checks alongside solver status.

## Out of Scope

Dynamic triangulation, explicit Voronoi source reconstruction, all-pairs Gaussian MLS, quadratic MLS, scattered second derivatives, Schur APG, overlap or block determinant approximations for this grid, algebraic multigrid, Hessians, independent mixed-precision controls and real-observation qualification. Existing grid capabilities remain available.

## Further Notes

ADRs 0007 and 0008 record the architecture and prior principles. The agreed numerical targets apply to the stated configurations. Earlier exploratory results motivate the design and do not establish release performance. Record the selected CVT correction, mixing, radii, areas, slope stabilization, prior discretization and damping, luminosity aggregation, preconditioning, strength range, SLQ budget and capacities with reproducible qualification evidence. Keep the spec open until the dependent implementation and verification records are resolved.

## Comments

Reviewed all [30 tickets](README.md#delivery-order) through `a29b4be`.
All are resolved, with verification recorded for 61 acceptance criteria
covering all 39 stories. [Ticket 30](issues/30-release.md) resolved the
[qualification decision](../../docs/validation/unstructured-release.md)
in `d7d5b71` under the fallback for cases where neither prior qualifies.
**Unstructured inference remains experimental. There is no first-order
default.** Users must explicitly select graph or MLS for first order.

The [rechecks](experiments/release/review.md) after `e6ef8ec` passed
296 unstructured core tests and four demo tests in isolated runs.
On the 2048² SIS with 20,000 supplied anchors and one 24 GiB RTX 3090,
graph produced finite evidence and gradients. MLS exhausted 400 PCG
iterations. Both FP32 operators missed the EPL gradient targets at
constructor settings. Coverage gaps, strength clipping and slope bias
remain unresolved in the recovery studies. The [wider suites](experiments/release/suites.md)
still have reproduced legacy failures and missing example dependencies.
