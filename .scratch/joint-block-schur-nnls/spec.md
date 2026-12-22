# Mixed-precision block-Schur NNLS for dense joint semi-linear inversion

**Status:** ready-for-agent
**State:** resolved

All 18 tickets resolved. See the [release verification and limitations](../../docs/validation/joint-release.md) and [numerical, timing and sampling report](../../docs/validation/joint-nnls.md).

## Problem Statement

When I fit pixelized lensed-source intensities and many parametric lens-light intensities together, the PSF can make Gaussian columns nearly indistinguishable. Forming their normal matrix in FP32 can destroy positive definiteness before NNLS starts. Promoting the damaged matrix later cannot recover that information. I need reliable, differentiable likelihoods and reconstructions during GPU sampling without globally enabling double precision, strengthening my prior, dropping components or fitting the lens light separately.

## Solution

Keep the existing dense NNLS workflow. Automatically select a mixed-precision CUDA solver for eligible joint fits, let users force either algorithm, and retain compatible existing behavior elsewhere. Preserve the coupled model and the established full-determinant score. Apply higher precision where lens-light columns are sensitive, reuse the large source solve, and verify both sets of non-negative intensities before accepting a proposal. Make source projection faster independently of the solver.

## User Stories

1. As a lens modeler, I want one joint fit, so that the source and foreground can explain overlapping light without a subtraction step.
2. As an MGE user, I want every Gaussian amplitude fitted independently, so that nearly coincident profiles do not force a simpler physical model.
3. As a Sérsic user, I want the same solver for non-Gaussian and mixed bases, so that solver choice does not dictate the lens-light family.
4. As a modeler, I want the original non-negative intensity constraints preserved, so that whitening cannot admit unphysical light.
5. As a scientist, I want my source and lens-light priors unchanged, so that numerical stabilization does not change inference.
6. As a scientist, I want the full curvature determinant even at a constrained solution, so that scores remain comparable with the existing convention.
7. As an existing user, I want eligible NNLS models accelerated automatically, so that I need not rewrite a modeling script.
8. As an existing user, I want the unconstrained default retained, so that an upgrade does not change my choice of estimator.
9. As a developer, I want independent algorithm and backend controls, so that I can reproduce old results and isolate performance changes.
10. As a CPU user, I want the existing compatible solver, so that CUDA is not required to import or use the library.
11. As an FP64 user, I want my precision respected, so that an automatic optimization cannot silently downcast my inputs.
12. As a GPU user, I want local double precision without global JAX x64, so that source calculations retain FP32 throughput.
13. As an MGE user, I want variable centers, shapes, widths and component counts, so that the demonstration geometry is not a restriction.
14. As an observer, I want different PSFs, margins and subpixel integration factors supported, so that I can model my own images.
15. As a source modeler, I want different grid sizes supported, so that I can study resolution dependence.
16. As a source-only user, I want the independent projection speedup, so that I benefit without adopting a joint solver.
17. As a sampling user, I want scalar and batched JIT likelihoods, so that I can evaluate proposals efficiently and independently of their order.
18. As a sampling user, I want compensated host scores, so that small likelihood differences survive the last addition.
19. As a gradient user, I want first-order forward and reverse derivatives, so that I can differentiate scores and reconstructions on smooth branches.
20. As a modeler, I want source, foreground and total reconstructions consistent with the score, so that residual diagnostics describe the same fit.
21. As a user forcing a solver, I want an actionable error for unsupported inputs, so that I know what actually ran.
22. As a researcher, I want failed proposals identifiable and rejected, so that nonconvergence cannot masquerade as a valid likelihood.
23. As a maintainer, I want independent numerical references and reproducible difficult inputs, so that I can detect regressions without the prototype.
24. As a performance reviewer, I want matched full-likelihood benchmarks, so that projection gains are not attributed to NNLS.
25. As a new user, I want a runnable end-to-end MGE example, so that I can sample, reconstruct and plot with the supported API.

## Implementation Decisions

- Extend `FastNNLSOptions` compatibly with `algorithm`: `auto` by default, `block_schur` to require the new solver, `standard` for existing NNLS. Preserve existing option meanings and positional compatibility. Keep `backend` independent (`auto`, `cuda`, `jax`). This applies to dense `PixelizedImageProbModel` with `solver_type` set to `nnls`; do not change the `cholesky` default, legacy `jaxnnls`, parametric-only or operator solver contracts.
- Check eligibility before execution for both optimized scoring and diagnostic reconstruction. The new solver requires compatible JIT CUDA execution, FP32 inputs, 1–8192 source variables **plus** 1–64 lens-light columns, and supported dense model features. Check device, build, shape, dtype and model capabilities separately from renderer and projection eligibility. Do not inherit a combined 8192-variable limit for the new algorithm. Keep unsupported layouts, including unqualified unstructured configurations, on their existing compatible routes.
- In automatic mode use the existing compatible route when ineligible, honoring explicit backend constraints. Source-only problems retain their solver. A forced incompatible algorithm or backend must fail clearly before solving, including forced block-Schur with JAX, FP64 inputs or excess columns. Never silently downcast; allow explicit FP32 selection through the likelihood interface. Do not mutate global JAX precision.
- Preserve static unit-amplitude lens-light bases and positive `lens_light_regularization` (default 1e-6). For noise-whitened source and lens-light designs F and L, data y, source precision P including its strength, and lens-light precision ε, minimize ½‖Fs + La − y‖² + ½sᵀPs + ½ε‖a‖² over s ≥ 0 and a ≥ 0. Preserve existing grid, arc mask, source scaling, priors, normalization, position terms and full-dimensional curvature and prior determinants. Neither a reduced free-set determinant nor a new truncated-Gaussian evidence formula is acceptable.
- Route original weighted columns into the joint solver **before** FP32 Gram assembly. Form and factor LᵀL + εI in local FP64, whiten with the triangular factor, retain source–lens-light cross-curvature and impose constraints on original amplitudes, not whitened coordinates. Keep ray tracing, source matrices and large dense operations FP32. Reuse one full source elimination per proposal across active-set changes. Solve the small coupled lens-light NNLS in FP64, recover the source and compute the complete determinant by block factorization. Re-evaluate physical energies in original coordinates.
- Port validated active-set prediction, dynamic work sizes, switching between zero and free principal blocks, signed incremental updates, provably redundant bound checks, fused CUDA operations and register reuse. Predictions are hints only. Preserve conservative direct corrections and pivot safeguards. Check all variables, finite values, primal/dual feasibility, complementarity and gap before success. Do not loosen tolerances to reach timing targets.
- Separate generalized high-precision Gaussian rendering from the generic solver. Retain low-order information through whitening; support variable group sizes, widths, centers, ellipticities, PSFs, boundaries and subpixel sampling without assuming two equal groups or a fixed parameter order. Respect physical normalization and existing PSF conventions. Use standard rendering for other bases, including in mixed fits.
- Independently qualify fixed-order source projection with zero PSF block skipping. Enable it by default for eligible joint and source-only configurations after value and derivative parity; otherwise preserve the existing projection. Do not change the physical image support or interpolation rule.
- Support JIT, scalar evaluation, `vmap` and first-order JVP/VJP of the score and reconstruction. Differentiate the locally free solution, original energy and full determinant, including geometry and regularization dependencies. Document branch-local behavior at active-set and grid transitions. Validate MGE-specific coincidence handling separately rather than applying it indiscriminately to other bases.
- Keep the JAX mixed-precision likelihood FP32. Preserve score and low-order correction separately until compatible CPU sampling adapters combine them in FP64 by default, then add the position contribution exactly once. Support scalar and batched proposals without a global x64 requirement. This is not an end-to-end FP64 solve.
- Distinguish unsupported configuration from numerical failure. After internal robust correction is exhausted, expose invalid status and failure diagnostics in reconstruction and reject the proposal with negative infinity at the sampling boundary. Never silently switch algorithms after a numerical failure or return an apparently successful fit. Isolate failures within a batch.
- Package the joint implementation as a separate fast-NNLS submodule using existing lazy CUDA compilation, caching and JAX FFI infrastructure. Include all kernel sources in distributions. Keep rendering and projection independent. Maintain an independent NumPy/SciPy FP64 validation reference, not a second production implementation.
- Update the existing MGE example rather than duplicating it. Demonstrate the FP32 workflow without requiring global x64, sampling, reconstruction and plotting. Document selection, limitations, precision, diagnostics, algorithm and benchmark reproduction. Deliver and verify in stages with separate commits.

## Testing Decisions

- **Primary seam:** construct `PixelizedImageProbModel` through its existing public options. Compare its callable score, `evaluate_with_diagnostics` and `reconstruct_component_images` on the same proposals. Assert observable scores, intensities, images, validity, derivatives and compatibility, not kernel launches, pivot sequences or private buffer layouts. Follow existing dense pixelized inversion, fast NNLS and fast NNLS derivative tests.
- **Sampling boundary:** use `make_likelihood` and the existing host sampling adapter where the model alone cannot demonstrate compensated summation, position accounting or invalid-proposal handling. Verify cancellation-sensitive scores against an independent high-precision sum, scalar/batch agreement, mixed valid/invalid batches and explicit dtype selection. Run at least one complete Nautilus fit through the maintained MGE example, including reconstruction and plots; record configuration, seed, calls, corrections and failures.
- Independently assemble FP64 designs and the full regularized system from original inputs, not promoted FP32 normal equations. Check objective, non-negativity, scaled KKT residuals, gap, full log determinant, component images and final score. Compare identifiable intensities directly; for nearly indistinguishable bases also check predictions and optimality rather than demanding identical active sets. Fix and record precision-aware tolerances before qualification; report worst errors and failures.
- Regenerate all nine original difficult cases (three mass/regularization settings by three foreground separations) and all 51,712 stress proposals (49,152 across eight 30×30 regimes plus 2,560 at 50×50). Require all to pass validity and optimality checks. Preserve generators, parameters, seeds and coverage records independently of disposable experiments. Include weak regularization, near-coincident and coincident bases, and sparse and large zero sets.
- Cover 20×20, 30×30, 40×40, 50×50 and 60×60 grids; 1, 10, 20, 40 and 64 foreground columns; Gaussian, Sérsic and mixed bases; varied geometry, PSFs and subpixel factors. Verify eligibility at and beyond both dimension limits, CPU/JAX and FP64 behavior, explicit selection errors and unchanged default/legacy paths. Verify source-only and joint projection parity separately.
- Compare first-order score and reconstruction derivatives with independent directional differences on smooth branches and check forward/reverse agreement, including dynamic grids, lens-light geometry and regularization. Exercise transitions separately without asserting a unique derivative at a kink. Compare scalar, reordered and batched results at batch sizes 1, 4, 8 and 16.
- Follow the dense NNLS benchmark pattern. Warm up JIT, synchronize device work and interleave matched measurements of source-only, standard joint and block-Schur joint full likelihoods. Use the same GPU, precision, proposal set, projection, grid, PSF and batch size. Report validity alongside per-proposal times, tail latency and projection-only timings. For the representative 30×30 source, 40-component double-MGE posterior workload, require joint/source-only time ≤1.5× at the stated batch sizes; ≤1.3× is aspirational. Do not require this ratio for every hard input or compare against a slower projection to claim success.
- Keep routine core regressions, large stress runs, example assembly and timing benchmarks separate; run core, example and benchmark suites in separate processes. Verify installation, compilation and representative execution from an isolated distribution without local experiment files. Record hardware, versions, commands and results. No regressions in unaffected supported workflows.

## Out of Scope

- Changing priors, merging components, relaxing non-negativity, changing the evidence convention or resolving its possible preference for particular MGE geometries.
- Replacing pure-source NNLS, adding an operator backend, a production JAX block-Schur implementation or a fully FP64 CUDA solver.
- More than 64 foreground columns or 8192 source variables on the new path, second derivatives, multi-band qualification, and unvalidated experimental optimizations.

## Further Notes

The prototype established feasibility on a simulated EPL plus external shear lens with a dynamic 30×30 MixCDF source grid, two groups of 20 Gaussians, 4×4 subpixel integration and a 21×21 PSF. Its stress results and timing are historical evidence, not acceptance of the integrated library or a guarantee for observed data. Requalify against an equally optimized source-only baseline.

Delivery order: solver and independent reference; active-set and CUDA optimizations; generalized Gaussian rendering; ordered projection; public model integration; differentiation, batching and compensated sampling; numerical and performance qualification; example, documentation and clean installation. Correctness and stability take precedence over speed and implementation simplicity.
