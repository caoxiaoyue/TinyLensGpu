# FastSLQ and ChromaticOverlap Operator Evidence Acceleration

**Status:** ready-for-agent
**State:** resolved

## Problem Statement

A gravitational lens modeler running the operator pixelized image probability model currently faces a severe speed-versus-accuracy gap across its three `evidence_logdet` choices:

1. `"block"` evaluates quickly, yet ignores off-diagonal PSF correlations and cross-block prior coupling. On an 80×80 first-order grid, it incurs hundreds of nats of relative evidence error and shifts both the inferred regularization strength and lens-mass slope away from the exact Bayesian evidence optimum.
2. `"overlap"` delivers deterministic, low-bias determinant estimates, yet executes each overlapping principal window sequentially inside a scan loop over dozens of full-image 2D FFT convolutions and defaults to a vectorized batch chunk width of one, making 80×80 single-point and batched sampling roughly an order of magnitude slower than `"block"`.
3. `"slq"` provides unbiased stochastic trace estimation across zero-, first-, and second-order priors, yet uses heavy default first-order probe and Krylov budgets, forces small chunked mapping even during pure forward scoring, and suffers from a second-order cyclic-reduction fallback to block QR along with a batched vectorization register cliff.

Modelers and maintainers need both deterministic and stochastic operator evidence paths accelerated into the high-throughput regime while preserving backward-compatible interfaces, small-grid Float64 exactness, bounded forward and reverse-mode device memory, $C^1$ smoothness for gradient optimization, and extreme-condition-number stability.

## Solution

Accelerate both `"slq"` (`FastSLQ`) and `"overlap"` (`ChromaticOverlap`) under the existing operator evidence interface without breaking exact small-grid or joint-inversion guarantees:

1. **FastSLQ (`evidence_logdet="slq"`):** Decouple forward probing from reverse-mode differentiation via a custom VJP so primal evaluations execute all probing vectors in parallel while backward gradients recompute checkpointed probe chunks within a bounded memory budget. Preserve Golub–Kahan double reorthogonalization, analytical Daleckii–Krein spectral VJPs, and cyclic-reduction validation/fallback. Recalibrate first- and second-order default probe/step budgets and vectorized sampling chunk sizes to avoid GPU register spilling.
2. **ChromaticOverlap replacing `"overlap"` (`evidence_logdet="overlap"`):** Replace the sequential window scan on large source grids with periodic chromatic batched FFT PSF evaluation combined with $C^1$ raised-cosine halo half-weights, automatic sparse-compaction vs. uncompacted GEMM routing with runtime overflow detection, ragged edge-tile grouping, and 4-batch vectorized Inclusion–Exclusion Cholesky factorization. Automatically fall back to exact single-window or exact unmasked full-color evaluation on small grids, consume traced active fitted-pixel source-plane coordinates directly from operator ray tracing, preserve unit-amplitude lens-light basis and Exact QR Schur handling for joint semi-linear inversion, and unlock larger default vectorized sampling chunks.

## User Stories

1. As an operator modeler using first-order regularization, I want `evidence_logdet="overlap"` to evaluate deterministically at high throughput on large source grids while closely tracking the exact Bayesian evidence trend, so that hyperparameter calibration and mass inference avoid block-cut bias.
2. As an operator modeler using second-order or zero-order regularization, I want `evidence_logdet="slq"` to execute all forward probes in parallel with recalibrated default budgets, so that sampling achieves high throughput without giving up spectral accuracy.
3. As a modeler computing `jax.grad` or `vmap(jax.grad)` through `"slq"`, I want reverse-mode differentiation to remain bounded in peak device memory, so that full-parallel forward execution does not exhaust GPU memory during gradient-based inference.
4. As a modeler fitting extreme dynamic-range curvature matrices with `"slq"`, I want Golub–Kahan bidiagonalization with double reorthogonalization, Daleckii–Krein spectral VJPs, and cyclic-reduction fallback preserved, so that log-determinant values and gradients remain finite and accurate.
5. As an operator sampler user selecting `"slq"`, I want automatic vectorized likelihood chunking to avoid second-order cyclic-reduction GPU register-spilling cliffs, so that batched nested sampling stays in its fast kernel regime by default.
6. As a caller passing explicit probe counts, step counts, or `vectorized_chunk_size`, I want explicit overrides honored cleanly, so that controlled convergence studies and custom memory tuning continue to work identically.
7. As a maintainer and user relying on Float64 small-grid tests, I want `"overlap"` on small source grids or high color-stride ratios to automatically produce exact complete or unmasked Inclusion–Exclusion results, so that backward compatibility and exact numerical checks hold within `1e-10`.
8. As a modeler running `"overlap"` across moving lens parameters, I want chromatic window assembly to consume traced active fitted-pixel source-plane coordinates from operator precomputation rather than closed-over deflection calls, so that every JIT proposal reflects the current lensing geometry.
9. As a gradient-optimization user calling `jax.grad` or L-BFGS-B with `"overlap"`, I want window halo weights computed via smooth $C^1$ raised-cosine envelopes on continuous grid coordinates without square-root zero singularities, so that analytical derivatives remain finite and match finite differences.
10. As a modeler changing PSF extent, native pixel scale, or source-grid resolution, I want Overlap's periodic color stride and halo transition radii scaled automatically from the physical PSF footprint, so that neighboring chromatic copies never alias into the same window gram.
11. As an operator user whose lens moves and illuminates varying active source pixels per window, I want `"overlap"` to route between sparse-compacted and uncompacted GEMM automatically with a padded alignment budget, so that sparse windows run fast without unnecessary packing overhead on dense or small problems.
12. As a modeler running extreme lensing configurations where a window might exceed its statically padded sparse-compaction width, I want runtime overflow detection to mark evidence invalid rather than silently returning truncated determinant scores or corrupted gradients, so that sampling and optimization safely reject overflowed proposals.
13. As a modeler diagnosing a primary linear solve versus evidence computation, I want valid primary reconstructions preserved in diagnostics while evidence validity and diagnostics separately report auxiliary failures including compaction overflow, so that failed score evaluations never obscure a good reconstruction.
14. As a user selecting odd or non-tile-multiple source grids, I want `"overlap"` to support partial edge tiles uniformly without control-flow divergence overhead, so that arbitrary `evidence_block_size` and grid dimensions remain supported.
15. As a user fixing mass geometry for hyperparameter calibration, I want `fixed_geometry` to cache invariant Overlap window Gram matrices at preparation and evaluate only Cholesky Inclusion–Exclusion per proposal, so that hyperparameter scans run even faster.
16. As a modeler selecting zero-, first-, or second-order source regularization with global edge stencils, I want window prior blocks in `"overlap"` to retain exact cross-window diagonal contributions, so that determinant approximations obey the global prior precision.
17. As a modeler using `adaptive_reg_rho` or `"angular"` vs. `"pixel"` regularization units, I want `"overlap"` and `"slq"` to apply spatially adaptive prior scaling and unit conversion identically to existing contracts, so that adaptive fits remain physically consistent.
18. As a modeler selecting either bilinear or cubic Hermite source interpolation, I want `"overlap"` to handle subpixel integration, arbitrary active pixel masks, and asymmetric PSFs cleanly, so that all forward physical configurations are covered.
19. As a modeler running joint semi-linear inversion with `"overlap"`, I want unit-amplitude lens-light bases, fitted lens-light intensity, positive `lens_light_regularization`, and the physical source–lens-light cross curvature scored with Exact QR Schur, so that source–lens-light covariance follows established architectural decisions.
20. As a user calling `forward_model`, I want reconstruction-only evaluation to continue skipping evidence determinants and auxiliary Schur solves, so that forward imaging pays zero evidence overhead.
21. As a sampler user running batched evaluations with `"overlap"`, I want `make_likelihood` to default to an unlocked multi-proposal vectorized chunk width larger than one while matching scalar evaluations for arbitrary batch lengths, so that sampler throughput scales cleanly on GPU.
22. As a GPU user constrained by device VRAM, I want compiled `"overlap"` programs in both forward and reverse mode to remain free of image-wide dense PSF, full image-by-source design, and global source curvature allocations and to cap chromatic channel dimensions strictly below full grid size on large grids, so that memory stays bounded.
23. As a maintainer validating existing regression contracts, I want outdated assertions tied to sequential scan allocation or unit Overlap chunking updated to verify bounded chromatic workspace and recalibrated chunk invariants, so that tests reflect the true architectural invariants.
24. As a maintainer qualifying release readiness, I want same-host GPU measurements on matched synthetic configurations covering source-only first/second-order fits and joint semi-linear inversion with reproducible zero-scratch commands, so that accuracy, throughput, and peak VRAM claims remain verifiable.
25. As a modeler expecting consistent public APIs, I want `evidence_logdet` to accept the exact set `{"slq", "overlap", "block"}` with `"slq"` remaining the default and `evidence_block_size` remaining independent of solver `block_size`, so that downstream scripts migrate effortlessly.

## Implementation Decisions

1. **Public Interface and Exact Backward Compatibility:**
   - Retain `evidence_logdet` choices strictly as `{"slq", "overlap", "block"}` with `"slq"` remaining the default, and keep `evidence_block_size` independent of solver `block_size`.
   - Keep `forward_model` on the reconstruction-only path, skipping score-only determinants and auxiliary Schur solves.

2. **FastSLQ Forward/Backward Decoupling via Custom VJP:**
   - Refactor stochastic probe log-determinant drivers using `jax.custom_vjp` (handling dynamic closed-over arrays explicitly or via a helper closure over per-probe evaluation):
     - **Forward pass:** evaluate all probing vectors in parallel in a single vectorized `jax.vmap` pass without saving full `(k, N_d + 2*N_s)` Krylov basis tensors in the VJP residuals beyond the inputs needed for recomputation.
     - **Backward pass:** recompute per-probe vector–Jacobian products inside a checkpointed `lax.map` with `batch_size = 2 if k >= 24 else 4` so `jax.grad` and `vmap(jax.grad)` remain within 16 GB GPU memory bounds.
   - Preserve the existing Golub–Kahan double reorthogonalization, Daleckii–Krein spectral VJPs (`e1_log_svd`, `e1_log_e1`, `e1_log_one_minus`), second-order cyclic-reduction accuracy checks, and block-QR fallback.

3. **FastSLQ Default Budgets and Vectorized Chunking:**
   - Re-tune default probe and step settings on the operator model (evaluating `P3(9, k=12)` or `P4(16, k=12)` for first-order regularization and `P3(9, k=8)` for second-order regularization) while continuing to honor explicit user overrides.
   - Recalibrate automatic `default_vectorized_chunk_size` for `"slq"` after forward `lax.map` removal, explicitly avoiding the second-order row-paired cyclic-reduction GPU register-spilling cliff observed at larger chunks (`chunk >= 4` on the baseline architecture).
   - Update regression tests asserting the previous `(6, 16)` / `(4, 12)` defaults and chunk sizes to match the newly qualified defaults.

4. **ChromaticOverlap Architecture and Exact Small-Grid Fallback:**
   - Implement `ChromaticOverlap` directly inside `OverlapLogdet` as the accelerated execution path for `evidence_logdet="overlap"`, using tile size `evidence_block_size` (baseline `10`):
     - **Single-window grid (`n <= 2 * tile`):** retain full-grid Gram determinant evaluation.
     - **Small or full-color grid (`color_stride >= n` after auto-calibration):** automatically select exact unmasked full coloring (`p = n`, constant unit half-weights, highest matmul precision), guaranteeing Float64 parity within `atol = 1e-10` against dense Cholesky and independent Inclusion–Exclusion references.
     - **Large grid (`n > 2 * tile` and `color_stride < n`):** execute a single periodic chromatic batched FFT PSF convolution reusing the existing masked FFT PSF response operator, followed by window Gram construction and 4-batch vectorized Inclusion–Exclusion Cholesky.
   - Explicitly reject adding an alternative `conv2d` PSF forward path; FFT-based batched response remains faster and invariant to PSF kernel extent.

5. **Traced Geometry Flow, $C^1$ Raised-Cosine Halo, and Physics-Scaled Auto-Calibration:**
   - **Avoid JIT geometry freeze:** pass traced active fitted-pixel source-plane coordinates directly through operator precomputation data into `OverlapLogdet`, instead of invoking deflection methods implicitly via closures.
   - **Smooth halo envelope (from prototype):** apply raised-cosine half-weights directly on continuous clamped grid coordinates using inner/outer transition radii $(r_{\text{in}}, r_{\text{out}})$ without taking `sqrt` of weights, preserving $C^1$ differentiability:
     $$t(d) = \operatorname{clip}\!\left(\frac{d - r_{\text{in}}}{\max(r_{\text{out}} - r_{\text{in}}, \epsilon)}, 0, 1\right), \qquad w_{\text{half}}(d) = \frac{1 + \cos(\pi t(d))}{2}$$
   - **Physics-scaled auto-calibration (from prototype):** estimate effective PSF footprint radius in source-grid cells from PSF kernel support, second moments, and the native-to-source pixel scale ratio; scale $(r_{\text{in}}, r_{\text{out}})$ proportionally with source resolution and set chromatic stride to:
     $$p = \min\!\Big(n,\; 2 \cdot \text{tile} + \lceil 2 r_{\text{out}} \rceil + 2\Big)$$
     so periodic chromatic images remain strictly disjoint within every extended window support.

6. **Sparse Compaction Routing and Runtime Overflow Defense:**
   - Compute window Gram inner products using exact window-to-window half-weight products with automatic strategy routing (derived from the prototype):
     - Use uncompacted `masked_gemm` directly when active pixel counts are small or when estimated active-set capacity exceeds `0.75 * N_fit`.
     - Otherwise gather nonzero window columns into compacted dense strips up to statically estimated capacity `compact_k` (geometrically padded and aligned to 128) and execute `compact_gemm` with `DEFAULT` matmul precision in Float32 and `HIGHEST` in Float64.
   - **Runtime overflow guard (from prototype):** inside traced execution compute `max_nnz = max_w sum(w_half > 0)` and flag `overflow = max_nnz > compact_k`. Propagate overflow to evidence validity so overflows mark `evidence_valid = False`, apply the existing finite sampling penalty / invalid optimization gradient, and surface overflow status in `evidence_diagnostics` while keeping any valid primary linear reconstruction intact.

7. **Partial Edge Tiles, Fixed-Geometry Caching, and Regularization Compatibility:**
   - Group windows by shape dimensions on non-divisible grids (`n % tile != 0`) and apply the 4-batch vectorized Inclusion–Exclusion Cholesky (`full`, horizontal/vertical `strip`, and `corner`) uniformly within each group without dynamic conditional branching.
   - When `fixed_geometry` holds at initialization (fixed mass and fixed square source box), precompute and cache invariant window Gram matrices at construction so likelihood evaluations only solve Inclusion–Exclusion Cholesky.
   - Assemble restricted window priors from scaled off-diagonal bands and full diagonal vectors so global finite-difference edge terms, `adaptive_reg_rho`, and both `"angular"` and `"pixel"` regularization units remain exact across zero-, first-, and second-order priors.

8. **Joint Semi-Linear Inversion:**
   - Follow established ADRs by enforcing unit-amplitude lens-light bases, positive `lens_light_regularization`, Block–Schur preconditioning with spectral damping as needed for the primary solve and `"block"` evidence, and unchanged Exact QR Schur over the physical source–lens-light cross curvature block for `"overlap"` (with fitted lens-light intensity solved conditionally).

9. **Bounded Compiled Workspace and Overlap Batch Chunking:**
   - Keep forward and reverse-mode Overlap programs free of image-wide dense PSF, global design matrix, and global source curvature allocations; enforce chromatic channel dimensions bounded strictly as $p^2 \ll n^2$ whenever $n > 2 \cdot \text{tile}$ and $p < n$.
   - Recalibrate `default_vectorized_chunk_size` for `"overlap"` beyond `1` (evaluating `8`–`16` on matched GPU hardware) while honoring explicit `vectorized_chunk_size` overrides.
   - Update existing unit tests that asserted `prod(shape[:-2]) == 1` under the legacy sequential window scan or `chunk == 1` defaults so they assert the new bounded-workspace and recalibrated-chunk invariants instead.

10. **Delivery Sequencing:**
    - Execute two independent implementation tracks in parallel—(1) FastSLQ forward/VJP decoupling followed by default budget and chunk recalibration, and (2) ChromaticOverlap source-only core followed by joint semi-linear inversion, autodiff, and batched chunking—before running unified GPU qualification across both methods.

## Testing Decisions

1. **Confirmed seams:**
   - Exercise `PixelizedImageProbModelOperator` through its public `evaluate`, `evaluate_with_diagnostics`, `forward_model`, and differentiable array-returning call signature together with Caskade parameter traversal.
   - Exercise `make_likelihood` and automatic chunk selection (`default_vectorized_chunk_size`) for scalar/batched parity (including remainder batch lengths) and explicit `vectorized_chunk_size` overrides.
   - Keep `compact_k` estimation internal with no new public constructor argument; verify runtime overflow protection through a minimal non-public test override while observing `evidence_valid`, `evidence_diagnostics`, finite score penalty, and invalid gradients strictly through the public model seams.
   - Run matched timing, throughput, and peak VRAM qualification through separate-process benchmark entry points in `tinylens_gpu`.
2. **Exactness, prior compatibility, and invariants:** Validate Float64 small-grid and full-color parity (`atol = 1e-10`) against dense Cholesky and independent Inclusion–Exclusion references across zero-, first-, and second-order priors, partial edge tiles, masks, subpixel integration, asymmetric PSFs, bilinear and cubic Hermite interpolation, `adaptive_reg_rho`, both regularization units, `fixed_geometry`, and joint semi-linear inversion.
3. **Smoothness and automatic differentiation:** Run continuous mass-slope scans measuring second-difference smoothness (`max_d2_kink`) and validate `jax.grad` and `vmap(jax.grad)` against central finite differences on moving mass, dynamic regularization, and joint models across `"slq"`, `"overlap"` (`compact_gemm` and `masked_gemm`), and overflow failure regimes.
4. **Compiled workspace and GPU qualification:** Inspect compiled HLO/buffer allocations to rule out prohibited full-grid tensors and verify bounded chromatic channels; run matched `40×40` exact reference and `80×80` source-only + joint CUDA throughput/VRAM qualification, ensuring all core library and repository boundary suites pass with zero disposable scratch dependencies. Prior art lives in existing SLQ, Overlap, evidence-floor, adaptive-image, pixelized-operator, pixelized-inversion, and repository-boundary test suites.

## Out of Scope

- `B1938+666`, including its dedicated workflows, modeling, replays, and tests.
- Real-lens verification and downstream stage calibration (`J0946+1006`, `Euclid VIS`), deferred to a separate follow-up milestone.
- `Free GMG-Schur` approximation for single-component lens light (recorded in the technical note for future exploration; joint models preserve Exact QR Schur here).
- `conv2d` PSF evaluation and prototype-falsified variants (`SubBlock`, `ChromaticBlock`, `tile_gram`).

## Further Notes

- Implementation target builds on repository commit `3876e63`.
- Governing ADRs: [Use block-Schur preconditioning for joint operator inversion](../../docs/adr/0001-use-block-schur-for-joint-operator-inversion.md) and [Require unit-amplitude lens-light bases in joint inversion](../../docs/adr/0002-require-unit-amplitude-lens-light-bases.md).
- Related specifications and technical background: [Image-driven adaptive source regularization and Overlap evidence specification](../adaptive-image-overlap-evidence/spec.md), [FastSLQ and ChromaticOverlap Bayesian evidence acceleration technical note](../../docs/technical-notes/fast-slq-and-chromatic-overlap-evidence.md), and the self-contained prototype scripts under [experiments/](experiments/). All prototype speed and accuracy numbers remain attributed to their documented RTX 5080 Float32 `40×40` and `80×80` mock configurations.
- Completion status: Implemented, qualified on RTX 5080, and two-axis code-reviewed on `integration/fast-slq-chromatic-overlap` with all 5 tickets (`01`–`05`) resolved. See [FastSLQ and ChromaticOverlap GPU qualification](../../docs/validation/fast-slq-and-chromatic-overlap-qualification.md) and [docs/guides/guide.md](../../docs/guides/guide.md).
