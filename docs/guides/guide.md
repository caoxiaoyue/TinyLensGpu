# TinyLensGpu User Guide

This guide covers installation, the programmatic modeling workflow, testing, and troubleshooting. Runnable scripts under `examples/` are the source of truth for complete models.

---

## 1. Overview

TinyLensGpu is a JAX-powered, GPU-accelerated framework for galaxy–galaxy strong-lensing analysis. All modern workflows are based on the **Caskade** module system:

| Layer | Purpose | Key Objects |
| --- | --- | --- |
| Models | Mass & light components implemented as `caskade.Module`s | `SIE`, `Shear`, `SersicEllipse`, `GaussianEllipse`, `PhysicalModel` |
| ObservationModel | Likelihood / evidence evaluation | `ImageProbModel` |
| ForwardSimulation | Ray-tracing + PSF convolution + (optional) linear intensity solving | `LensSimulator` |
| Inference | Prior/likelihood wrappers + samplers/optimizers | `make_prior_transformation`, `make_likelihood`, Nautilus/Dynesty/SciPy optimizers |

This repository snapshot focuses on the programmatic (pure-Python) workflow used in `examples/**`.

---

## 2. Installation

### 2.1 Quick installation (pip)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt        # runtime deps, including jaxnnls for NNLS solving
pip install -r requirements-dev.txt    # optional dev/test deps
pip install -e .                       # editable install
```

### 2.2 Conda + GPU (recommended for CUDA users)

```bash
conda create -n tinylens_gpu python=3.11
conda activate tinylens_gpu
pip install -U "jax[cuda12]"
pip install -r requirements.txt        # includes jaxnnls for the linear NNLS backend
pip install -e .
```

Notes:
- `cudatoolkit` from `conda-forge` is no longer required: the `jax[cuda12]` wheels bundle their own CUDA runtime.
- `requirements.txt` pins `numpy<2.0`, so pip will resolve a JAX version compatible with NumPy 1.x (e.g. `jax==0.7.1`).
- If `pip install -e .` fails inside a build-isolation step with SSL/proxy errors, use the already-installed build tools:
  ```bash
  pip install -e . --no-build-isolation
  ```

### 2.3 Verify the environment

```python
import jax
print(jax.devices())   # Expect GPU info if CUDA is available
```

Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` in your shell when working on memory-constrained GPUs.

---

## 3. Quickstart

TinyLensGpu models are constructed directly with the programmatic Python API.

```python
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

from TinyLensGpu.Inference import ParamU
from TinyLensGpu.PhysicalModel import PhysicalModel, SIE, Shear, SersicEllipse
from TinyLensGpu.ObservationModel import ImageProbModel
from TinyLensGpu.Inference.build_prior import make_prior_transformation
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.utils import load_lens_data
from nautilus import Sampler

image_data, noise_map, psf_kernel, mask = load_lens_data(
    image_path="data/image.fits",
    noise_path="data/noise.fits",
    psf_path="data/psf.fits",
)

sie = SIE(theta_E=ParamU("theta_E", 1.5, prior_type="uniform",
                         prior_settings=[0.5, 3.0], limits=[0.0, 10.0]))
shear = Shear(gamma1=ParamU("gamma1", 0.0), gamma2=ParamU("gamma2", 0.0))
source = SersicEllipse(
    R_sersic=ParamU("R_src", 1.0, prior_type="uniform",
                    prior_settings=[0.1, 2.0], limits=[0.1, 2.0]),
    n_sersic=ParamU("n_src", 2.0, prior_type="uniform",
                    prior_settings=[0.3, 6.0], limits=[0.3, 6.0]),
    Ie=ParamU("Ie_src", 1.0)  # solved linearly when `use_linear=True`
)

sie.theta_E.to_dynamic()
source.R_sersic.to_dynamic()
source.n_sersic.to_dynamic()

phys_model = PhysicalModel(lens_mass=[sie, shear], source_light=[source])

prob_model = ImageProbModel(
    image_data=image_data,
    noise_map=noise_map,
    psf_kernel=psf_kernel,
    dpix=0.074,
    nsub=3,
    phys_model=phys_model,
    use_linear=True,
    mask=mask,
    solver_type="nnls",
)

prior, prior_specs = make_prior_transformation(prob_model)
loglike = make_likelihood(prob_model, vectorized=True)

sampler = Sampler(prior, loglike, n_dim=len(prior_specs), n_live=200, vectorized=True)
sampler.run(verbose=True, n_eff=800)
```

Run the [complete Sérsic example](../../examples/lens_src_param_light/sersic/run_model.py)
from its own directory so its relative data paths resolve correctly.

---

## 4. Configuration & Parameter Management

- **Parameter modes**
  - `to_dynamic()`: sampled by samplers/optimizers
  - `to_static(value)`: fixed values
  - `use_linear: true`: solved via NNLS/normal solver during forward modeling
  - Shared parameters: reuse or link Caskade parameters explicitly in Python

- **Robust mixture prior**

  Use a bounded truncated-Gaussian core plus a uniform escape component when an
  informative estimate should guide, but not exclude, a wider parameter range:

  ```python
  theta_e = ParamU(
      "theta_E",
      1.35,
      prior_type="truncated_gaussian_uniform_mixture",
      prior_settings=[1.35, 0.405, 0.8],
      limits=[0.5, 3.0],
  )
  ```

  The settings are `[core_mean, core_std, core_weight]`; the remaining weight
  belongs to a uniform component on `limits`. Both components share that finite
  support. This is the inference prior itself, so it changes the posterior and
  evidence measure rather than acting only as a sampler proposal.

- **Batching**
  - Use `make_likelihood(..., vectorized=True)` to accept the sampler's
    full proposal batch. Automatic chunking bounds GPU workspace where
    needed: `evidence_logdet="overlap"` defaults to chunks of `8` proposals
    (`DEFAULT_OVERLAP_CHUNK_SIZE = 8`), first-order SLQ defaults to `4`,
    second-order SLQ defaults to `2`, and zero-order SLQ defaults to `4`
    (scaled by `n_probes * k_zero`, up to `16`). Set
    `vectorized_chunk_size` to override how many proposals run together. The
    sampler's `n_batch` and the returned score array keep their original size,
    including when the last chunk is smaller.
    [FastSLQ and ChromaticOverlap GPU qualification](../validation/fast-slq-and-chromatic-overlap-qualification.md)

- **Common tuning knobs**
  - `nsub`: 1 (fast) → 3+ (high accuracy)
  - Parametric `solver_type`: `nnls` (non-negative, automatic), `fast_nnls`
    (require CUDA), `jaxnnls` (legacy interior point), `normal` (unconstrained)
  - `position_likelihood`: optional block enforcing consistency between observed image positions

- **Parametric Gaussian amplitudes**

  With `use_linear=True`, `solver_type="nnls"` selects Fast NNLS when all
  source and foreground light profiles are `GaussianEllipse` and the design
  and data are FP32 with 1–128 columns in total. This includes lens-only MGE.
  Mixed light families keep the legacy solver. Select one NVIDIA GPU before
  starting Python (e.g. `CUDA_VISIBLE_DEVICES=0`). The first solve uses the
  same JAX FFI, CUDA 12 NVRTC and g++ setup as dense CUDA inversion. Auto
  uses `jaxnnls` if unavailable, including on CPU or with FP64 designs.
  Use `fast_nnls` to require acceleration rather than silently changing
  algorithms. A numerical failure returns nonfinite amplitudes and is
  rejected by the likelihood, not retried with another solver.

  Fast NNLS uses FP32 partial dot products, FP64 accumulation and principal
  pivots, and FP32 outputs. It preserves Gaussian flux units and the existing
  augmented rows. For augmented design `A`, it adds `1.5e-7 * diag(A.T @ A)`
  to the curvature. This differs from the legacy stabilization and can change
  highly degenerate fits. Pin `solver_type="jaxnnls"` to replay an older fit.
  `jax.jit(jax.vmap(jax.value_and_grad(model)))` supports first-order reverse
  derivatives on the current free set; derivatives can change at a binding
  transition. This path does not change PSF convolution, pixelized-source
  NNLS or joint Block-Schur solves.

- **Pixelized source defaults and migration**

  See the [MixCDF example and migration guide](adaptive-source.md) for
  source placement, fixed maps, strength calibration and historical replay.
  For scattered nodes see the [unstructured API and migration guide](unstructured-source.md).
  Both first-order scattered priors require explicit experimental selection.
  New square fits use uniform dynamic grids and first-order metric energy.
  Luminosity weighting is disabled by default and uses derivative weighting
  when enabled.

- **Dense pixel-source solves**

  `PixelizedImageProbModel` still defaults to unconstrained `cholesky`.
  `solver_type="nnls"` now uses differentiable non-negative inversion for
  both the source and any lens-light intensities. **Refit old dense NNLS
  runs**: records without the new settings cannot be replayed or reused.
  To run the former interior-point algorithm, select `solver_type="jaxnnls"`.
  Cache identity includes the requested backend, algorithm, pivot threshold and both
  acceleration switches. Pin the backend rather than using `auto` when
  comparing devices. Parametric and operator solvers are unaffected.

  ```python
  from TinyLensGpu.ObservationModel import FastNNLSOptions, PixelizedImageProbModel

  model = PixelizedImageProbModel(
      **inputs, solver_type="nnls",
      fast_nnls_options=FastNNLSOptions(backend="auto", logdet_pivot_max=None),
  )
  value, gradient = jax.jit(jax.value_and_grad(model))(theta)
  ```

  For a structured source with lens light, see [joint block-Schur NNLS](joint-nnls.md).
  `algorithm="auto"` uses this path when eligible (up to 8192 source
  coefficients **plus** 64 foreground amplitudes); `algorithm="standard"`
  selects the earlier joint algorithm. The standard `auto` backend uses
  the tuned FP32 CUDA solver for up to 8192 total coefficients
  on one visible NVIDIA GPU (SM 8.0+). Tested on Linux with JAX 0.7.1,
  CUDA 12 wheels (NVRTC and runtime headers), `g++` supporting C++17 and
  a linkable `libcuda`. No nvcc or install-time compilation is required.
  First use compiles both FFI modules in `$XDG_CACHE_HOME/tinylensgpu/nnls`
  (default `~/.cache/tinylensgpu/nnls`). Allow write and execute access.
  Set `CUDA_VISIBLE_DEVICES` before starting Python to select one GPU.
  `auto` uses portable JAX for FP64 (enable JAX x64 first), CPU, oversized
  systems or unavailable CUDA builds. `backend="cuda"` requires CUDA and
  raises instead; `backend="jax"` never builds kernels. Numerical failure
  does not change solvers. Invalid proposals receive the sampling penalty;
  reject nonfinite gradients. The optional `logdet_pivot_max=256.0` guard
  recomputes suspect FP32 factors using local double precision.

  Structured grids automatically use direct fixed PSF matrices up to 64 MiB
  unless the design is already cached, and guarded CUDA log determinants
  for eligible first-order square priors. Set `compact_psf=False` and/or
  `structured_prior=False` on the model to disable these optimizations.
  The selected Gaussian determinants use unconstrained curvature, not a truncated integral.
  Use the scalar call for profiled first derivatives; `evaluate` and
  `forward_model` differentiate reconstructed intensities on the free set.
  At exact ties the structured solve chooses the binding branch. Interpolation
  cell changes and active-set transitions can give discontinuous gradients.
  Scattered grids retain strict complementarity checks. No Hessian support.
  See [the self-contained L-BFGS-B example](../../examples/pix_src_demo/nnls_gradient.py).

- **Operator pixel-source solves**
  - `pcg`: fast unconstrained solve; linear intensities may be negative
  - `pnpg`: matrix-free non-negative solve using fixed-budget diagonal
    equilibration, backtracking, and a componentwise KKT convergence gate
  - `schur_apg`: accelerated matrix-free non-negative solve combining
    factor-form QR Schur-complement lens initialization, masked Block-Schur
    PCG (with hysteresis lens refresh for multi-component lens light), flat
    adaptive projected Nesterov, and optional active-set polishing. Supports
    `schur_apg_max_iter`, `schur_apg_rtol`, `schur_apg_polish`,
    `schur_apg_comp_rel_tol`, and `schur_apg_diag_gap_tol`. When
    `schur_apg_polish=None` (default), Stage-3 active-set polishing is enabled
    automatically whenever `schur_apg_rtol <= 1e-4` (tight KKT / `jax.grad`
    regimes) and skipped for coarser sampling tolerances.
  - `pcg`, `pnpg`, and `schur_apg` are the supported operator solvers. The former
    `fista` option and all `fista_*` constructor arguments have been removed.
    Migrate non-negative workflows to `solver_type="schur_apg"` or
    `solver_type="pnpg"`; retune convergence instead of copying the old
    tolerance, because the metrics differ.
  - Tune solver iteration budgets and tolerances on representative
    likelihood points before sampling. Failed convergence returns a finite
    evidence penalty.
  - Both pixelized models accept `adapt_image`, a finite PSF-convolved source
    arc on the native observation grid with the same 2D shape as `image_data`.
    Set `adaptive_reg_rho` on `PixelizedSourceModel`. Fixed rho below `1e-10`
    uses uniform regularization. A positive fixed rho at or above the cutoff
    or a rho with dynamic or unresolved dependencies requires `adapt_image`.
    Dynamic MixCDF requires the arc even at zero rho unless configured with
    `MixtureCDFConfig(weighting="uniform")`. The reference projection
    uses the proposal's interpolation stencil at `adaptive_reg_projection_n`
    nodes per axis (defaulting to the source resolution).
  - `mask` selects pixels for the fit after PSF convolution. `arc_mask` is a
    fixed image-plane selection for both automatic grid construction and
    **pre-PSF** pixelized source emission. In both arrays `True` excludes.
    Omit `arc_mask` to use `mask`; otherwise supply a same-shaped array whose
    active pixels form a nonempty subset of the fit. Allow room for faint
    emission: light outside the arc is set to zero before convolution, even
    in the PSF halo. Lens light can still enter from outside the fit, and
    convolved arc light can reach any fitted pixel. The cutout is zero-extended
    with the crop of `fftconvolve(..., mode="same")`.
  - Migration: replace equal `source_seed_mask` and `source_support_mask`
    arguments with `arc_mask`. The old unrestricted rendering default is gone.
    For unequal selections, choose the physical arc and refit; neither union
    nor intersection is automatically equivalent. Regenerate old example FITS
    inputs (`arc_mask.fits`), stage outputs and reference arcs. See
    [replay](pixelized-replay.md) for verified legacy records.
    The simulators expose this shared geometry through `psf_response`:
    `fit_stencil`, `expand_fit_values`, `integrate_fit_rays`, and
    `convolved_columns` keep fitted-ray selection and column assembly consistent
    across dense and operator paths.
    Prepared operator data use `n_render` and `render_parents` for the PSF-expanded
    rendering domain; `n_active` continues to count fitted native pixels.
    The unused `TinyLensGpu.utils.lensing.psf` module and its public helpers
    `apply_psf_to_mapping_matrix`, `build_psf_matrix_dense`, and
    `build_psf_matrix_sparse` have been removed. Their shared input/output
    unmasked domain cannot represent the render-to-fit response. The simulator's
    `psf_response.forward` maps native render brightness to fitted pixels;
    `adjoint` maps fitted values back to render pixels. Use `convolved_columns`
    for render-subpixel source stencils; it returns `(n_columns, n_fit)`.
  - The models clip negative reference brightness to zero and normalize by
    its 99.5th percentile over native pixels selected by `~arc_mask` (by
    default `~mask`), with a denominator floor
    of `1e-10` and normalized values capped at one. For each proposal, active
    subpixel rays project their native parent brightness to the reference projection
    nodes. Both signal and coverage include the subpixel averaging factor.
    Bilinear projection divides signal by coverage above `1e-8` and assigns
    zero brightness at or below that cutoff. Hermite squares each ray's stencil
    before accumulating and divides by coverage plus the internal offset
    `1e-4`. Image prediction and data curvature use the signed Hermite
    weights. After resampling to the source nodes, the projected
    brightness `u` defines the per-node amplitude scale
    `d_i = exp(0.5 * rho * (1 - u_eff))` for the default `"asinh"` envelope
    (`u_eff = arcsinh(u / 0.08) / arcsinh(1 / 0.08)`, precision weight
    `d_i^2 = exp(rho * (1 - u_eff))`) or
    `d_i = 1 / (u + (1 - u) * exp(-0.5 * rho))` for `"pow1"`. Each evaluation
    applies `exp(log_lambda_reg)` as a separate strength. The default
    derivative rule weights each squared difference by the geometric mean
    of the participating `d_i^2`. Only node weighting applies the base
    precision to scaled brightness via `D Q0_sym D`.
  - Set parameter modes before constructing the model. Fixed mass allows both
    backends to infer the source bbox once (even when `fixed_source_bbox` is
    omitted) and reuse the base regularization terms. The operator backend
    also reuses the source mapping. In a dense joint fit, the design matrix
    and its data-only normal equations are cached only if the unit-amplitude
    lens-light bases are fixed too. With fixed mass, dynamic lens-light bases,
    and no `adapt_image`, each dense evaluation still ray-traces the source
    and rebuilds its interpolation stencil and the joint design matrix.
    With adaptive regularization and fixed mass, both backends reuse the
    projected brightness. In scaled coordinates `z = D s`, derivative
    weighting can still require a new prior determinant when rho changes.
    With moving mass, the mapping and projected brightness follow each proposal
    even when `rho` is fixed. The fixedness check includes
    registered pointer dependencies. Rebuild the model and compiled
    likelihood after changing a fixed value, parameter mode, observation,
    reference or grid setting.
  - Operator fits default to `preconditioner_type="gmg"` (Galerkin Geometric
    Multigrid with Cauchy-Schwarz lumped precision bounds, automatically using
    exact single-block Cholesky on tiny `n <= 6` grids that fit within one
    `block_size` tile where GMG has no coarse levels) and
    `evidence_logdet="slq"` (2D signed-probing Stochastic Lanczos Quadrature).
    For metric energy, derivative weighting or Jacobi PCG, the SLQ path
    uses the current prior at each proposal. First order and float64
    second order whiten the data using cyclic reduction. Float32 second
    order uses paired probes on diagonally equilibrated prior and posterior
    actions. Tiny grids (`n <= 6`) use full probing and n² steps. See the
    [GPU budget comparisons](../validation/adaptive-source-resources.md)
    before choosing a probe count.

    For historical pixel/node fits with GMG or block preconditioning,
    tiny grids use the exact square-root determinant lemma. With
    `zero-order` regularization, the determinant is also exact when at most
    36 pixels are fitted or at most 36 source nodes have a nonzero diagonal
    bound on data precision. The source-support path factors the native
    responses before PSF convolution to preserve their rank. Adding fitted
    noise-only pixels leaves this source determinant unchanged. For
    ill-conditioned designs, compensated pivoted elimination tracks local
    roundoff before whitening.
    Repeated observations share a design direction and resolved faint
    directions retain their contribution to the determinant.

    The iterative `zero-order` path uses diagonal preconditioning and
    unsquared Golub-Kahan bidiagonalization. In the historical pixel/node
    GMG and block paths, `first-order` and `second-order`
    use Parallel Cyclic Reduction with `O(log n)` elimination levels.
    Second order pairs adjacent rows and tries Cholesky cyclic reduction without
    jitter plus an a-posteriori conditioning guard, paired with the exact
    float64 uniform prior lookup or a Square-Root Block-QR prior determinant.
    Uniform second-order fits and fixed-mass adaptive second-order fits (which
    cache `SecondOrderPriorState` when the adaptive weights are fixed) both
    benefit from the fast CR path; moving-mass (or dynamic-`rho`) adaptive
    second-order fits recompute the Square-Root Block-QR prior diagonal on each
    proposal because the unshifted second-order prior (`D = 0`, condition
    number `~ n^4`) requires square-root factoring in float32. It falls back to
    matched-pivot Square-Root Block-QR whenever cyclic reduction fails, is
    ill-conditioned for the working dtype, or the prior dominates.
    Both higher-order paths remove the common data and prior precision scale
    before applying the factors and probes. When a prior bound guarantees
    that the preconditioned residual `K` has norm at most one half, Lanczos
    estimates the correction as `tr(log(I - K))` using `log1p` on the small Ritz values.
    Other proposals use unsquared Golub-Kahan on the augmented data-plus-prior
    factor. Golub-Kahan uses two reorthogonalization passes and a residual test
    scaled to the working precision to stop an exhausted Krylov iteration. In a
    batched likelihood, a chunk with the same branch for every proposal runs
    that branch in parallel. A mixed chunk evaluates the chosen branch for
    each proposal.
    For the iterative zero-order path, the minimum square-root ratio of
    prior precision to preconditioner precision must exceed
    `max(1e-12, 4 * sqrt(2) * eps)`, where `eps` is machine epsilon for the
    working dtype. A weaker lower bound marks the evidence invalid because
    the recurrence cannot certify that it resolves the small modes.

    SLQ uses a fixed default `slq_seed=42`. First-order SLQ defaults to
    `slq_probing_stride=3` (9 probes), `slq_lanczos_steps=12`, and 4 proposals
    per chunk. Second-order SLQ defaults to stride 3 (9 probes), 8 steps,
    and 2 proposals per chunk. Zero-order SLQ defaults to stride 4 (16 probes),
    a 12-step setting, and 4 proposals per chunk (scaled by `n_probes * k_zero`,
    up to 16 for smaller budgets). Its iterative path allows up to
    `min(n_source_pixels, 4 * slq_lanczos_steps)` Golub-Kahan steps. Use an explicit
    `vectorized_chunk_size` with `make_likelihood(..., vectorized=True)` to
    override the chunk size. For source-only second-order SLQ, callers with a
    calibrated absolute reference score can also supply
    `make_likelihood(..., evidence_floor=...)`. The likelihood can tighten
    its evidence upper bound using the linear fit's residual. When the
    upper bound falls below this floor, the score is
    `-1e10` and the determinant calculation is skipped. By default the
    likelihood evaluates all proposals. Explicit
    `evidence_logdet="overlap"` defaults `evidence_block_size` to `10`
    (independent of the solver's `block_size`), and
    `make_likelihood(..., vectorized=True)` defaults to chunks of `8` proposals
    (`DEFAULT_OVERLAP_CHUNK_SIZE = 8`, overridable via `vectorized_chunk_size`).
    On small grids (`n <= 2 * tile`), Overlap evaluates the exact single-window
    full-grid determinant, and when auto-calibrated `color_stride >= n` it
    evaluates exact unmasked full-color windows. On large grids (`p^2 << n^2`),
    Overlap runs `ChromaticOverlap` with periodic chromatic batched FFT PSF
    evaluation, smooth $C^1$ raised-cosine halo half-weights, automatic
    `compact_gemm`/`masked_gemm` routing with runtime overflow detection
    (marking evidence invalid on overflow while keeping valid primary
    reconstructions), and 4-batch vectorized Inclusion–Exclusion Cholesky.
    Dense and operator models default to `evidence_mode="source_only"`.
    The solve still fits source and lens light together with a positive
    `lens_light_regularization` (now `1e-3`). The residual uses both components,
    but the energy and both log determinants use only the source principal
    blocks. This follows the default unregularized linear-light convention
    in PyAutoLens. To reproduce the former defaults, set `evidence_mode="joint"`
    **and** `lens_light_regularization=1e-6`. Joint mode includes the lens
    energy and prior normalization; SLQ and Overlap also add the physical
    lens Schur determinant. With no lens light the modes coincide. Explicit
    `evidence_logdet="block"` and `preconditioner_type="block"` retain the
    historical block-diagonal preconditioner path. All evidence choices share
    the same reconstruction solve and use unconstrained curvature for the
    determinants, including with PNPG and Schur-APG. Dense fits use exact
    determinants for the selected blocks. [Matched mock score comparison](../validation/adaptive-image-overlap-euclid-mock.md)
  - Block-Schur preconditioning caches the inverse lower factor for a single
    lens-light basis or a Float64 Schur block. Float32 multi-basis blocks
    keep triangular solves because collinear basis fits are sensitive to
    rounding.
  - For a tile width of `b`, each Overlap window spans at most `2*b`
    nodes per axis. A window of `k` nodes uses `k × k` local Gram, prior
    and posterior matrices for its determinant calculation. `fixed_geometry`
    caches the invariant window Grams at initialization. When a single window
    spans the source grid (`n <= 2 * b`), the exact window matrices are full
    source size and the Gram is assembled by applying the normal operator to
    small batches of source basis vectors, bounding the image workspace to the
    column batch size. On large `80×80` grids with tile width 10, `ChromaticOverlap`
    bounds chromatic channel width (`p^2 << n^2`) and intermediate workspaces.
    [FastSLQ and ChromaticOverlap GPU qualification](../validation/fast-slq-and-chromatic-overlap-qualification.md)
  - The retired `fixed_reg_template` and `fixed_reg_scale` observation-model
    keywords raise `TypeError`. Generate a native reference arc from the
    producer reconstruction and use `adapt_image` with its fitted grid to
    migrate an adaptive fit.

  - Both the dense and operator backends support the three finite-difference
    regularization types (`"zero-order"`, `"first-order"`, `"second-order"`)
    on uniform and MixCDF grids. Default metric energy uses physical
    spacings and area weights. Select `regularization_geometry="pixel"`
    for unit index spacing. Generated natural-log strength priors use
    [order- and geometry-specific bounds](../validation/source-strength-calibration.md).
    A standalone Gaussian-process regularization utility remains available for
    direct use outside the pixelized-source model backends:

    ```python
    from TinyLensGpu.utils.inversion.gp_regularization import GaussianProcessRegularization
    regularizer = GaussianProcessRegularization(n=5, regularization_type='matern32')
    precision, logdet_precision = regularizer.matrix(-1.0,1.0,-1.0,1.0,kernel_scale=0.3)
    ```

    This utility is independent of `PixelizedSourceModel`; it is not a GP model
    workflow.
  - Both backends default to inferred dynamic source-plane bboxes
    (`fixed_source_bbox=None`), which is recommended for mass-model inference —
    especially radial mass-slope `gamma` and MST-degenerate parameters — paired
    with a validated `arc_mask`. Inferred
    source-plane bounds remain differentiable with respect to the lens-mass
    parameters during reverse-mode autodiff, and support `source_bbox_padding`
    and `source_bbox_outlier_frac` (both ignored when `fixed_source_bbox` is
    supplied). Reserve `fixed_source_bbox` for fixed-mass reconstructions on a
    prescribed coordinate frame, controlled numerical/autodiff checks, or
    explicit source-support priors; never compare marginal evidence (`log Z`)
    across different source-box definitions.
  - Use `TinyLensGpu.utils.build_lensed_arc_mask` to generate a safeguarded,
    physics-guided boolean lensed-arc mask (`True` = excluded, `False` = kept,
    satisfying `(~mask) <= (~fit_mask)`) for `arc_mask`. It combines variance-weighted dual-scale PSF matched
    filtering with Stage-A posterior-ensemble source-plane pre-imaging
    (`SIE + Shear`, optional `LOS SIS`), and falls back to an off-center
    elliptical annulus when `mass_params=None` or physics self-consistency
    checks fail; see `examples/mask_tool/auto/` (and `examples/mask_tool/manual/`
    for interactive FITS mask editing).
  - Use `result = prob_model.evaluate(theta)` on either backend to obtain
    `log_evidence`, `model_image`, `source_pixels`, `lens_amplitudes`,
    `source_bbox`, `source_grid` and `solver_info` from one inversion (`InversionResult`).
    It includes any position penalty. On the operator backend,
    `solver_info` carries the PCG/PNPG convergence diagnostics and failed
    solves return the existing evidence penalty with zero reconstruction
    arrays; on the dense backend `solver_info` is `None` and the existing
    nonfinite-evidence penalty behavior is unchanged (reconstructions are
    returned as computed). `prob_model(theta)` and
    `forward_model(theta, return_source=True)` remain compatible but are
    independent evaluations — reuse `result` if you need several fields from
    the same solve. Reconstruction alone does not compute evidence
    determinants. All three interfaces support JIT/vmap.
  - `reconstruct_component_images(source_pixels, lens_amplitudes)` maps
    solved amplitudes back to masked 2D source and lens-light images plus the
    source bbox on either backend, without solving or evaluating evidence.
    It uses the parameter values current at call time — fill dynamic
    parameters first to match a chosen proposal:

    ```python
    import caskade as ck

    with ck.ActiveContext(prob_model):
        prob_model.fill_params(theta)
        result = prob_model.evaluate()
        source_img, lens_img, bbox = prob_model.reconstruct_component_images(
            result.source_pixels, result.lens_amplitudes,
        )
    ```

    Masked pixels (`mask=True`) are zero. Source-only models accept `None` or
    an empty vector for `lens_amplitudes` and return a zero lens image; joint
    models raise `ValueError` if `lens_amplitudes` is `None`.
  - Choosing the entry point: call `prob_model(theta)` when a sampler needs
    only the scalar log evidence, `forward_model(theta, ...)` when only
    reconstructions are needed, `evaluate(theta)` when evidence and
    reconstructions should come from one solve, and
    `evaluate_with_diagnostics(theta, ...)` when plots, exports, or stage
    consumers need the reconstruction plus host-side diagnostics:

    ```python
    result, diagnostics = prob_model.evaluate_with_diagnostics(
        theta, include_effective_dof=True, include_components=True,
    )
    if not diagnostics.valid:
        from TinyLensGpu.ObservationModel.LensImage.inversion_result import InvalidReconstructionError
        raise InvalidReconstructionError(diagnostics.invalid_reason)
    adapt_image = diagnostics.source_image  # native PSF-convolved source component
    source_bbox = result.source_bbox        # metadata; omit fixed_source_bbox for dynamic mass sampling
    ```

    The single-parameter host-side diagnostic entry point returns the same
    `InversionResult` plus an `InversionDiagnostics` from one reconstruction.
    It is not the JIT/vmap interface; `evaluate`, `forward_model`, and the
    likelihood are unchanged. `include_effective_dof` and
    `include_components` default to ``False`` and skip the optional
    statistics/component work; unrequested fields stay `None`. Basic
    diagnostics always include `normalized_residuals`, `chi2`, `lambda_reg`,
    `adaptive_reg_rho`, the applied `regularization_scale`, and an enabled
    position record. Both backends report `evidence_logdet`,
    `evidence_valid` and `evidence_invalid_reason` separately from
    reconstruction validity. An auxiliary evidence failure retains a valid
    primary reconstruction and returns the finite sampling penalty. The dense
    `effective_dof_method` is `"dense_curvature"` and keeps
    the existing lens-light-regularized curvature convention (NNLS gets no
    new constrained-DOF interpretation); the operator source-only method is
    `"operator_source_block_preconditioner"`, the existing approximation.
    Requested operator *joint* effective/residual/reduced statistics stay
    `None` with `effective_dof_method="operator_joint_unsupported"` and an
    explanatory `effective_dof_reason`; a valid reconstruction remains
    usable and raw `chi2`/component images are still returned. `valid` is
    `False` only on explicit solver non-convergence or nonfinite
    reconstruction arrays (dense `solver_info` stays `None`). Raising
    `InvalidReconstructionError` stops the current stage before formal
    output while previously saved artifacts are retained; unrelated plot
    errors keep their legacy handling. Application plots and exports should
    use this public diagnostic endpoint; internal profiling scripts remain
    legitimate and existing public APIs are retained.
  - With a **fixed source bbox**, the operator backend's `pcg` and `pnpg`
    solvers also support first-order
    reverse-mode gradients of source/lens-light reconstructions and evidence.
    With an **inferred source bbox**, first-order reverse-mode evidence
    gradients flow through the inferred bounds automatically for dense
    Cholesky and operator PCG (`slq`, `overlap`, `block`) across all
    finite-difference orders, uniform or adaptive regularization, and
    `bilinear` or `cubic_hermite` interpolation. Bounds defined by extrema and
    bilinear grid interpolation give piecewise derivatives. Check ray coverage
    over the intended mass range and use finite differences within a smooth
    region to verify the gradient on a new model.
    Pass the parameter vector through the model's public interface:

    ```python
    theta = prob_model.get_values()  # order: prob_model.get_dynamic_params()
    value, gradient = jax.jit(jax.value_and_grad(prob_model))(theta)
    # Source reconstruction Jacobian on a fixed grid.
    source_jacobian = jax.jit(jax.jacrev(
        lambda p: prob_model.forward_model(p, return_source=True)[1]
    ))(theta)
    ```

    Use this array-returning model interface for autodiff; the scalar
    `make_likelihood` convenience wrapper converts its result to a Python float.
    The solver gradients use implicit differentiation, not differentiation of
    the finite iteration sequence. Overlap score gradients include the
    adaptive projection and determinant terms. PNPG requires a locally stable
    active set with strict complementarity. Invalid active sets and primary
    or auxiliary solve failures produce **NaN gradients**. Primary forward
    failure returns the evidence penalty and zero reconstruction. Check
    `solver_info` and the diagnostic evidence status
    before accepting a gradient; the PNPG wrapper also reports
    `kkt_violation`, the largest componentwise KKT residual normalized by
    `1 + abs(b_i) + abs((Ax)_i)`, and the unnormalized `min_active_residual`
    (infinity when every variable is free). KKT tolerances are checked per
    component so a bright coefficient cannot hide another component's error.
    Its complementarity check uses component scales
    and the free-variable stationarity error. Stop or adjust solver settings
    when gradients are non-finite. A successful forward convergence flag alone
    does not guarantee an accurate derivative: PNPG also checks per-component
    KKT residuals and strict complementarity, and may need a tighter tolerance
    and larger iteration budget for gradients than for forward-only sampling.
    The derivative does not pass through PNPG backtracking, the PCG warm start,
    or the numerical preconditioner. The gradient interface provides
    first-order reverse-mode derivatives.
    `pnpg_comp_rel_tol` controls the relative strict-complementarity margin
    (default `1e-4`) independently of forward convergence. Bright redundant
    MGE bases can require a smaller margin after converging in float64; retain
    the positive dual/KKT checks and verify finite-difference gradients when
    changing it. See the [20-MGE gradient validation](../validation/pnpg-mge-fixed-bbox-gradients.md)
    for the precision, iteration budgets, and local optimization checks.
    That model passes reference-point gradient checks, but its full tested
    optimizer rejected a gradient at the configured complementarity safety
    margin after 22 accepted steps; stable optimization convergence is not
    established for the large example.
    The complete Hermite Overlap score converged from three bounded L-BFGS-B
    starts in the qualified Float64 Euclid mock. [Optimizer qualification](../validation/adaptive-image-overlap-m3-optimizer.md)
  - For a local, single-start fit, pass the model directly to `LBFGSBOptimizer`
    (works with both fixed and inferred dynamic source bboxes).
    The optimizer maximizes the model's score in physical parameter space
    within `ParamU.limits` and any tighter `bounds` supplied to `run`.

    ```python
    from TinyLensGpu.Inference.Optimizer import LBFGSBOptimizer

    theta0 = prob_model.get_values()
    optimizer = LBFGSBOptimizer(prob_model)
    fit = optimizer.run(theta0, options={"maxiter": 100})
    theta_best = fit["x"]
    log_evidence_best = -fit["fun"]
    ```

    Use the order from `prob_model.get_dynamic_params()` for the initial
    vector, explicit bounds and optional positive `parameter_scale`. `x` and
    `jac` use physical coordinates. `fun` and `jac` refer to the minimized
    negative score. The raw SciPy `result` uses the search coordinates. The initial
    score and gradient must be finite. A failed search returns the best valid
    point evaluated, with `success=False` and the termination message.

---


### Shared pixelized example support

Maintained dense and operator pixelized examples use `TinyLensGpu.example_support`
for sampling, stage storage, source-package transfer, and image panels. Model
construction, stage order, masks, grid and solver settings, paths, and rendering
variants remain in each case's entry point. Launch and resume commands are
unchanged; for example, from `examples/pix_src_demo_operator/pipe/slacs_examples/`,
use `python model.py J0737+3216 --skip-done`.

Fresh pixelized fits default to `bilinear`, with zero brightness outside the
fitted bounding box. Select `interpolation="cubic_hermite"` on
`PixelizedSourceModel` to interpolate with the cubic Hermite basis and fixed
zero exterior nodes. Brightness and its first derivatives go continuously to
zero two grid spacings beyond the fitted box. NNLS and PNPG constrain the
fitted node intensities. The signed Hermite weights can produce negative
brightness between those nodes.

The operator SLACS example accepts an explicit mode. Run these commands from
the same `slacs_examples` directory to start and then resume a Hermite run.

```bash
python model.py J0737+3216 --out-dir output_hermite --source-interpolation cubic_hermite
python model.py J0737+3216 --out-dir output_hermite --skip-done
```

On resume, the pipeline inherits the recorded mode and treats legacy
checkpoints as bilinear. An explicit conflicting mode requires a fresh run.
To initialize the fresh M0 solver from saved S1 node intensities, add
`--initial-source-from output/stage_m1.pkl`, with the path relative to the
lens directory. Use a package with the same grid size. M0 uses the saved
fitted grid and recomputes its evidence using the new run's selected
interpolation. Current validation covers fixed-parameter reconstructions
and gradient consistency.

The other staged pixelized demos accept the same `--source-interpolation`
option. In the basic fit and inversion scripts, select the mode with
`TINYLENS_SOURCE_INTERPOLATION=cubic_hermite`.

The staged Euclid VIS operator pipeline
(`examples/pix_src_demo_operator/pipe/euclid_examples/minimal/euclid_dr1_pipe.py`,
stages A → B → C → D → F) also supports `--source-interpolation` and
`--skip-done` resume validation; see
`examples/pix_src_demo_operator/pipe/euclid_examples/minimal/README.md`.

Pass sampling choices explicitly. For a case using 300 live points, batches of
100 and vectorized likelihood evaluation, the adapter is:

```python
from TinyLensGpu.example_support import SamplingConfig, run_sampling

stage = run_sampling(
    likelihood,
    SamplingConfig(n_live=300, n_eff=600, vectorized=True, n_batch=100),
    tag="stage-M1",
)
medians = stage.medians()
```

`run_sampling` returns `StagePosterior`, including parameter ordering and prior
metadata. Keep the originating case's `n_batch`, `vectorized_chunk_size`, weight
normalization, sampler and run options; some dense examples use `n_batch=n_live`,
and the dense matrix case uses a smaller batch for its pixelized stage. Optional
before/after hooks support the existing warmup and metrics output in specialized
cases. Importing the shared package adds no working-directory, environment, JAX
precision, or pyplot initialization changes; runtime policy stays with entry
points.

`StageStorageConfig(output_dir=..., include_schema=...)`, `save_stage`, and
`load_stage` preserve `stage_{tag}.pkl` payloads. Select `include_schema=False`
for legacy cases and `True` for cases already writing `stage_schema`.
`stage_from_payload` reads both formats. Existing case adapters retain their
filenames, fields and numerical array representations. B1938's M4/M5 schema
validation and protected-M5 overwrite checks still run at the case layer.
In interpolation-aware workflows, `StageStorageConfig` records the selected
mode and boundary in the existing `extra` dictionary.

Use `export_source_package(..., record_adapt_image=True)` to package the
producer's PSF-convolved native source component as `adapt_image`. The same
package stores `source_image` as the source-plane raster, `source_pixels`,
the fitted square grid, and reference provenance. For the same source grid
dimension `n` and interpolation mode, `adapt_image_kwargs(...)` defaults to
`use_reference_bbox=False` and returns only `{"adapt_image": ...}` so
downstream stages retain inferred dynamic source grids; pass
`use_reference_bbox=True` explicitly only when a stage intentionally locks the
source coordinate frame to the producer's bbox. In Euclid, M1 exports this
package, M2 fixes the M1 mass to calibrate `log_lambda_reg` and
`adaptive_reg_rho`, and M3 fixes those strengths while varying mass on dynamic
source grids with the same reference arc. Workflows with an M0 reference
producer export the arc there. ([Maintained Euclid VIS qualification](../validation/adaptive-image-overlap-euclid-vis.md)
records the earlier fixed-grid M2/M3 qualification baseline before mass-inference
workflows switched to dynamic source grids.)

Use `--skip-done` to resume matching stage products. The objective record
identifies the observation, masks, PSF, subpixel sampling, source grid and
interpolation, adaptation recipe, reference and upstream stage identities,
fixed strengths, and evidence and solver settings. Changes in these inputs
trigger the applicable refit. A verified historical producer package can
regenerate its arc through the component renderer if the original source
pixels, mass point, grid, interpolation and observation provenance are
available. Rebuild the producer when those inputs cannot be verified.
Recalibrate M2 and refit M3 when migrating old fixed-template adaptive
posteriors. For controlled Block comparisons, use the same observation,
reference, grid, prior and solver settings with explicit Block evidence.

Formal source export and diagnostic plotting stop with
`InvalidReconstructionError` on explicit operator non-convergence or nonfinite
reconstruction values; saved stage posteriors remain available. Unsupported
operator joint effective-parameter statistics are distinct from failure:
valid component images and raw chi-square remain usable. Shared image panels
retain the case's masking, crop, color, labels and overlays.

---

## 5. Testing & Quality

From the repository root, activate the environment and select a suite:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
pytest                         # core library tests (default collection)
pytest -m "integration"        # core integration tests
pytest examples/tests          # example and pipeline regressions
pytest benchmarks              # timing and scaling benchmarks
pytest --cov=TinyLensGpu --cov-report=term-missing
```

For local edits, run the smoke tests or pass the affected files or node IDs
(either `tests/...` or relative to `tests/`).

```bash
python tests/run_local.py
python tests/run_local.py tests/test_prior.py
python tests/run_local.py 'test_integration.py::TestProbModelIntegration::test_likelihood_computation'
python tests/run_local.py -m 'not slow' -n 4
```

The smoke tests cover mass profiles, autodiff, parametric image fitting, dense
and operator inversion, potential-correction rendering, and prior transforms.
Use `docs/agents/codebase-map.md` to find regression files for other changes.
Run `pytest` for the complete core regression before merging.

`run_local.py` enables JAX's on-disk compilation cache across pytest processes.
It defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/tinylensgpu/jax`, caches short
compilations as well, and respects existing JAX cache settings. Tests still
execute all selected assertions. Set `JAX_ENABLE_COMPILATION_CACHE=false` on
the command line to run with the disk cache disabled.

To profile the non-slow core suite, compare uncached runs on the same device
and sum the reported durations by test file.

```bash
JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false \
    pytest -q -m 'not slow' --durations=0
```

Run the suites in separate processes: some example modules change JAX
precision, working directories, or plotting configuration when imported.
Use `XLA_PYTHON_CLIENT_PREALLOCATE=false` on memory-constrained GPUs and
`MPLBACKEND=Agg` for headless plotting tests. Target `examples/tests`
explicitly; runnable examples elsewhere may execute work at import time.

| Location | Responsibility |
| --- | --- |
| `tests/` | Library behavior, numerical regressions, cross-module integration, and large-input correctness |
| `examples/tests/` | Example assembly, source-package exports, plotting, tools, and pipeline stage flow |
| `benchmarks/` | Timing thresholds and performance scaling |
| Example or experiment directory | Manual scientific comparisons, parameter scans, and full sampling runs |

Place a test according to the behavior it guarantees. Using a real model,
several library modules, or a large input does not by itself make a test an
example test or a benchmark.

Core tests must run without importing or reading `examples/`. Keep shared
fixtures in each suite's own `conftest.py` and file-specific fixtures beside
their tests. Suites must not import each other's test helpers. The
`examples_dir` fixture resolves example paths independently of the working
directory. Example tests should restore import-time working-directory
changes, write outputs to `tmp_path`, and use small generated inputs for
automated runs. Keep shared example fixtures free of global JAX imports so
standalone tool tests can run with their own dependencies. Source checks
scan runnable examples and Markdown Python blocks, excluding `examples/tests`.

Run a specific test from the directory containing its file:

```bash
cd tests
pytest test_boundary.py::TestParameterBoundaries::test_sie_zero_einstein_radius
```

Useful markers & options:

- `-m "not slow"` excludes slow cases within the selected suite.
- `-k "pattern"` matches test names.
- `-n auto` (requires `pytest-xdist`) enables parallel execution; benchmark
  timings should be measured without concurrent test workers.

Markers describe test characteristics; paths select suites. The root
`pytest.ini` is shared by all suites and keeps `testpaths = tests`.
The shared `pythonpath = .` setting makes each suite import the current checkout.

---

## 6. Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: caskade` | Missing dependency | `pip install "caskade[jax]"` |
| JAX sees CPU only | CUDA runtime mismatch | Install matching `jax[cudaXX]`, verify `nvidia-smi` |
| First likelihood call takes 10–15s | JIT compilation | Expected; keep batch size modest while debugging |
| `ResourceExhaustedError` | GPU memory | Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, reduce `batch_size` |
| NaNs in likelihood | Parameters out of bounds or bad data | Check prior ranges, ensure FITS inputs have no NaN/Inf, enable masks |
| `ValueError` on `array or default` | Ambiguous JAX array truthiness | Use an explicit `None` check: `array if array is not None else default` |

### Native JAX array truthiness

Earlier releases patched `jax.Array.__bool__` at import so `optional_array or
default` worked. The patch is removed: importing TinyLensGpu no longer changes
JAX boolean behavior for other code in the process. Select optional arrays
with explicit `None` checks (`x if x is not None else default`). Multi-element
arrays still raise `ValueError` on `bool(...)`; scalar arrays keep native
truthiness. There is no switch that reinstalls the patch.

---

## 7. Resources

- **README**: Project overview and citation instructions.
- **examples/**: End-to-end runnable examples, including
  [lens-light-only fitting](../../examples/lens_light_only/),
  [lens + source fitting with parametric light](../../examples/lens_src_param_light/),
  and [source-only fitting with parametric light](../../examples/src_only_param_light/).
- **tests/**: Core library behavior and regression tests.
- **examples/tests/**: Automated example and pipeline regressions.
- **benchmarks/**: Explicit timing and scaling benchmarks.
- **Point-source guide**: `docs/guides/point-source-model.md`

Contributions should update the relevant guide when behavior or workflows change.

---

**Maintainer**: TinyLensGpu development team  
**Contact**: Open an issue or pull request on GitHub.
