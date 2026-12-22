# Dense joint non-negative inversion

Use this when a structured pixel source and foreground light are both unknown.
For a complete fit, run the [MGE example](../../examples/pix_src_demo/simple/pix_src_lens_light_mge/fit_joint.py)
as in the [qualification report](../validation/joint-nnls.md). For an assembled
physical model with static unit light amplitudes and dynamic geometry:

```python
import jax
import jax.numpy as jnp
from TinyLensGpu.ObservationModel import FastNNLSOptions, PixelizedImageProbModel
from TinyLensGpu.Inference.build_likelihood import make_likelihood

# inputs includes image_data, noise_map and psf_kernel explicitly in float32.
model = PixelizedImageProbModel(**inputs, solver_type='nnls',
    fast_nnls_options=FastNNLSOptions(algorithm='block_schur'))
theta = jnp.asarray(model.get_values(), dtype=jnp.float32)
value, grad = jax.jit(jax.value_and_grad(model))(theta)
result, diagnostics = model.evaluate_with_diagnostics(theta, include_components=True)
if not diagnostics.valid or not diagnostics.evidence_valid:
    raise RuntimeError(diagnostics.invalid_reason)
print(result.solver_info, result.lens_amplitudes)
loglike = make_likelihood(model, vectorized=True, dtype=jnp.float32,
                          vectorized_chunk_size=8)
print(loglike(theta), loglike(jnp.stack([theta, theta])))
```

## Selection and precision

- `cholesky` is still the dense default. Only `solver_type='nnls'` selects
  this family. `jaxnnls`, parametric and operator interfaces are separate.
- `FastNNLSOptions(backend, logdet_pivot_max, algorithm)` preserves the two
  older positional arguments. `algorithm='auto'` checks eligibility before
  solving. `standard` keeps the earlier NNLS; `block_schur` requires the new
  path or raises. A non-default pivot guard selects standard only.
- Joint CUDA requires JIT, one visible NVIDIA GPU, FP32, 1–8192 structured
  source variables, 1–64 light columns and 1–1,000,000 fitted pixels. These
  are interface bounds, **not** memory guarantees. Reduce the chunk size for
  large grids. Source-only and unstructured fits stay on existing algorithms.
  `backend='jax'` excludes block-Schur. `backend='cuda'` forbids falling back
  to JAX. The standard CUDA limit is 8192 **total** variables.
- See [installation](guide.md) for CUDA 12, NVRTC, g++, driver and cache
  requirements. Use `CUDA_VISIBLE_DEVICES` before Python starts. Optional
  CCCL headers (`nv/target` under `$CUDA_HOME/include`) enable cooperative
  prediction where supported; `JOINT_NNLS_COOPERATIVE=off` disables it.
- The library does not enable global x64. To keep FP64 proposals enable JAX
  x64 **before** array creation and use the standard path. With x64 disabled
  JAX itself canonicalizes doubles; specify `dtype=jnp.float32` explicitly at
  the host sampling boundary when intending that conversion. The CUDA solve
  is mixed precision, not a double-precision source inversion.
- The JAX scalar, including the position term, is FP32. For host samplers,
  `make_likelihood` obtains imaging high and low words, adds them in NumPy
  FP64, then adds position once. Do not add the position penalty again or
  wrap the host callback in another JIT if you need that compensation.
  `sampling_callback` receives the raw words, convergence and retry arrays.
  Retry 0 is direct, 3 face correction, 2 free solve, 1 wide solve. After
  exhausted correction a failed member returns `-inf`, not a different
  algorithm. Check both diagnostics flags, failure reason, KKT and gap
  before using images. A finite position penalty is not a solver failure.

## What the score measures

Let F and L be noise-weighted source and light columns, y weighted data,
P the scaled source prior and ε the positive light precision (default 1e-3).
Minimize `(||Fs + La − y||² + sᵀPs + ε aᵀa)/2` with **both** s and a
non-negative. Factor `RᵀR = LᵀL + εI` locally in FP64 from the original
columns, not a rounded Gram matrix. With `Q = L R⁻¹` and `t = R a`, the
light block becomes identity but the constraint remains `R⁻¹t ≥ 0`.
For `A = FᵀF + P`, `B = FᵀQ`, reuse the large FP32 source elimination.
The small constrained problem couples light to the current source face.
Predictions initialize the face; signed changes update it, using the zero
or complementary free block as appropriate. Direct solves and safeguarded
pivots recover from unreliable updates. Acceptance audits both blocks.

Both modes use the full residual and noise normalization. The default
`evidence_mode="source_only"` scores `sᵀPs` and `logdet A − logdet P`;
ε stabilizes the solve but contributes no explicit score term. With
`evidence_mode="joint"`, add `ε aᵀa`, use the full curvature log determinant
`logdet A + 2 logdet R + logdet(I − BᵀA⁻¹B)` and subtract the full prior
log determinant `logdet P + len(a) log ε`. Neither determinant shrinks with
the free set. This is not the integral of a truncated Gaussian. It can favor nearly coincident
bases. Compare predictions and summed fluxes, not individual degenerate fluxes.

Gaussian columns use split words on compatible grids and retain original
component order in mixed bases. Sérsic and other bases use ordinary rendering.
Independently, eligible compact FP32 CUDA designs with bilinear interpolation,
4×4 subpixels and no adaptive brightness use fixed-order source accumulation
and skip exactly zero PSF blocks. Other designs retain ordinary projection.
First-order JVP/VJP differentiate the locally free solution and selected determinant,
not pivot decisions. Exact matched Gaussian halves have a symmetric response;
individual near-coincident amplitudes can be very sensitive. Do not assume a
unique derivative at a bound change, grid-bin transition or mask crossing.
Second derivatives are not qualified.
