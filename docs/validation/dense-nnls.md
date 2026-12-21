# Dense NNLS integration checks

The four CUDA/FFI sources match the top-level tuned distribution byte for byte
(archive SHA-256 `036b29c1667b05d051128ef5d5e67cfc750bfec257b6baecc12f82e696dce295`).
The Python integration shares normal equations, normalization and penalty
handling with `PixelizedImageProbModel`. It does not load the distribution.

## Regression commands

From `tests/`, in the installed environment:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 \
  pytest test_fast_nnls.py test_fast_nnls_derivatives.py
pytest test_dense_source_evidence.py test_unstructured_nnls.py \
  test_pixelized_inversion.py test_congruence_adaptive_regularization.py
```

These checks generate their own inputs. They cover SciPy NNLS, free-set
Jacobians, the profiled derivative against a known constrained optimum,
changes of support, pivot protection, first-order prior fallback, PSF indexing,
CUDA tile boundaries, and the previous `jaxnnls` solver. On CPU the CUDA-only
cases skip. To time synthetic normal systems separately, run
`OPENBLAS_NUM_THREADS=1 python benchmarks/dense_nnls.py --backend cuda`
from the root. This measures forward solution plus half log determinant and,
separately, the solution and VJP of its sum with respect to both inputs.

## One-time migration comparison

Linux, RTX 5080, JAX 0.7.1, FP32, TF32 disabled, default pivot guard off.
The comparison used existing Euclid DR1 checkpoints for L015798 and L015334,
not test dependencies. Seven configurations included Pix-Src-1 at 30×30
and 50×50, joint mass refinements, a lens-light stage and Pix-Src-2. The
checkpoint geometry and observations were retained, with NNLS selected for
all local evaluations. Direct PSF and structured prior acceleration were
allowed. With the position term disabled, all 2,432 image scores and first
derivatives were finite. The relative norm difference of the full gradient
from archived tuned FP32 results had P95 0.00188% and maximum 0.0629%.

Across the 2,048 Pix-Src-1 30×30 evaluations, excluding log regularization
strength from the gradient vector, median/P95/maximum relative errors against
the **archived independent FP64 reference** were 0.00306% / 0.0351% / 2.24%.
These are sample statistics, not error bounds. Ray interpolation changes and
near-zero reference gradients can make relative errors much larger.

For timing, the position term was enabled. After JIT warm-up, calls to the
tuned adapter and the integrated model alternated order with identical
inputs and synchronization via `jax.device_get`. Median milliseconds per
proposal for `value_and_grad` (64 timed singles or 11 timed batches, chunks
of four; batches of 48 at 30×30 and 12 at 50×50):

| Pix-Src-1 | Tuned single | Integrated single | Tuned batch | Integrated batch |
| --- | ---: | ---: | ---: | ---: |
| L015798 30×30 | 2.636 | 2.641 | 1.518 | 1.518 |
| L015334 30×30 | 2.047 | 2.039 | 0.946 | 0.945 |
| L015798 50×50 | 8.231 | 8.232 | 7.802 | 7.795 |

These are migration checks, not a speed comparison against the legacy
interior-point implementation. They do not qualify other devices, operator
inversion, second derivatives, or convergence of an arbitrary optimizer.
