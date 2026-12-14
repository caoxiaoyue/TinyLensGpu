# 14: Reconstruct large sources with implicit PCG

**What to build:** Deliver matrix-free source-only reconstruction and derivatives with a zeroth-order prior and Jacobi preconditioning through the operator reconstruction interface.

**Blocked by:** [08 Preserve gradients and diagnose inadequate coverage](08-coverage.md), [09 Recover a source with calibrated physical node areas](09-areas.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 16, 25, 30, 32

- [x] Reach 1e-5 FP64 relative source agreement with Cholesky on well-conditioned problems. Report true residuals and iterations on moving and fixed grids.
- [x] Verify implicit gradients and forward and adjoint failure behavior. Demonstrate absence of global pairwise, mapping, prior and curvature matrices.

## Comments

Claimed on `t3/pcg-source-pixelization` at integration tip `8aa5366`.

Implementation `a7cffb6` adds source-only Jacobi PCG through
`PixelizedImageProbModelOperator.reconstruct()`. It uses a diagonal
area-normalized zeroth-order prior and the exact data diagonal including
PSF and subpixel cross terms. Both forward and implicit transpose solves
recompute ‖Ax−b‖ and check the unscaled tolerance. The forward norm and
iteration count appear in `solver_info`. The default iteration limit is 400
with relative tolerance 1e−9 for FP64 data and 1e−5 otherwise. Evidence
and first-order operator priors remain with tickets 17 and 15.

The [PCG checks](../../../tests/test_unstructured_pcg.py) use a 4×4 ramp,
nonuniform noise, one masked pixel, asymmetric 3×3 PSF, nsub=2, shear
(0.1, 0.05), strength 25 and linear MLS. A 7×8 lattice at spacing 0.3
supplies either image anchors or frozen source nodes. The tests assemble
the reference normal equations from the dense response, verify the action,
Jacobi diagonal and residual, and compare the source with Cholesky.
The [fixed order-zero check](../../../tests/test_unstructured_dense.py)
also compares to an independent full-node NumPy and SciPy calculation.

The differentiated objective sums squared coefficients and squared model
pixels. FP64 reverse-mode shear and log-strength gradients agree with
centered Cholesky differences at steps 1e−5 and 5e−6 to 1e−4 relative.
Independent one-iteration limits force forward and adjoint failures.
Both reject gradients with NaNs. Only forward failure zeros the returned
reconstruction. A valid zero RHS converges at iteration zero, while
candidate overflow invalidates even a zero image.

Reproduce from the prepared checkout without `workspace/` on RTX 3090 GPU 1.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -qs test_unstructured_pcg.py test_unstructured_dense.py --tb=short
JAX_PLATFORMS=cpu pytest -q test_solver_autodiff.py test_pixelized_operator.py -k pcg --tb=short
pytest -qs test_unstructured_pcg.py test_unstructured_dense.py::test_fixed_operator_reconstructs_explicit_system --tb=short
JAX_PLATFORMS=cpu pytest -q test_unstructured_dense.py::test_fixed_operator_reconstructs_explicit_system test_unstructured_pcg.py::test_zero_rhs_is_a_valid_zero_iteration_solution --tb=short
```

The broader runs passed 47 CUDA and 29 CPU cases. At `a7cffb6` with
integration through `8f9173c`, all 10 focused CUDA cases passed, including
the added curvature probe and lowered tensor check. Moving and frozen
systems had condition numbers 11.16 and 11.30. Both took 18 iterations.
Their true residual norms were 1.264e−8 and 1.434e−8, with relative
source errors 4.52e−9 and 5.22e−9 respectively.

The 100×100 FP32 ramp uses 10,000 moving lattice anchors, shear 0.01,
unit noise, delta PSF, nsub=1, strength 10,000, widths 32 and chunks of
128. Six iterations gave residual norm 2.51e−4 and finite gradients.
Neither lowered program contained a 10,000×10,000 tensor. XLA reported
4,313,488 temporary bytes forward and 6,959,800 with reverse mode.
One dense FP32 distance, mapping, response, prior or curvature matrix
would require 400,000,000 bytes. These compiled temporary sizes do
not measure total GPU memory or establish release-scale performance.

After merging integration `77900fe` in `bf54342`, both CPU smoke checks
passed. The final integration merge reported already up to date.
