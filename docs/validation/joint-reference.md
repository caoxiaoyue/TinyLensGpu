# Dense joint NNLS: fixed reference protocol

From the checkout root with TinyLensGpu installed, use a fresh directory:

```sh
export JOINT_DATA=$(mktemp -d) OPENBLAS_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export JAX_PLATFORMS=cpu  # omit for CUDA
python examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light/sim_data.py --data-dir "$JOINT_DATA"
python benchmarks/joint/nine.py "$JOINT_DATA/results"
```

Seed 42 sets the noise; proposals are deterministic. See `sim_data.TRUTH` and
`benchmarks/joint/epl_mock.py` (MEDIAN, point and nine). For each half separation
0.08, 0.02, 0.002 around e1=0.1 the rows are injected mass, Cholesky median,
then injected mass with strength 0.001. NPZ files include the full parameters,
coefficients, fitted arc, foreground and total images and numerical diagnostics.
[RTX 5080 run](joint-nine.txt) used the original example FITS in tinylens_gpu.
All nine standard calls returned the model's invalid sentinel −1e10. The
minimum eigenvalue is from an independent NumPy FP32 foreground Gram, not
an eigenanalysis of the GPU buffer. Rendering and simulation can round
differently by backend; compare solvers on identical columns.

`tests/joint_reference.py` starts from unweighted columns, promotes before
weighting, solves cold via SciPy NNLS on a Cholesky factor, checks all bounds
and computes the full determinant via augmented foreground QR. The recorded
gap uses a nonnegative complementary multiplier and the full inverse Hessian.
Reference scaled KKT must not exceed 5e-12. Before GPU qualification we fix
`LIMITS`: relative KKT 2e-6, estimated gap and absolute energy error 2e-4,
relative source and identifiable amplitude norms 3e-4, each whitened image
RMS 4e-4, absolute half-logdet 0.003 and compensated score 0.004. Require
finite, nonnegative solutions. For degenerate light compare images and KKT,
not individual amplitudes. These are same-design limits; FP32 scalar scores
can additionally lose half an ulp on final rounding.
