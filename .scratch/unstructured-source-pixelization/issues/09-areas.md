# 09: Recover a source with calibrated physical node areas

**What to build:** Extend zeroth-order reconstruction to nonuniform samples using sparse compact KDE area estimates and positive area-normalized intensity penalties.

**Blocked by:** [07 Reproduce dense fits with bounded local mapping](07-sparse-mapping.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 18, 19, 20

- [x] Measure known integrals and recovery over resolution, boundaries, density contrasts and duplicate nodes. Retain reproducible estimator and normalization comparisons.
- [x] Dilation by κ scales areas by κ². Verify constant energy, prior action, mass gradients and determinant invariance against the spec.

## Comments

Claimed on `t3/sparse-kde-area-prior` at integration tip `3f263cf`.

The [calibration](../experiments/calibrate_areas.py) samples cell centers
on a unit square at 8, 16 and 32 cells per side. The right half either
matches the left, doubles or triples the linear resolution, or repeats
each coordinate twice. For each layout the sparse inverse density includes
self and uses the analytic Wendland integral πh²/7. The radius h equals
the scale times centered RMS radius divided by √N. The search uses
128 regularization neighbors independently of 256 interpolation neighbors.

The reference area is 1. The edge ratio compares the outer strip of width
1/side against its exact area. The raw integral and area-normalized energy
of x² both target 1/3. Equal weighting supplies the sampling-density control.
At scale 8 and sides 8 and 16 the last two columns measure native and
edge-only coefficient RMSE. The fixed Cholesky reconstruction uses
0.4 + x + 0.3 cos(2πy) on a centered 24×24 detector with zero shear,
a delta PSF, nsub=1, no added noise, uncertainty 0.05, linear MLS and
zeroth-order strength 100.

Scale 8 replaces 3 as the working KDE default. At side 32 and 4:1 density,
scale 3 gives about half the true area. Scale 8 recovers nearly unit area
and brings normalized energy much closer to 1/3 than equal weighting.
Scale 10 improves the 9:1 case but increases uniform boundary bias and
requires more storage. No known boundary is assumed. Coarse uniform
samples overweight edges, and at 9:1 the sparse half remains undersampled
by the KDE. At 9:1 the native and edge recovery errors increase at side
16, where 1,280 coefficients exceed 576 observations. These checks do
not establish mass recovery or select a release default. The earlier
explicit fit and bounded storage fixtures retain scale 3.

[Focused checks](../../../tests/test_unstructured_areas.py) compare sparse
areas with radial quadrature and exhaustive counts on disconnected nodes
including a duplicate. At dilations 0.003, 1 and 71 the FP64 checks cover
quadratic area scaling (1e-10 relative), explicit precision and action
(1e-9), constant and nonconstant energy (1e-8) and log determinant
(1e-9 absolute). A five-anchor SIS at Einstein radius 0.5 has a coincident
pair. Reverse-mode energy and prior log determinant derivatives agree
with independent centered differences at steps 1e-5 and 5e-6 to 1e-5
relative or 1e-8 absolute. The dynamic suite also checks compiled public
evidence derivatives for moving and frozen grids at both MLS orders.

Implementation `4dbce2c` retains the [48 calibration rows](../experiments/areas.txt).
At side 32 with 4:1 sampling the area changed from 0.528876 to 0.998601
and normalized energy from 0.473300 to 0.343798 (equal weights 0.483301).
With 9:1 sampling the scale-8 area was 0.860469 and energy 0.381992.
The largest edge ratio at scale 8 was 1.450830 on the 8×8 uniform grid.

Reproduce from the checkout without `workspace/` on RTX 3090 GPU 2.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
python .scratch/unstructured-source-pixelization/experiments/calibrate_areas.py
cd tests
pytest -q -s --tb=short test_unstructured_areas.py test_unstructured_{dynamic,sparse,dense,joint,magnification,nnls,mls,result}.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_areas.py test_unstructured_sparse.py::test_kde_capacity_is_independent_of_render_capacity
pytest -q --tb=short test_unstructured_areas.py test_unstructured_sparse.py::test_kde_capacity_is_independent_of_render_capacity
pytest -q -s --tb=short test_unstructured_areas.py test_unstructured_brightness.py test_unstructured_dense.py
```

The broad CUDA run passed 111 cases. It began before adding the isolated
SIS derivative check and final capacity comparisons. Both focused runs
passed all four final checks on CPU and CUDA. After merging integration
`3dae377` in `b8b49db`, the last command passed all 56 CUDA cases including
brightness placement. A final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `3dae377`.
