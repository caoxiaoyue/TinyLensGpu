# 05: Reconstruct with automatic magnification-based placement

**What to build:** Let users fit a dynamic grid by specifying a total node budget without a reference image, pilot lens or assumed source center. Generate deterministic uniform image-plane CVT anchors once.

**Blocked by:** [04 Fit a moving source grid from supplied anchors](04-dynamic.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 1, 3, 7, 8

- [x] Changing noise, an unused brightness reference or nsub alone preserves anchors. Check eligible area sampling and projected density on a known lens.
- [x] Exercise irregular seed masks, exclusions and PSF halo rendering without allocating automatic anchors to halo-only pixels.

## Comments

Claimed on `t3/magnification-pixelization` at integration tip `883b810`.

Implementation `bcca3616a84b6ca9832f6ff436248128dace799a` uses the
existing dynamic projection path when both geometry inputs are omitted.
The [CPU placement routine](../../../TinyLensGpu/ForwardSimulation/LensImage/_anchor_placement.py)
stratifies initialization by equal image area and runs up to 20 Lloyd
updates. Native pixels have equal weight, so the squared target density
for 2D CVT is also constant. Midpoint quadrature averages at least 64
samples per anchor independently of nsub. Empty cells retain their centers.
Centroids outside the eligible region move to the nearest assigned sample.
Nonuniform density calibration remains with ticket 06.

[Regression fixtures](../../../tests/test_unstructured_magnification.py)
use a ramp image, 0.1 pixel scale, seed 41, linear MLS, bandwidth scale 12
and zero-order metric strength 2.5. The wide support isolates placement
and PSF behavior from later coverage calibration. In FP64 the 17 nodes
under zero shear were identical after changing noise, adapt_image or
nsub separately. The same anchors projected through a JIT dense fit at
SIS radii 0.1 and 0.15 matched analytic coordinates. A 2×2 fit with seven
anchors, nsub=2 and 3×3 box PSF rendered a unit source as 1 including the
halo and 4/9 with explicit support restricted to the fit, at 1e−10 tolerance.

On CPU, the 8-pixel patch received 31 of 127 distinct anchors across 32
eligible pixels. None landed in the hole or excluded pixels. On a 40×40
field, the unit-radius SIS projected 358 and 725 of 1537 anchors inside
source radii 0.3 and 0.6. The measured fractions 0.23292 and 0.47170
agree with the annular preimage fractions 0.23562 and 0.47124 to within
0.003. These counts use the public ray_trace_seed outputs in the tests.
The single-anchor disconnected case checks placement alone because a
single point has zero spread under the provisional KDE.

From the prepared checkout without `workspace/`, run each process separately.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_magnification.py
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_magnification.py test_unstructured_dynamic.py test_unstructured_dense.py test_unstructured_nnls.py test_unstructured_mls.py test_unstructured_result.py
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_magnification.py::test_automatic_anchors_follow_each_trial_sis_in_dense_evaluation
```

All 11 CPU cases passed. On RTX 3090 GPU 0 the broad run passed all 82
cases collected before the final compiled SIS test was added. That test
also passed separately. These runs included integration `c2fc081`.
After merging `e2e022f` in `b672b26`, all 11 CUDA placement cases passed.
After merging `8e0b207` in `dbe5ecd`, both CPU checks below for compiled
SIS evaluation and halo rendering passed.

```bash
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_magnification.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_magnification.py -k 'automatic_anchors or psf_halo'
```
