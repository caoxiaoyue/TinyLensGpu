# 11: Fit with weighted graph differences

**What to build:** Run the same dense scientific problem using weighted graph differences with physical spacing, area correction and weak normalized zeroth-order anchoring.

**Blocked by:** [09 Recover a source with calibrated physical node areas](09-areas.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 18, 19, 20

- [x] Verify constant modes before damping and a proper prior after damping on disconnected samples. Measure analytic energy convergence and near-duplicate behavior.
- [x] Check sparse action to 1e-9 and dilation to 1e-8 in FP64, including prior normalization and evidence gradients.

## Comments

Claimed on `t3/implement-graph-energy` from integration `1044ca7`.

Implementation `7500dc1` adds the explicit `first_order_method="graph"`
candidate. Integration `8aa5366` merged in `671b94d`. The
[graph prior](../../../TinyLensGpu/utils/inversion/graph_energy.py)
uses the KDE radius and fixed-width search. For node i, average squared
differences with weights proportional to neighbor area times Wendland
kernel. Multiply by twice the center area and divide by the weighted
mean squared physical separation. The factor two accounts for isotropic
directions in the plane. A smooth floor combines that mean in quadrature
with 0.001 radius² to bound close pairs. Directional imbalance can bias
this estimate. Drop self edges after normalization to avoid losing weak
anchors in FP32. Add provisional damping 0.001 times the normalized
[09 diagonal](09-areas.md) before solving and computing determinants.

The [experiment](../experiments/calibrate_graph.py) reuses the ticket 09
unit-square samples and dense Cholesky setup. The [rows](../experiments/graph.txt)
report undamped energy for x and 0.4 + x + 0.3 cos(2πy), targeting 1 and
1 + 0.18π² ≈ 2.77653. The controls substitute exact cell areas in both
neighbor and center weights, splitting repeated cells equally. The working
KDE scale is 8, with 128 regularization and 256 interpolation neighbors.
For sides 8 and 16 the final columns give native and edge RMSE on the
24×24 noiseless detector with zero shear, delta PSF, nsub=1, uncertainty
0.05, linear MLS, strength 100 and default damping.

From side 8 to 64 uniform KDE field energy falls from 3.49744 to 2.83547,
and the repeated-right-half case falls from 3.24231 to 2.79815. At 4:1
sampling the side-64 field energy is 2.74951. At 9:1 the KDE area falls
to 0.85559 and field energy to 2.37846, while exact areas give 2.78381.
Resolution alone does not remove the ticket 09 bias. The last five rows
move a fifth node along the x axis toward the unit square’s origin with
opposite unit amplitudes and all others dark. From separation 1e−8 to
zero the damped energy changes by about 2e−8 around 19.57327 and the
smallest eigenvalue stays near 0.0002. These measurements leave candidate
selection and damping calibration open.

At `ab1b2a8`, the [regressions](../../../tests/test_unstructured_graph.py)
check disconnected constants, positive damped eigenvalues, supplied areas
on fully coincident nodes and FP32 isolated anchors. An exhaustive weighted
incidence matrix verifies sparse action and precision to 1e−9, energy and
log determinant to 1e−8 for dilations 0.003, 1 and 71. A five-anchor SIS
with a 4×4 ramp, noise 0.2, delta PSF, nsub=2, strength 2.5 and damping
0.002 matches the explicit solve and normalized evidence. Separate dynamic
construction avoids caching the fixed-mass design. Compiled FP64 evidence
derivatives −67.99142746 at radius 0.42 and −98.51768090 at coincidence
(0.5) agree with centered steps 1e−5 and 5e−6 within 1e−7 absolute.

Reproduce on RTX 3090 GPU 3 from this checkout without `workspace/`.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
python .scratch/unstructured-source-pixelization/experiments/calibrate_graph.py
cd tests
pytest -q -s --tb=short test_unstructured_{graph,areas,dense,dynamic,coverage}.py
pytest -q -s --tb=short test_unstructured_{graph,areas,dense}.py
pytest -q -s --tb=short test_unstructured_{graph,areas}.py
```

The broad run passed 73 checks before strengthening the dynamic gradient
test. The next run passed 51 with the corrected dynamic test. All 14 final
focused checks passed after adding the collapsed supplied-area case.
The experiment used noncollapsed clouds and ran before that last change.
`git merge --no-edit integration/unstructured-source-pixelization` reported
already up to date at `8aa5366`.
