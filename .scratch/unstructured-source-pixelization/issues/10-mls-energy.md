# 10: Fit with integrated MLS gradient energy

**What to build:** Run dense reconstructions with area-weighted physical MLS gradients and a weak normalized zeroth-order term, including its determinant contribution.

**Blocked by:** [09 Recover a source with calibrated physical node areas](09-areas.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 18, 19, 20

- [x] Measure analytic field convergence, spurious low modes and damping sensitivity for disconnected and coincident nodes.
- [x] Check sparse prior action against explicit precision to 1e-9 and energy dilation to 1e-8 in FP64. Record evidence and derivative checks.

## Comments

Claimed on `t3/implement-mls-energy` from integration tip `1044ca7`.

Implementation `742246e` and follow-up `28aa051` add
[MLS precision](../../../TinyLensGpu/utils/inversion/mls_energy.py) for
`regularization_type="first-order"` and explicit
`UnstructuredConfig(first_order_method="mls")`. This candidate fits a
plane at each node in the same compact physical neighborhood as the KDE.
It divides dimensionless slopes by the radius, weights each row by
√area and adds `first_order_damping` times the normalized area diagonal
before scaling by strength. Both determinants and the solve use that
precision. The slope-only ridge is 1e−7. Subtracting the weighted row sum
removes constant leakage from roundoff on tilted collinear FP32 clouds.
Supplied areas provide a scale if every point coincides. A collapsed
cloud without supplied areas remains invalid.

[Regression checks](../../../tests/test_unstructured_mls_energy.py)
compare local gather/scatter and dense precision with exhaustive NumPy
three-parameter plane solves on two disconnected five-node patches,
each with a duplicate. FP64 action and precision meet 1e−9 relative and
absolute tolerances, energy 1e−8 relative and log determinant 1e−8 absolute
at dilations 0.003, 1 and 71. The dynamic five-anchor SIS uses Einstein
radii 0.42 and 0.5 (a coincidence), a 4×4 ramp, noise 0.2, delta PSF,
nsub=1, order-zero interpolation, strength 2.5 and damping 0.007.
Independent ray tracing, KDE, normal equations and both determinants
check coefficients, penalty, scaled prior log determinant and evidence
to 1e−9. JIT reverse-mode public likelihood derivatives in Einstein radius
and log strength agree with NumPy differences at steps 1e−5 and 5e−6
within 1e−4 relative or 1e−8 absolute.

[Calibration](../experiments/calibrate_mls_energy.py) and
[FP64 results](../experiments/mls_energy.txt) reuse ticket 09 unit-square
samples at sides 8, 16 and 32, KDE scale 8 and capacity 128. Integrating
identical undamped slopes with exact cell areas isolates the quadrature
bias. The fields x and x² target 1 and 4/3. With exact cells on uniform
samples the x² energies are 1.2451, 1.3076 and 1.3265. KDE gives 1.5283,
1.4600 and 1.4032. At side 32 the 4:1 and 9:1 KDE linear energies are
0.99860 and 0.86046, tracking the estimated areas. Exact cells give
0.999997 and 0.999989. Uniform alternating ±1 cells give only 2.44 to
2.65 KDE energy despite quadrupling the oscillation frequency. This
weak high-frequency penalty warrants comparison with the graph candidate.

For spectra use two 6×6 patches separated by a translation of (3,0),
scale 3 and unit strength. Count undamped eigenvalues below 1e−12 and
1e−4 times the largest as numerical nulls and low modes respectively.
Both counts are two on distinct nodes, three with an extra coincident
node or one displaced by 1e−6. All damped matrices are positive definite.
For coincident nodes, damping 1e−5, 1e−3 and 0.1 gives condition numbers
1.36e7, 1.36e5 and 1.36e3 and log determinants −158.92, −145.05 and
−127.78. The working 1e−3 is provisional. These results do not select a
default or establish mass recovery.

Reproduce from the prepared checkout without `workspace/` on RTX 3090
GPU 0 and CPU. Run each pytest invocation in a separate process.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
exp=.scratch/unstructured-source-pixelization/experiments
python -u "$exp/calibrate_mls_energy.py" | tee "$exp/mls_energy.txt"
JAX_PLATFORMS=cpu python "$exp/calibrate_mls_energy.py" | diff -u "$exp/mls_energy.txt" -
cd tests
pytest -q -s --tb=short test_unstructured_mls_energy.py test_unstructured_{areas,dynamic,dense,mls,sparse,joint,nnls}.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_mls_energy.py test_unstructured_areas.py test_unstructured_dense.py
pytest -q -s --tb=short test_unstructured_mls_energy.py test_unstructured_areas.py test_unstructured_coverage.py
```

The broad CUDA run passed 98 checks. It started before the collinear
correction, collapsed-cloud check and integration merge. Merge `2e13c53`
incorporated integration `8aa5366`. At the final implementation the CPU
calibration matched all printed CUDA results, the CPU tests passed 51
checks and the final CUDA run passed 22. The final
`git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `8aa5366`.
