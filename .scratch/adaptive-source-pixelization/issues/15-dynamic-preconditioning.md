# 15: Support GMG and block preconditioning for moving priors

**What to build:** Keep iterative reconstruction stable when physical spacing or projected brightness changes during inference.

**Blocked by:** 14 Recover sources with matrix-free PCG

**Status:** ready-for-agent
**State:** resolved

- [x] Verify GMG coarse actions and block approximations against small reference systems for non-uniform axes and changing strengths.
- [x] Compare converged physical solutions with dense and basic PCG results, including high-strength float32 cases and a float64 reference.
- [x] Record iterations and convergence after mass and weight changes. Verify numerical stabilization leaves the model precision unchanged.

## Comments

- Claimed by t3/adaptive-source-pixelization-15 at integration base 490ec1c. Spec test seams are public preconditioner actions (coarse and block consistency) and public dense/operator reconstruction (physical convergence and precision).

Implementation `865fff68ceb638c34e8ca44df16a159c38c3ff7d` binds the current
unit-strength scaled bands to source-only PCG. The [GMG cycle](../../../TinyLensGpu/utils/gmg_preconditioner.py)
restricts the lumped-data plus prior action by Galerkin projection. A
Cauchy–Schwarz bound controls smoothing. Only the final coarse solve uses
a dense factor. The [block path](../../../TinyLensGpu/utils/inversion/metric_energy.py)
retains the native-resolution data approximation and selects exact principal
prior blocks, including edge blocks. Numerical jitter and Dirichlet damping
affect preconditioning only. Evidence and joint/positive solves for the new
priors remain separate tickets 16–18.

[CPU regressions](../../../tests/test_dynamic_preconditioning.py) compare a
7×7 non-uniform second-order metric precision with dense principal blocks
(width 3) and Galerkin products (7 → 4 → 2, strengths 0.3 and 70). Float64
checks cover symmetric positive definite inverse actions, the original
precision after masking and the exact added diagonal on clamped pixels.

The [shared observation](../../../tests/test_dense_source_evidence.py) uses
6×6 masked data, 2×2 subpixels, a 12×12 dynamic MixCDF source, bilinear
interpolation, 3×3 brightness projection, metric energy and derivative
weighting. Each float32 JIT solver evaluated five proposals in sequence.
The triples (shear γ₁, λ, ρ) were (0.08, 3.7, 1), (0.16, 3.7, 1),
(0.16, 3.7, 4), (0.16, 10000, 4), (0.08, 10000, 4). Each reference was
a fresh float64 dense Cholesky reconstruction. All 45 PCG solves converged
within 1500 iterations. Errors are maximum relative L2 differences in
physical source brightness across all three methods.

| Order | GMG iterations | Block width 4 iterations | Jacobi iterations | Max error |
| --- | --- | --- | --- | --- |
| Zero | 145, 151, 148, 8, 8 | 883, 808, 674, 9, 9 | 177, 179, 165, 6, 6 | 5.40e-5 |
| First | 15, 15, 16, 18, 17 | 14, 15, 15, 22, 23 | 25, 25, 27, 43, 43 | 7.48e-6 |
| Second | 69, 68, 69, 71, 71 | 127, 134, 134, 185, 157 | 370, 373, 382, 454, 546 | 2.82e-4 |

First and second order use rtol 1e-5. Weak zero-order area weighting
amplifies residuals in faint pixels. A preliminary block solve at
(0.08, 3.7, 1) had relative error 3.55e-3 with rtol 1e-5. The regression
uses 1e-7 for zero order, where block PCG can exceed the default 400
iterations. Library defaults are unchanged. CUDA was unavailable.
Iteration counts do not establish wall-clock speedups.

Verification from the repository root passed 34 checks.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH"
cd tests
pytest -q --tb=short --disable-warnings -s test_dynamic_preconditioning.py \
  test_uniform_source_prior.py::test_operator_evidence_cannot_silently_substitute_historical_prior \
  test_gmg_preconditioner.py::test_gmg_operator_is_symmetric_positive_definite \
  test_gmg_preconditioner.py::test_high_rho_float32_gmg_pcg_converges_and_matches_block \
  test_matrix_free_source.py::test_exhausted_budget_is_visible_and_evidence_is_rejected
```

After merging integration tip `bcac5eb` in `d5b93b3`, reran
`pytest -q --tb=short --disable-warnings -s test_dynamic_preconditioning.py`
in the same environment. All six tests passed.
