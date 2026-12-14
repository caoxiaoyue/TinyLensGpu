# 08: Preserve gradients and diagnose inadequate coverage

**What to build:** Adapt compact radii continuously to local density and source scale. Explain why a trial cannot be rendered without turning holes into dark regions.

**Blocked by:** [07 Reproduce dense fits with bounded local mapping](07-sparse-mapping.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 15, 17, 32

- [x] Sweep across support boundaries and near coincidences. Check gradients and scale invariance. Preserve faint bridges and pre-PSF mask semantics for every required subray.
- [x] Distinguish insufficient normalization, candidate overflow and active overflow at setup and evaluation. Increasing capacity fixes storage failures without changing valid results.

## Comments

Claimed on `t3/adaptive-interpolation-supports` at integration tip `3f263cf`.

Implementation `470685ed625ae5b8dea97750a51577632ae6e79f` uses the base
radius h = bandwidth_scale × sqrt(mean area). Sum Wendland weights inside
1.2h to obtain density D. Use h × (1 + 0.18 max(1 − 4D, 0)³) for both
MLS orders. This preserves well-sampled stencils and differentiates through
the full density envelope. Reject raw normalization ≤ 1e−7 in both precisions.
These are provisional settings. The first 1.25h envelope required 100
candidates at capacity 96 on the 100×100 lattice. The 1.2h envelope passes
the same bounded forward and reverse [sparse regression](../../../tests/test_unstructured_sparse.py)
without increasing capacity. The regularization search remains independent.

[Coverage regressions](../../../tests/test_unstructured_coverage.py) use a
four-node bridge with intensities 5, 0.001, 0.001, 5. Both orders now return
0.001 at three previously uncovered queries. The FP64 moving-node sweep
checks a coincidence, a sparse interior point, the solved support boundary
and the density envelope against full NumPy normal equations. AD agrees
with centered steps 1e−6 and 5e−7 within 1e−5 relative or 1e−8 absolute.
A 100× dilation preserves values and derivatives to 1e−10 absolute.
[Native query tests](../../../tests/test_source_queries.py) retain the
formerly unsupported point as a valid dark query and check a farther gap.

The 3×3 zero-shear detector uses one fit pixel, unit noise and strength,
nsub=2 and a uniform 3×3 PSF. Missing one of 36 rays invalidates the fit.
Masking that corner before convolution leaves 32 required rays and constant
response 8/9. Separate delta-PSF cases isolate weak normalization, five
candidates and two active nodes at width one. Width two repairs both
overflows. Inspect `initial_grid_diagnostics` when initial parameters exist,
`grid_diagnostics(theta)` under JIT before sampling and
`evaluate_with_diagnostics` at runtime. A shear change from 0 to 0.5
triggers active overflow after a valid preflight.

Verification from the prepared checkout without `workspace/` on RTX 3090
GPU 1 and CPU, with each invocation in a separate process.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -q test_unstructured_coverage.py test_unstructured_sparse.py test_source_queries.py --tb=short
JAX_PLATFORMS=cpu pytest -q test_unstructured_coverage.py test_unstructured_joint.py test_unstructured_dense.py test_unstructured_nnls.py test_unstructured_mls.py test_unstructured_magnification.py --tb=short
pytest -q --tb=short test_unstructured_coverage.py test_unstructured_dynamic.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_coverage.py test_unstructured_brightness.py test_unstructured_dense.py
```

The first CUDA run passed 30 tests before adding the sweep and shear trial.
The CPU run passed 79 before adding the shear trial. All 22 CUDA cases
including all nine coverage checks passed at the implementation commit.
After merging integration through `3dae377` in `d5cc71c`, all 62 cases in
the final CPU run passed. The final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date.
