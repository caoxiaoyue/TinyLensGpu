# 03: Integrate source-scale normalized energy on uniform grids

**What to build:** Allow a uniform source reconstruction to use physical area and spacing while retaining explicit pixel-unit regularization.

**Blocked by:** 01 Unify source prior actions and preserve historical fits

**Status:** ready-for-agent
**State:** resolved

- [x] Integrate squared brightness, first derivatives and pure axial second derivatives with the appropriate control areas, including half widths at endpoints.
- [x] Apply inverse extent area, unity and extent area respectively. Exclude mixed curvature and reference-resolution constants.
- [x] Check independent analytic fields, coordinate rescaling at corresponding nodes and grid refinement separately. Report boundary energy independently.
- [x] Verify dense and matrix-free energies agree and the pixel-unit baseline remains reproducible.

## Comments

- Claimed by `t3/implement-issue-03` at integration tip `405c3aa`.
- Implemented in `015af23d5df5f971c1f5ed3816b09d59dba47de3`. [UniformMetricRegularization](../../../TinyLensGpu/utils/inversion/metric_energy.py) provides geometry-only dense and matrix-free actions and reports interior and anchor energies separately. The historical pixel builder and defaults remain unchanged. Issue 04 combines geometry with luminosity weighting.
- [Analytic tests](../../../tests/test_uniform_metric_energy.py) use a 4 by 2 physical box. A unit corner on a 3 by 3 grid gives first-order interior 1.25 and boundary 2, second-order interior 8.5 and boundary 4. For x² + 7xy − 2y² the integrated curvature is 0, 960, 1120 and 1200 at 2, 5, 9 and 17 nodes per side, approaching 1280. Separate JIT and batched checks rescale coordinates by 0.125 and 7.5 at fixed node values.
- CPU verification before merging included 96 [regularization tests](../../../tests/test_regularization.py), 14 metric tests and two [historical replays](../../../tests/test_congruence_adaptive_regularization.py) passing, then two additional corner cases passing separately. After merging integration tip `2a49b1c`, all 16 metric tests and both replays passed at `b76faf0`. Reproduce from the repository root in Bash.

```bash
source ~/anaconda3/bin/activate
conda activate tinylens_gpu
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD"
cd tests
pytest -q test_regularization.py
pytest -q test_uniform_metric_energy.py \
  test_congruence_adaptive_regularization.py::test_historical_pixel_prior_fit
```
