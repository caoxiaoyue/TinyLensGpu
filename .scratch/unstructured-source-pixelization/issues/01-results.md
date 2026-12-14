# 01: Preserve non-square source results

**What to build:** Allow InversionResult consumers to read flat coefficients and explicit scattered coordinates without inferring square axes. Preserve existing result construction.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 2, 33

- [x] A synthetic result with a non-square count retains ordered coordinates and coefficients. Mismatched lengths fail clearly.
- [x] Uniform and MixCDF evaluation, grid access and replay retain their existing shapes and values.

## Comments

Claimed on `t3/implement-source-pixelization-results` from integration tip `59f656f`.

Implementation `426405c6f904d93c66b0cbab969b87d0e68f3f9d` adds
`InversionResult.from_unstructured` with `UnstructuredGrid(nodes, areas)`.
The existing six fields and four extent values still unpack as before.
[Native result tests](../../../tests/test_unstructured_result.py) use three
ordered (x, y) pairs, including a coincident pair with distinct signed
coefficients and areas. JIT preserves the order. Invalid shapes, missing
areas, reused bounds with a different count and non-square counts with only
an extent all raise ValueError. Each new behavior failed before its fix.

Verified in the prepared worktree without `workspace/`. From the repository root:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu pytest -q test_unstructured_result.py test_pixelized_replay.py test_dynamic_mixcdf.py::test_mixcdf_keeps_six_field_inversion_and_four_bound_unpacking test_dynamic_mixcdf.py::test_operator_and_source_light_use_reconstructed_coordinate_map test_pixelized_operator.py::test_evaluate_shares_one_solve_and_preserves_legacy_outputs --tb=short
```

All 28 passed on CPU at the implementation commit. The
[replay fixtures](../../../tests/test_pixelized_replay.py) generate a 6×6 ramp,
constant 0.1 noise, delta PSF, shear and 4×4 cubic Hermite source with nsub=2.
They cover uniform dense and dynamic and fixed MixCDF operator replay.
[MixCDF tests](../../../tests/test_dynamic_mixcdf.py) check unpacking and
coordinate maps. [Legacy evaluation checks](../../../tests/test_pixelized_operator.py)
compare source-only and joint Cholesky, NNLS, PCG and PNPG outputs.

On RTX 3090, from the same activated tests directory, the broader run
started before the final reused-bounds check passed all 49 cases.
The final native result suite passed all 9 cases separately on GPU.

```bash
pytest -q test_unstructured_result.py test_pixelized_replay.py test_dynamic_mixcdf.py test_pixelized_operator.py::test_evaluate_shares_one_solve_and_preserves_legacy_outputs --tb=short
pytest -q test_unstructured_result.py --tb=short
```

`git merge integration/unstructured-source-pixelization` reported already
up to date at `59f656f`.
