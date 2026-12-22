# Block-Schur release verification

Use the environment and setup in [qualification](joint-nnls.md). This record
covers the [approved spec](../../.scratch/joint-block-schur-nnls/spec.md).
Numbers below refer to the integrated library, not prototype performance.

## Requirements and evidence

| User stories | Check | Evidence |
|---|---|---|
| 1–6, 20 | Joint priors, non-negativity, full determinant, same-design energies, amplitudes, images and score | `tests/test_joint_model.py`, `test_pixelized_inversion.py`, [oracle](joint-oracle.txt), [reference](joint-reference.md) |
| 7–12, 21 | Default and legacy choices, boundary pairs including 8192+64, forced errors, real FP64 proposals, CPU and CUDA | `tests/test_joint_selection.py`, `test_fast_nnls.py`, isolated installation below |
| 13–15 | General Gaussian groups, edge pixels, PSFs, subpixel factors, mixed bases and grid sizes | `tests/test_joint_gaussian.py`, `test_joint_model.py`, [grid cases](joint-grids.txt) |
| 16 | Source-only and joint projection parity, derivative and cost | `tests/test_joint_projection.py`, [projection](joint-projection.txt) |
| 17–18, 22 | JIT, permutation and repetition, invalid members, corrections, cancellation and position | [installed batch run](joint-batch.txt), `tests/test_joint_nnls.py`, `test_joint_sampling.py`, [stress](joint-stress.txt) |
| 19 | Smooth first-order score and component responses, scalar versus mapped gradients, degeneracy | `tests/test_joint_derivatives.py`, `test_joint_batch_gradients.py`, [directional comparisons](joint-derivatives.txt) |
| 23 | Cold independent CPU reference, nine failures and 51,712 regenerated proposals | [protocol](joint-reference.md), [nine](joint-nine.txt), [stress coverage](joint-nnls.md) |
| 24 | Signed updates, adaptive/fused solver ablations and matched end-to-end gate | `tests/test_joint_signed.py`, [adaptive](joint-adaptive.txt), [fused](joint-fused.txt), [full likelihood](joint-likelihood.txt) |
| 25 | FP32 example and completed Nautilus sampling, replay and exports | [run](joint-nautilus.txt), [reproduction](joint-nnls.md), `check_fit.py` |

The solver split introduced in ticket 15 was followed by another complete
stress run. All saved arrays matched the previous run exactly, including
both score words. The 13 oracle records also matched. Ticket 18 subsequently
made fixed renderer metadata lazy so a cached Cholesky model can switch to
NNLS. The revised regression checks require valid joint diagnostics when
selected and retain `None` for unaffected dense routes. No numerical limits
were changed.

## Commands and outcomes

Run from the checkout root in separate processes. Keep both CUDA and CPU
available to the default GPU process: the selection suite also tests explicit
CPU placement. `JAX_PLATFORMS=cuda` alone hides that device.

```bash
bash benchmarks/joint/verify_install.sh
(cd tests && pytest -q test_joint_*.py test_fast_nnls*.py test_pixelized_inversion.py test_position_likelihood.py)
(cd tests && pytest -q test_multiband_parametric.py test_operator_joint_positive.py test_unstructured_joint.py test_unstructured_joint_positive.py test_unstructured_operator_joint.py)
(cd tests && JAX_ENABLE_X64=true pytest -q test_multiband_parametric.py)
(cd examples/tests && pytest -q \
  test_joint_shared_support.py::test_simple_joint_exports_source_model_choice \
  test_joint_fit_plotting.py::test_simple_joint_preserves_raw_dof_and_fitted_component_images \
  test_joint_fit_plotting.py::test_joint_fit_overlay_uses_correct_axes_and_parameter_context)
```

The installer builds an sdist and wheel in a temporary tree containing only
tracked library sources and packaging inputs. It installs both to distinct
empty targets using the existing environment's dependencies, compares every
CUDA and FFI source byte-for-byte, verifies the wheel import path, then runs
CPU-only selection with CUDA hidden before creating any kernel cache. The GPU
run exercises public scoring, reconstruction, sampling and mapped gradients.
A new Python process repeats sampling and compares cache paths, sizes and
modification times. Results: 3 CPU, 8 GPU and 1 repeat test passed; both
joint cubins and shared libraries were reused. To reproduce the installed benchmark, copy `benchmarks/joint`,
`tests/joint_reference.py` and the EPL example Python files into the same
relative paths in the printed `check` directory; set `PYTHONPATH` to the
printed wheel installation root, `JOINT_DATA` to the regenerated FITS folder
and run `python benchmarks/joint/batch.py` there. All four sizes passed.

The core group passed 178 tests; a subsequent double-precision selection case
was exercised separately on CPU and GPU. The three example nodes passed all
14 cases. The initial six core failures were the cache initialization defect
and stale assumptions about `solver_info`; all 15 related cases passed after
correction. These are targeted regressions, not a claim of a clean repository-wide
static analysis or an exhaustive run of all examples.

The additional compatibility group had **107 passes and one baseline failure**.
All 71 operator and unstructured tests passed. The multiband parametric test
`test_masked_transformed_grid_matches_single_band_custom_grid_path` requires
1e-10 agreement in FP32. Running that node in a separate `git archive` of
`9f7a697` with `PYTHONPATH` pointing to the extracted code gave exactly the
same values as the modified checkout: −16.82300567626953 versus
−8.524397850036621 + −8.298606872558594. With `JAX_ENABLE_X64=true` all
37 multiband cases passed. No parametric implementation or tolerance was
changed. Project-wide type diagnostics (including Caskade-injected arguments
and CUDA header discovery) remain unresolved; targeted mypy on the six
qualification scripts and two selection/gradient tests passed with
`--ignore-missing-imports --follow-imports=silent`.
