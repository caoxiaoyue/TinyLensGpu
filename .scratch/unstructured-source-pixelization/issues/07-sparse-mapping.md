# 07: Reproduce dense fits with bounded local mapping

**What to build:** Replace exhaustive production mapping with chunked spatial queries and fixed-width gather and adjoint scatter for both MLS orders. Retain exhaustive evaluation as a small reference.

**Blocked by:** [03 Recover local slopes with linear MLS](03-linear-mls.md), [04 Fit a moving source grid from supplied anchors](04-dynamic.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 13, 16, 17

- [x] Compare mapping, fitted image and gradients to full-node calculations for moving and frozen grids. Meet 1e-10 FP64 mapping and PSF/subpixel adjoint targets.
- [x] Verify bin crossings, duplicate nodes, capacity invariance and bounded large-input storage. Detect overflow before using truncated weights.

## Comments

Claimed on `t3/sparse-mapping-adjoint` at integration tip `883b810`.

Implementation `9979cdc` sorts cells lexicographically, searches three row
spans per query and keeps nodes in coefficient order. Each chunk checks
up to four times the active capacity in bin candidates, capped at the node
count. Either overflow invalidates the row before MLS normalization.
The provisional inverse KDE uses the same search with independent
`max_reg_neighbors`. The dense simulator feeds fixed-width tables to the
existing gather and transpose scatter. `FixedWendlandMapping` remains the
small exhaustive reference. After merging ticket 23, `10e17a9` also
gathers source queries inside chunks. `ccc558d` adds derivative and KDE
capacity regressions. Merged integration through `8e0b207` including the
NNLS, query and joint Cholesky changes. Merge `1be3d9a` adds automatic
placement from integration `f6d6f23` and keeps both config docstrings.

[Maintained checks and independent references](../../../tests/test_unstructured_sparse.py)
use both MLS orders. NumPy solves the full three-parameter plane equations
with slope ridge 1e-7. A 10×10 lattice with a coincident pair exercises
bin crossings at widths 16 and 32 and chunks 5 and 9. A separate crossing
compares AD with full-node differences at step 1e-6. The fit uses 81
anchors on a 0.3-spaced lattice, shear (0.1, 0.05), a 4×4 ramp, varying
noise, one masked pixel, asymmetric PSF, nsub=2, and zero-order prior
strength 2.5. Full-node KDE, direct SciPy convolution and an explicit
normal system give the moving and frozen reference images and evidence.
FP64 checks use 1e-10 absolute and relative tolerances for mapping,
whitened PSF adjoint dot products (seed 47), fitted images, evidence and
gradient agreement between widths 24 and 48. Shear gradients use 1e-5
relative tolerance against differences at steps 1e-5 and 5e-6.

On RTX 3090 GPU 1, JAX compiled temporary storage for the FP32 100×100
lattice and 70,000 offset rays was 14,281,040 bytes forward and
23,156,112 bytes for value and gradient with respect to nodes. This
includes KDE and order-one mapping with both widths 24 and chunk 128.
It excludes inversion and measures compiler temporaries only. The
original full-node KDE failed the 200 MB regression limit at 423,453,632
bytes forward. Ticket 08 owns adaptive support and separate setup and
runtime diagnostics for candidate versus active overflow.

From this checkout without `workspace/`, run each command separately.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -q -s --tb=short test_unstructured_sparse.py test_unstructured_dynamic.py test_unstructured_mls.py test_unstructured_dense.py test_unstructured_nnls.py test_unstructured_result.py
pytest -q --tb=short test_unstructured_joint.py test_source_queries.py test_unstructured_sparse.py::test_result_queries_respect_stored_capacity_on_a_partial_chunk test_pixelized_replay.py
pytest -q --tb=short test_unstructured_sparse.py -k 'crossing_derivative or kde_capacity'
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_sparse.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_sparse.py test_unstructured_magnification.py test_unstructured_dense.py
```

The first run passed all 85 CUDA cases at `c9ed25b`, before the new
query and crossing derivative tests and the placement merge. The next
two runs passed 27 and 3 CUDA checks respectively, including the remaining
four new tests. The standalone CPU suite passed all 16 cases at `ccc558d`.
After the placement merge, the last CPU command passed all 66 cases.
`git merge --no-edit integration/unstructured-source-pixelization` reported
already up to date at `f6d6f23`.
