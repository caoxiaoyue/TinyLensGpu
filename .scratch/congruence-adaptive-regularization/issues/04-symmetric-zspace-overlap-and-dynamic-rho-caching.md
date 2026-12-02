# 04: Symmetric `z`-space Overlap / ChromaticOverlap evidence and dynamic-$\rho$ Gram caching

**What to build:** A modeler running `evidence_logdet="overlap"` (both single-window exact grids and large-grid ChromaticOverlap) gets uniform symmetric $Q_{0,\text{sym}}$ window priors paired with `z`-space window Gram scaling ($w_W w_W^\top$), keeping fixed-geometry window Gram caches valid across dynamic `adaptive_reg_rho` and maintaining Float32 stability and exact Float64 parity.

**Blocked by:** [02 — Operator `z = D s` curvature, uniform GMG/Block/Block–Schur solvers, and NNLS](02-operator-zspace-curvature-gmg-block-schur-and-nnls.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

## Comments

- **Claimed (2026-12-03, branch `main`):** Starting Ticket 04 symmetric `z`-space Overlap / ChromaticOverlap evidence and dynamic-$\rho$ Gram caching implementation.
- **Resolved (2026-12-03, commit `780687a` on `main`):** Migrated `OverlapLogdet` (`_overlap_logdet.py`) to build uniform symmetric $Q_{0,\text{sym}}$ window priors (`scale=None`), scale full-grid Grams by $w w^\top$ and ChromaticOverlap window Grams by $w_W w_W^\top$, reuse geometry-only `_fixed_grams` across dynamic `adaptive_reg_rho` for both `"asinh"` and `"pow1"`, and mask invalid/non-positive `scale` to `NaN` without triggering compaction overflow.
  - Verified (`XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -q` in `tinylens_gpu`, zero warnings):
    - `tests/test_overlap_evidence.py`: `47 passed` (covering Float64 `1e-10` dense/IE parity, partial edge tiles, `"asinh"`/`"pow1"`, joint Exact QR Schur, `_fixed_grams` reuse with 0 reassembly across dynamic `rho`, and invalid-scale `NaN` propagation without `overflow=True`)
    - `tests/test_operator_autodiff.py` (identical `_overlap_logdet.py` and `test_operator_autodiff.py`): `25 passed` (including analytical `jax.grad` and `vmap(jax.value_and_grad)` vs central FD for moving mass, `"asinh"`, and `"pow1"`)
    - `tests/test_pixelized_operator.py tests/test_adapt_image.py` (identical `_overlap_logdet.py`): `189 passed` + `36 passed`

- [x] `OverlapLogdet` builds window diagonals and off-diagonal bands strictly from uniform symmetric $Q_{0,\text{sym}}$ (`scale=None`) and scales full-grid Grams by $w w^\top$ and ChromaticOverlap window Grams by $w_W w_W^\top$ (for $w = 1 / d$).
- [x] When `fixed_geometry` is enabled, cached `_fixed_grams` are reused without re-convolution or Gram reassembly across varying dynamic `adaptive_reg_rho` values for both `"asinh"` and `"pow1"` envelopes.
- [x] Non-finite or non-positive `scale` yields `NaN` from `OverlapLogdet`, propagating through `PixelizedImageProbModelOperator` to mark `evidence_valid=False`, apply the finite penalty, and return NaN gradients without corrupting valid reconstructions or existing compaction-overflow reporting.
- [x] Float64 single-window and full-color Overlap match exact dense Cholesky and independent Inclusion–Exclusion references within `1e-10` across zero-, first-, and second-order priors, partial edge tiles, both regularization units, bilinear and cubic Hermite interpolation, `"asinh"` and `"pow1"`, and joint semi-linear inversion (with Exact QR Schur).
- [x] Overlap evidence and Overlap autodiff test suites pass cleanly, including analytical `jax.grad` and `vmap(jax.value_and_grad)` against central finite differences for moving mass and dynamic `adaptive_reg_rho`.
