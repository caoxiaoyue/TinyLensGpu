# 04: Symmetric `z`-space Overlap / ChromaticOverlap evidence and dynamic-$\rho$ Gram caching

**What to build:** A modeler running `evidence_logdet="overlap"` (both single-window exact grids and large-grid ChromaticOverlap) gets uniform symmetric $Q_{0,\text{sym}}$ window priors paired with `z`-space window Gram scaling ($w_W w_W^\top$), keeping fixed-geometry window Gram caches valid across dynamic `adaptive_reg_rho` and maintaining Float32 stability and exact Float64 parity.

**Blocked by:** [02 — Operator `z = D s` curvature, uniform GMG/Block/Block–Schur solvers, and NNLS](02-operator-zspace-curvature-gmg-block-schur-and-nnls.md)

**Status:** ready-for-agent
**State:** open

**Spec:** [Parent specification](../spec.md)

- [ ] `OverlapLogdet` builds window diagonals and off-diagonal bands strictly from uniform symmetric $Q_{0,\text{sym}}$ (`scale=None`) and scales full-grid Grams by $w w^\top$ and ChromaticOverlap window Grams by $w_W w_W^\top$ (for $w = 1 / d$).
- [ ] When `fixed_geometry` is enabled, cached `_fixed_grams` are reused without re-convolution or Gram reassembly across varying dynamic `adaptive_reg_rho` values for both `"asinh"` and `"pow1"` envelopes.
- [ ] Non-finite or non-positive `scale` yields `NaN` from `OverlapLogdet`, propagating through `PixelizedImageProbModelOperator` to mark `evidence_valid=False`, apply the finite penalty, and return NaN gradients without corrupting valid reconstructions or existing compaction-overflow reporting.
- [ ] Float64 single-window and full-color Overlap match exact dense Cholesky and independent Inclusion–Exclusion references within `1e-10` across zero-, first-, and second-order priors, partial edge tiles, both regularization units, bilinear and cubic Hermite interpolation, `"asinh"` and `"pow1"`, and joint semi-linear inversion (with Exact QR Schur).
- [ ] Overlap evidence and Overlap autodiff test suites pass cleanly, including analytical `jax.grad` and `vmap(jax.value_and_grad)` against central finite differences for moving mass and dynamic `adaptive_reg_rho`.
