# 01: Symmetric congruence prior, `asinh`/`pow1` envelopes, and dense `z = D s` inversion

**What to build:** A modeler using `PixelizedSourceModel`, `FiniteDifferenceRegularization`, `PixelizedImageProbModel`, or shared source–potential correction gets the symmetric-boundary congruence prior $Q = \lambda D Q_{0,\text{sym}} D$ with amplitude-scale semantics (`scale` $= d_i \in [1, e^{\rho/2}]$), `"asinh"` (default, fixed internal $\omega = 0.08$) and singularity-free `"pow1"` envelopes, dense `z = D s` solves (Cholesky, FNNLS, and joint semi-linear inversion), updated diagnostics and objective provenance, and temporary import compatibility for unmigrated operator helpers until Ticket 05 removes them.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

## Acceptance Criteria

- [x] `PixelizedSourceModel` accepts `adaptive_reg_envelope: str = "asinh"` validated against `{"asinh", "pow1"}`, rejects invalid values with `ValueError`, exposes read-only property `adaptive_reg_envelope`, and preserves `regularization_type="second-order"` as its default.
- [x] `source_template_scale_map`, normalized-template scale evaluation, and `adaptive_reg_scale` accept `envelope: str = "asinh"` and return node amplitude factors $d_i \in [1, e^{\rho/2}]$ ($d(u=1)=1$, $d(u=0)=e^{\rho/2}$, $d(\rho=0)=1$): `"asinh"` uses fixed internal $\omega = 0.08$ and `"pow1"` uses $w_i = u_i + (1 - u_i) e^{-\rho/2},\ d_i = 1 / w_i$, staying $C^\infty$-smooth with finite AD gradients at $\rho = 0$ and $\rho > 0$.
- [x] Shared finite-difference stencils and `FiniteDifferenceRegularization` implement symmetric boundary anchoring $Q_{0,\text{sym}}$ (centrosymmetric $J Q_{0,\text{sym}} J = Q_{0,\text{sym}}$ for first- and second-order; identity for zero-order) with direct amplitude-factor congruence ($R = D Q_{0,\text{sym}} D$, zero-order $R = \operatorname{diag}(d^2)$, exact $\log|R| = \log|Q_{0,\text{sym}}| + 2\sum_i \log d_i$), Kronecker-sliced `block_diag_R`/`block_diag_R_vec`, simplified `RegData(scale, scale_factor, inv_scale)`, and `factor_row_count` ($n^2$, $2n(n+1)$, $2n(n+2)$), with algebraic parity across all dense, matrix-free, diagonal, block, band, and square-root factor APIs for even and odd $n \ge 2$ (plus $n \in \{0, 1\}$ factor edge cases).
- [x] `PixelizedImageProbModel` caches uniform symmetric $Q_{0,\text{sym}}$ and its log-determinant on `fixed_source_bbox` independent of `adaptive_reg_rho` and `adapt_image`, solves unconstrained `"cholesky"` and constrained `"nnls"` (source-only and joint semi-linear inversion with unit-amplitude lens-light bases) in `z = D s` coordinates, computes prior energy as $\frac{1}{2} z^\top Q_{0,\text{sym}} z$ with exact $\pm 2\sum \log d_i$ cancellation in log-evidence, computes effective DOF in `z`-space, preserves `_regularization_matrix` returning physical $D Q_{0,\text{sym}} D$, and rejects overflowed/non-positive/non-finite `scale` with invalid validity flags, finite penalty, and NaN gradients.
- [x] `InversionDiagnostics` appends `adaptive_reg_envelope: str = "asinh"` populated from `source_model.adaptive_reg_envelope`, and `example_support` objective provenance records `"adaptive_reg_envelope"`.
- [x] Fixed-macro source–potential correction (`SingleStepPotentialCorrection`, `IterativePotentialCorrection`, `LBFGSPotentialCorrection`) shares the upgraded `FiniteDifferenceRegularization` cleanly between dense and operator backends, with affected worked boundary/envelope tests in regularization, source-model, dense inversion, adapt-image (dense), and potential-correction suites passing; minimal legacy edge-weight import compatibility remains only until Tickets 02–04 finish migrating operator callers.

## Comments

- **Resolved (2026-12-03, commit `3e8d6c2` on `main`):** Implemented symmetric $Q_{0,\text{sym}}$ stencils, `"asinh"` (fixed $\omega=0.08$) and singularity-free `"pow1"` envelopes, dense `z = D s` reparameterization, `InversionDiagnostics.adaptive_reg_envelope`, `example_support` provenance tracking, and shared potential-correction alignment.
- **Verification (`tinylens_gpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`):**
  - `pytest -q tests/test_pixelized_source_model.py tests/test_regularization.py tests/test_pixelized_inversion.py tests/test_potential_correction_dense.py tests/test_potential_correction_operator.py tests/test_potential_correction_iterative.py tests/test_potential_correction_iterative_operator.py -k "not test_operator_"` → **280 passed, 17 deselected** (0 warnings).
  - `pytest -q tests/test_potential_correction_lbfgs.py` → **18 passed**.
  - `pytest -q tests/test_pixelized_source_precision.py -k dense` → **1 passed**.
  - `pytest -q tests/test_adapt_image.py -k "not PixelizedImageProbModelOperator and not test_operator_ and not test_masked_adapt_image and not test_bilinear_adapt_image_discards"` → **12 passed, 18 deselected**.
