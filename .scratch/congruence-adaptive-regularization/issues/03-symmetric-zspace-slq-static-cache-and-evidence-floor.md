# 03: Symmetric `z`-space Probing-SLQ, static prior caching, and `evidence_floor`

**What to build:** A modeler running `evidence_logdet="slq"` (with or without `evidence_floor` pruning) gets symmetric-boundary uniform `z`-space Cyclic Reduction, Square-Root Block-QR, Golub–Kahan bidiagonalization, exact small-grid scoring, and permanent static Float64 prior caching that never recomputes adaptive prior factorizations even when `adaptive_reg_rho` or lens mass varies.

**Blocked by:** [01 — Symmetric congruence prior, `asinh`/`pow1` envelopes, and dense `z = D s` inversion](01-symmetric-congruence-envelopes-and-dense-zspace.md), [02 — Operator `z = D s` curvature, uniform GMG/Block/Block–Schur solvers, and NNLS](02-operator-zspace-curvature-gmg-block-schur-and-nnls.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

## Comments

- **Claimed (2026-12-03, branch `main`):** Starting Ticket 03 symmetric `z`-space Probing-SLQ, static Float64 prior caching, and `evidence_floor` implementation.
- **Resolved (2026-12-03, commit `e46d283` on `main`):** Migrated Probing-SLQ (`_slq_block_factors.py`, `_slq_logdet.py`), static uniform prior caching (`_get_slq_prior_state`), and `evidence_floor` (`_evidence_floor.py`) to symmetric uniform $Q_{0,\text{sym}}$ and `z = D s` coordinates, plus fixed `FiniteDifferenceRegularization.matrix(..., dtype=...)` truncation in `pixelized_image_model.py`.
  - Verified (`XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -q` in `tinylens_gpu`, zero warnings):
    - `tests/test_slq_evidence.py tests/test_evidence_floor.py tests/test_gmg_preconditioner.py -m "not slow"`: `229 passed, 41 deselected`
    - `tests/test_slq_evidence.py -k "test_slq_small_grid_matches_exact_dense_cholesky or test_second_order_adaptive_weak_data_falls_back_accurately_vs_float64"`: `9 passed, 152 deselected`
    - `tests/test_slq_evidence.py tests/test_evidence_floor.py tests/test_gmg_preconditioner.py` (pre-dense-`matrix`-fix run on identical SLQ/floor/GMG code): `test_evidence_floor.py` `20/20`, `test_gmg_preconditioner.py` `89/89`, remaining 32 slow `test_slq_evidence.py` tests passed (`266 passed` + the 3 test/dense-precision fixes verified in the 9-test run above)
    - `tests/test_pixelized_operator.py tests/test_adapt_image.py tests/test_pixelized_inversion.py tests/test_regularization.py -k "not overlap and not Overlap"`: `412 passed, 1 deselected`

- [x] First- and second-order SLQ block factorizations (Cyclic Reduction, Square-Root Block-QR in JAX and host NumPy/SciPy, and the CR whitened-energy accuracy guard) operate purely on uniform symmetric $Q_{0,\text{sym}}$ with no adaptive edge-weight arguments; second-order BQR uses the $(n + 2) \times n$ symmetric 1D factor $L_{\text{sym}}$ and initializes `R_carry` to the exact top-boundary factor $R_{\text{top}} \in \mathbb{R}^{2n \times 2n}$, matching dense $\operatorname{diag}(d_{\text{hat}}) + Q_{0,\text{sym}}$ for even and odd grids including $n \in \{2, 3, 5, 10, 11\}$.
- [x] `ProbingSLQLogdet` executes first- and second-order scoring in `z`-space using $d_{\text{lfull},z} = w^2 \odot d_{\text{lfull}}$, uniform $Q_{0,\text{sym}}$ (`min_prior = unit_min_eigenvalue`), `u_size = n_observed + reg_builder.factor_row_count` in Golub–Kahan, and `w`-wrapped physical forward/adjoint actions; tiny exact grids ($n \le 6$) whiten `design * w[None, :]` against uniform symmetric $L_0$; zero-order SLQ retains log-space dynamic range using $\log r_i = \log\lambda + 2\log d_i$ and inverse amplitude scale $w_i = 1 / d_i$.
- [x] `ProbingSLQLogdet.prepare_prior_state` (preserving signature `(self, scale=None, dtype=None)` for test spy compatibility while ignoring `scale`) and `PixelizedImageProbModelOperator._get_slq_prior_state` permanently cache the concrete Float64 uniform symmetric prior state keyed by `(dtype, device)` even under dynamic `adaptive_reg_rho` and dynamic lens mass, verified via existing spy seams with zero runtime prior BQR recomputation across varying `rho`.
- [x] `evidence_floor` coarse upper bounds and post-solve residual certificates operate rigorously in `z`-space ($d_{\text{lfull},z}$, `z`, `rhs_z`, `z`-space `source_operator`, uniform symmetric prior bound, and `scale` validity guard) while preserving custom-VJP pruning and AD contracts.
- [x] SLQ and evidence-floor test suites pass across zero-, first-, and second-order, `"asinh"` and `"pow1"`, source-only and joint semi-linear inversion, Float64 exactness, Float32 accuracy/fallback, and invalid-scale rejection.
