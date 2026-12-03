# 05: Remove legacy edge-weight shims and run cross-backend AD, high-$\rho$, and full suite verification

**What to build:** A maintainer finishes the expand–contract cleanup by removing all temporary legacy edge-weight symbols left during Ticket 01, adds cross-backend end-to-end regressions for `"asinh"`/`"pow1"` AD, high-$\rho$ Float32 stability, NNLS, joint fits, and dynamic-$\rho$ SLQ caching, and qualifies the full core library suite and non-B1938 example regression suites cleanly in `tinylens_gpu`.

**Blocked by:** [03 — Symmetric `z`-space Probing-SLQ, static prior caching, and `evidence_floor`](03-symmetric-zspace-slq-static-cache-and-evidence-floor.md), [04 — Symmetric `z`-space Overlap / ChromaticOverlap evidence and dynamic-$\rho$ Gram caching](04-symmetric-zspace-overlap-and-dynamic-rho-caching.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

## Comments

- **Claimed (2026-12-03, branch `main`):** Starting Ticket 05 legacy edge-weight shim removal, cross-backend congruence regressions, and full-suite verification.
- **Resolved (2026-12-03, commit `f2cf227` on `main`):** Removed all temporary legacy adaptive edge-weight shims (`AdaptiveEdgeWeights`, `_UNIFORM_EDGE_WEIGHTS`, `geom_mean2`, `geom_mean3`, `compute_adaptive_edge_weights`) from `TinyLensGpu/utils/inversion/_reg_stencils.py`, added cross-backend end-to-end congruence tests (`tests/test_congruence_adaptive_regularization.py`), isolated `PIXELIZED_PSF_CONVENTION` import inside `TinyLensGpu/example_support/adaptation.py`, and updated example tests/consumer fixtures (`examples/tests/fixtures/potential_correction_consumers/`) for symmetric-boundary $Q_{0,\text{sym}}$ and `z`-space operator preconditioning.
  - Verified (`XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -q` in `tinylens_gpu`, separate processes for `tests/` and `examples/tests/`, zero warnings):
    - `tests/test_congruence_adaptive_regularization.py`: `26 passed` (covering AC 2(a)–(e))
    - `pytest -q -m 'not slow'`: `1425 passed, 68 deselected` (0 failures)
    - `pytest -q -m 'slow'` across all 13 touched core test suites (`test_slq_evidence.py`, `test_gmg_preconditioner.py`, `test_overlap_evidence.py`, `test_operator_autodiff.py`, `test_evidence_floor.py`, `test_schur_apg_solver.py`, `test_adapt_image.py`, `test_pixelized_operator.py`, `test_pixelized_inversion.py`, `test_regularization.py`, `test_potential_correction_dense.py`, `test_potential_correction_lbfgs.py`, `test_congruence_adaptive_regularization.py`, prior to moving `PIXELIZED_PSF_CONVENTION` inside `pixelized_observation_provenance`): `62 passed, 797 deselected`
    - `pytest -q examples/tests/ --ignore=examples/tests/test_b1938_pipeline.py -k 'not b1938 and not B1938'`: `447 passed, 9 deselected`
    - `pytest -q tests/test_repository_boundaries.py`: `1 passed`
    - `pytest -q examples/tests/test_repository_boundaries.py`: `2 passed`

- [x] All temporary legacy edge-weight helpers (`AdaptiveEdgeWeights`, `compute_adaptive_edge_weights`, `geom_mean2`, `geom_mean3`, and any leftover edge-weight references) are completely removed from the library and tests, leaving a single clean congruence implementation with zero dead code.
- [x] Dedicated cross-backend regressions verify: (a) smooth finite AD of `"pow1"` and `"asinh"` at $\rho = 0$ and $\rho > 0$; (b) end-to-end `jax.value_and_grad` vs. central finite differences for dynamic `adaptive_reg_rho`, `log_lambda_reg`, and lens mass across dense and operator backends (`pcg`, `schur_apg`, `slq`, `overlap`); (c) high-$\rho$ ($\rho = 12$) Float32 convergence and dense/operator parity across unconstrained, NNLS (`nnls`/`pnpg`/`schur_apg`), and joint semi-linear inversion; (d) dynamic-$\rho$ SLQ static prior cache reuse; and (e) overflowed-scale rejection across all backends.
- [x] Fast core test suite (`pytest -m "not slow"`) passes 100% in `tinylens_gpu` with zero x64/dtype warnings, and all slow tests across SLQ, GMG, Overlap, operator autodiff, evidence floor, Schur-APG, adapt-image, pixelized operator/inversion, regularization, and potential-correction suites pass.
- [x] Non-B1938 example regression tests run in a separate process in `tinylens_gpu` and pass 100%, confirming `example_support` provenance and plotting/export compatibility without altering `examples/` `ADAPTIVE_REG_RHO_PRIOR_MAX` defaults or touching any `B1938+666` files or tests.
- [x] Repository boundary checks pass with zero `workspace/` dependencies in code, tests, or maintained docs, and `git status` is clean of untracked scratch files.
