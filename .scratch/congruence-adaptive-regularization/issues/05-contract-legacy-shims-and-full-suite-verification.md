# 05: Remove legacy edge-weight shims and run cross-backend AD, high-$\rho$, and full suite verification

**What to build:** A maintainer finishes the expand–contract cleanup by removing all temporary legacy edge-weight symbols left during Ticket 01, adds cross-backend end-to-end regressions for `"asinh"`/`"pow1"` AD, high-$\rho$ Float32 stability, NNLS, joint fits, and dynamic-$\rho$ SLQ caching, and qualifies the full core library suite and non-B1938 example regression suites cleanly in `tinylens_gpu`.

**Blocked by:** [03 — Symmetric `z`-space Probing-SLQ, static prior caching, and `evidence_floor`](03-symmetric-zspace-slq-static-cache-and-evidence-floor.md), [04 — Symmetric `z`-space Overlap / ChromaticOverlap evidence and dynamic-$\rho$ Gram caching](04-symmetric-zspace-overlap-and-dynamic-rho-caching.md)

**Status:** ready-for-agent
**State:** open

**Spec:** [Parent specification](../spec.md)

- [ ] All temporary legacy edge-weight helpers (`AdaptiveEdgeWeights`, `compute_adaptive_edge_weights`, `geom_mean2`, `geom_mean3`, and any leftover edge-weight references) are completely removed from the library and tests, leaving a single clean congruence implementation with zero dead code.
- [ ] Dedicated cross-backend regressions verify: (a) smooth finite AD of `"pow1"` and `"asinh"` at $\rho = 0$ and $\rho > 0$; (b) end-to-end `jax.value_and_grad` vs. central finite differences for dynamic `adaptive_reg_rho`, `log_lambda_reg`, and lens mass across dense and operator backends (`pcg`, `schur_apg`, `slq`, `overlap`); (c) high-$\rho$ ($\rho = 12$) Float32 convergence and dense/operator parity across unconstrained, NNLS (`nnls`/`pnpg`/`schur_apg`), and joint semi-linear inversion; (d) dynamic-$\rho$ SLQ static prior cache reuse; and (e) overflowed-scale rejection across all backends.
- [ ] Fast core test suite (`pytest -m "not slow"`) passes 100% in `tinylens_gpu` with zero x64/dtype warnings, and all slow tests across SLQ, GMG, Overlap, operator autodiff, evidence floor, Schur-APG, adapt-image, pixelized operator/inversion, regularization, and potential-correction suites pass.
- [ ] Non-B1938 example regression tests run in a separate process in `tinylens_gpu` and pass 100%, confirming `example_support` provenance and plotting/export compatibility without altering `examples/` `ADAPTIVE_REG_RHO_PRIOR_MAX` defaults or touching any `B1938+666` files or tests.
- [ ] Repository boundary checks pass with zero `workspace/` dependencies in code, tests, or maintained docs, and `git status` is clean of untracked scratch files.
