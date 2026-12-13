# Pixel-Unit Source Regularization & Always-Differentiated Dynamic Source Bbox

> **Planned partial supersession.** The [adaptive source pixelization spec](../adaptive-source-pixelization/spec.md) replaces the pixel-only geometry requirement with a metric energy default and explicit pixel-unit compatibility. The removal of angular regularization and full differentiation of dynamic boxes remain in force. The implementation status below refers to this historical scope.

**Status:** implemented
**Baseline commit:** `499c6814cf691e6dc56ceac54a4e47261f2aad6c`
**Supporting evidence:** [research/README.md](research/README.md) · [research/reg_unit_diagnostics.png](research/reg_unit_diagnostics.png)

## Problem & Rationale

Two historical pixelized-source options introduced systematic mass-slope ($\gamma$) biases, broken defaults, and inconsistent gradients under dynamic source boxes:

1. **`regularization_units="angular"`** scaled finite-difference precision by $\Delta\beta(\theta)^{-p} = ((n-1)/W(\theta))^p$ ($p=2$ for first-order, $p=4$ for second-order). Under dynamic source boxes ($W(\gamma) \propto \gamma - 1$) and across grid resolutions $n$:
   - **Default prior lower-bound clipping**: `PixelizedSourceModel`'s own default (`second-order` + `angular` + `[log(1e-4), log(1e4)]`) had optimal $\ln\lambda_{\rm ang}^* = -10.37 < -9.21$ at $n=40$, pinning 99.9% of 15D Nautilus posterior weight at the lower bound and biasing $\gamma$ by $+0.1206$ ($+5.7\sigma$ vs unclipped, $+6.9\sigma$ vs truth `2.30`). Compact sources triggered $+7.4\sigma$ to $+18.2\sigma$ bias even on first-order.
   - **Fixed-$\lambda$ / multi-stage prior transfer bias**: Calibrating $\lambda$ at SIE ($\gamma=2.0$) and holding it fixed biased $\gamma$ toward `2.0` by $1.4\sigma\text{--}3.6\sigma$ across all tested regimes under `angular`, versus $-0.12\sigma\text{--}0.00\sigma$ under `pixel`.
   - **Artificial posterior ridge correlation**: `angular` inflated $\mathrm{Corr}(\gamma, \ln\lambda)$ from $-0.009$ to $+0.334$ (1st-order) and $+0.125$ to $+0.470$ (2nd-order).
   - **Not resolution-invariant in 2D**: Because the discrete quadratic form sums over nodes without the 2D area factor $(\Delta\beta)^2$, `angular` scaled as $(n-1)^{-2}$ for both 1st- and 2nd-order, whereas `pixel` 1st-order IS the exact 2D continuum Dirichlet energy $\iint |\nabla s|^2\,dx\,dy$ (invariant in both $n$ and $W$).
   - **Static box redundancy**: Under `fixed_source_bbox`, `angular` and `pixel` are identical up to a $\gamma$-independent constant shift in $\ln\lambda$.

2. **`differentiate_source_bbox=False` / `detach_bbox=True`** computed a dynamic bbox in the forward pass while applying `jax.lax.stop_gradient` in the backward pass, producing systematically biased gradients for gradient-based optimizers (L-BFGS-B, Adam, HMC/NUTS) while offering zero runtime or numerical benefit to derivative-free samplers (Nautilus, Dynesty). Finite-difference verification across 22 unconstrained dense/operator paths (0th/1st/2nd-order, adaptive $\rho$, `cubic_hermite`, joint lens light, `SLQ`/`Overlap`/`Block`, `outlier_frac`) plus non-degenerate `pnpg` confirmed accurate gradients ($10^{-11}\text{--}10^{-8}$ relative error) with bbox differentiation always enabled.

## Agreed Decisions

1. **Hard API removal**: Remove `regularization_units`, `VALID_REGULARIZATION_UNITS`, `differentiate_source_bbox`, and `detach_bbox` cleanly from signatures and attributes across `PixelizedSourceModel`, `FiniteDifferenceRegularization`, `PixelizedLensSimulator`, `PixelizedLensOperator`, `PixelizedImageProbModel`, and `PixelizedImageProbModelOperator`.
2. **Default `log_lambda_reg` prior**: Change `PixelizedSourceModel` scalar-input default prior from `[log(1e-4), log(1e4)]` to `[log(1e-3), log(1e4)]`, keeping `regularization_type="second-order"` as the default.
3. **Deep internal cleanup**: Remove `scale_factor`, `_spacing_factor`, and unused `(xmin, xmax, ymin, ymax)` arguments from `FiniteDifferenceRegularization`, `RegData`, `_reg_stencils.py`, `gmg_preconditioner.py` (removing the `((n-1)/span)**p` fallback), `_slq_logdet.py`, `_overlap_logdet.py`, `_evidence_floor.py`, `pixelized_operator.py`, and `_potential_correction*.py`.
4. **Potential correction alignment**: `PotentialRegularization` already uses pixel units; unifying `FiniteDifferenceRegularization` aligns source regularization in potential-correction models to pixel units as well. Refresh `examples/tests/fixtures/potential_correction_consumers/` using `.scratch/potential-correction/experiments/capture_review_consumers.py`.
5. **Objective provenance guard**: Keep fixed `"regularization_units": "pixel"` in `TinyLensGpu/example_support/adaptation.py` `objective_provenance` so pre-migration `"angular"` stage artifacts fail provenance checks instead of being silently reused.
6. **Non-B1938 examples & docs**: Update all non-B1938 pixelized examples (`examples/pix_src_demo/` and `examples/pix_src_demo_operator/`, excluding `subhalo_B1938`) to pixel-unit `log_lambda_reg` bounds/constants and update `docs/guides/guide.md`.

## Acceptance Criteria

- [x] No references to `regularization_units="angular"`, `VALID_REGULARIZATION_UNITS`, `differentiate_source_bbox`, or `detach_bbox` remain in `TinyLensGpu/`, `tests/`, non-B1938 `examples/`, or `docs/guides/guide.md` (except the fixed `"regularization_units": "pixel"` provenance marker in `adaptation.py`, negative `TypeError` tests, and historical notes).
- [x] `PixelizedSourceModel` default `log_lambda_reg` prior is `[log(1e-3), log(1e4)]`.
- [x] `FiniteDifferenceRegularization` operates purely in pixel units without `scale_factor` or bbox coordinates.
- [x] Dynamic source bbox gradients are always differentiated (verified by `tests/test_dynamic_source_bbox_autodiff.py` without any opt-in flag).
- [x] Core test suite (`tests/` — all 49 test files, 1,478 non-slow tests across 3 batches + targeted re-runs) passes 100%.
- [x] Non-B1938 example test suite (`examples/tests/`, excluding `test_b1938_pipeline.py` and `-k "not b1938 and not B1938"`, 446 non-slow tests) passes 100% in a separate process, with `examples/tests/fixtures/potential_correction_consumers/` refreshed via `.scratch/potential-correction/experiments/capture_review_consumers.py`.
