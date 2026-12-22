# Local work records

This directory holds specs, tickets, research, and reproduction material. Follow [the tracker conventions](../docs/agents/issue-tracker.md) when publishing, claiming, resolving, or retaining work. This index locates records; each source file owns its requirements, state, and supersession notes.

## Specs and implementation records

| Record | Entry point | Reading note |
| --- | --- | --- |
| Dense joint block-Schur NNLS | [Spec](joint-block-schur-nnls/spec.md) · [18 tickets](joint-block-schur-nnls/issues/) | Mixed-precision joint semi-linear inversion, Gaussian rendering, ordered projection and qualification. Independent starting points: [01](joint-block-schur-nnls/issues/01-fp64-reference.md), [07](joint-block-schur-nnls/issues/07-gaussian-rendering.md), [09](joint-block-schur-nnls/issues/09-ordered-projection.md). |
| Unstructured source pixelization | [Overview and ticket dependencies](unstructured-source-pixelization/README.md) · [Spec](unstructured-source-pixelization/spec.md) | Approved design for sparse differentiable MLS, physical priors and paired dense/operator qualification. Eight phases and 30 implementation tickets. |
| Adaptive source pixelization and source regularization | [Overview and evidence](adaptive-source-pixelization/README.md) · [Spec](adaptive-source-pixelization/spec.md) | The spec and all 25 tickets for MixCDF grids, metric energy and derivative weighting are resolved. See [migration](../docs/guides/adaptive-source.md), [replay](../docs/guides/pixelized-replay.md) and [final verification](../docs/validation/adaptive-source-release.md#final-integration-verification). |
| Pixel-unit source regularization & always-differentiated dynamic bbox | [Spec](pixel-reg-and-dynamic-bbox-ad/spec.md) · [Research](pixel-reg-and-dynamic-bbox-ad/research/README.md) | Removes `regularization_units="angular"` (unifying finite-difference source regularization to pixel units with `[log(1e-3), log(1e4)]` default prior) and removes `differentiate_source_bbox=False` / `detach_bbox=True` so dynamic source boxes always differentiate cleanly. Retains pre-removal baseline experiments (`499c6814`) under `research/`. |
| Congruence luminosity-weighted source regularization | [Spec](congruence-adaptive-regularization/spec.md) · [Tickets](congruence-adaptive-regularization/issues/) | Implemented on `main` across Tickets `01`–`05` (`3e8d6c2` through `f2cf227`); all tickets and the parent spec are resolved. Replaces legacy edge-weighted finite differences with symmetric-boundary congruence priors (`D Q_{0,sym} D`), `"asinh"`/`"pow1"` envelopes, amplitude-scale semantics (`scale = d`), and `z = D s` dense/operator reparameterization. |
| Image-driven adaptive source regularization and Overlap evidence | [Spec](adaptive-image-overlap-evidence/spec.md) · [Tickets](adaptive-image-overlap-evidence/issues/) | Implemented on `codex/adaptive-image-overlap-integration`. The spec links the release and qualification records. |
| FastSLQ and ChromaticOverlap evidence acceleration | [Overview](fast-slq-chromatic-overlap/README.md) · [Spec](fast-slq-chromatic-overlap/spec.md) · [Tickets](fast-slq-chromatic-overlap/issues/) | Implemented, GPU-qualified, and two-axis reviewed on `integration/fast-slq-chromatic-overlap`; all 5 tickets (`01`–`05`) and parent spec are resolved. See [technical note](../docs/technical-notes/fast-slq-and-chromatic-overlap-evidence.md) and [qualification report](../docs/validation/fast-slq-and-chromatic-overlap-qualification.md). |
| Fixed-source-template adaptive regularization | [Historical specification](adaptive-regularization/spec.md) | Records the fixed-template contract at the integration baseline. |
| Dense fixed-grid cache | [Spec](dense-pixelized-fixed-grid-cache/spec.md); [tickets](dense-pixelized-fixed-grid-cache/issues/) | The spec has partial supersession notes. Existing tickets have checked acceptance lists and `ready-for-agent` labels but no lifecycle state; classify them from evidence before claiming or marking complete. |
| Operator constrained solvers | [Historical spec](operator-fista-nnls/spec.md) | FISTA requirements are explicitly superseded by the solver-consolidation note at the top. |
| Square pixelized source grids | [Spec](square-pixelized-source-grid/spec.md) | Requirements record; completion is not asserted by this index. |
| Pixelized source interpolation | [Spec](pixelized-source-interpolation/spec.md); [tickets](pixelized-source-interpolation/issues/) | Opt-in cubic Hermite for dense, operator, and potential-correction workflows. Bilinear remains the default. |
| Stage posterior transfer | [Spec](stage-posterior-transfer/spec.md) | Requirements record; completion is not asserted by this index. |
| Pixelized workflow structural refactor | [Overview](pixelized-workflow-refactor/README.md); [spec](pixelized-workflow-refactor/spec.md) | Three agreed P1 changes; the spec defines compatibility, diagnostic availability, test seams, and delivery order. |
| Potential correction | [Overview and dependency index](potential-correction/README.md); [spec](potential-correction/spec.md); [tickets](potential-correction/issues/) | Implemented and independently reviewed on `codex/potential-correction-integration`; all 14 tickets and the parent are resolved. The linked numerical, scientific and performance records retain their configuration-specific limits. |
| L-BFGS-B potential correction | [Spec](lbfgs-potential-correction/spec.md) · [Tickets](lbfgs-potential-correction/issues/) | Fixed-strength Hermite fits with dense and matrix-free operator backends. See the [usage guide](../docs/guides/potential-correction.md#fixed-strength-l-bfgs-b), [matched mock](../examples/potential_correction/README.md#fixed-strength-l-bfgs-b-mock), and [J0946 workflow](../examples/potential_correction/j0946/README.md). |

## Research and reproduction records

| Record | Entry points |
| --- | --- |
| Solver comparison | [Script](fista-mge-validation/compare_solvers.py); [validation report](../docs/validation/pix-src-lens-light-mge-fista-comparison.md) |
| PNPG fixed-grid gradients | [Script](pnpg-mge-gradient-validation/validate_gradients.py); [retained results](pnpg-mge-gradient-validation/results.json); [validation report](../docs/validation/pnpg-mge-fixed-bbox-gradients.md) |
| Pseudo-Jaffe model comparison | [Primary-source notes](pseudo-jaffe-comparison/vegetti-comparison.md) |
| Subhalo prior sensitivity | [Overview](subhalo-prior-audit/README.md); [study](subhalo-prior-audit/sensitivity-study.md); [regularization literature](subhalo-prior-audit/vegetti-source-regularization.md) |

Existing script and data paths are retained for reproduction. Generated `output/` directories follow `.gitignore` and are not necessarily present in a fresh checkout. Read the linked report for the model, configuration, and command associated with a result.

## Adding material

Keep a feature's spec and one-file-per-ticket issues at the tracker paths. Temporary scripts, experiments, reproduction material, and results may also live alongside the work. Use a short feature README or a linked existing note as its entry point. Follow [the tracker conventions](../docs/agents/issue-tracker.md#research-experiments-and-retained-history) for optional subdirectories, retained evidence, cleanup, and promotion into maintained tests or tools. Add a link here when introducing a feature or changing its main entry point.
