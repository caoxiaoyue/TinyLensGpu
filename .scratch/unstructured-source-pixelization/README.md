# Unstructured source pixelization

[Approved specification](spec.md) · [Architecture](../../docs/adr/0007-support-unstructured-source-pixelization.md) · [Physical prior](../../docs/adr/0008-regularize-scattered-source-nodes-by-physical-area.md)

[Supported API and migration](../../docs/guides/unstructured-source.md) ·
[Integrated results and limitations](../../docs/validation/unstructured-release.md) ·
[Fresh qualification commands](experiments/release/README.md)

Start with ticket 01. Read the parent specification and every prerequisite before claiming work. Each ticket owns its state. Record commands, input generation, model settings, results and retained evidence under Comments. Keep timing, example and core verification in separate processes. Use synthetic scenes and the project environment described in [agent guidance](../../AGENTS.md).

## Delivery order

The 30 tickets below replace the initial 19-ticket draft. The eight phases in the spec describe scope. The blocking links here determine execution order across phases. A ticket can start once all its prerequisites are resolved. The first dense reconstruction is ticket 02. Tickets 26–29 report independent qualification results for ticket 30.

Each ticket includes regression or reproducible verification of its observable outcome. Prefer public evaluation, reconstruction results and the likelihood. Use focused mathematical checks where a public outcome cannot isolate an invariant. Story numbers refer to the approved spec.

| Ticket | Blocked by | User stories |
| --- | --- | --- |
| [01 Preserve non-square source results](issues/01-results.md) | None | 2, 33 |
| [02 Reconstruct a fixed scattered source with Cholesky](issues/02-fixed-dense.md) | 01 | 1, 14, 20, 24, 33 |
| [03 Recover local slopes with linear MLS](issues/03-linear-mls.md) | 02 | 13, 14, 15 |
| [04 Fit a moving source grid from supplied anchors](issues/04-dynamic.md) | 02 | 9, 10, 11, 12, 29 |
| [05 Reconstruct with automatic magnification-based placement](issues/05-magnification.md) | 04 | 1, 3, 7, 8 |
| [06 Fit bright knots without losing faint arcs](issues/06-brightness.md) | 05 | 4, 5, 6, 21 |
| [07 Reproduce dense fits with bounded local mapping](issues/07-sparse-mapping.md) | 03, 04 | 13, 16, 17 |
| [08 Preserve gradients and diagnose inadequate coverage](issues/08-coverage.md) | 07 | 15, 17, 32 |
| [09 Recover a source with calibrated physical node areas](issues/09-areas.md) | 07 | 18, 19, 20 |
| [10 Fit with integrated MLS gradient energy](issues/10-mls-energy.md) | 09 | 18, 19, 20 |
| [11 Fit with weighted graph differences](issues/11-graph-energy.md) | 09 | 18, 19, 20 |
| [12 Compare first-order priors on matched reconstructions](issues/12-compare-priors.md) | 10, 11 | 18, 19, 20, 38 |
| [13 Control sampling and luminosity priors independently](issues/13-luminosity.md) | 06, 12 | 21, 22, 23 |
| [14 Reconstruct large sources with implicit PCG](issues/14-pcg.md) | 08, 09 | 16, 25, 30, 32 |
| [15 Run both first-order priors through PCG](issues/15-operator-priors.md) | 12, 14 | 18, 19, 25 |
| [16 Compare spatial block Jacobi with Jacobi](issues/16-preconditioning.md) | 15 | 25, 39 |
| [17 Optimize a lens with matrix-free evidence](issues/17-slq.md) | 15 | 28, 29, 30, 32 |
| [18 Fit luminosity-weighted operator models](issues/18-operator-luminosity.md) | 13, 17 | 21, 22, 23, 29 |
| [19 Constrain dense source coefficients](issues/19-nnls.md) | 03 | 14, 27 |
| [20 Recover foreground light and a scattered source together](issues/20-dense-joint.md) | 04 | 26, 29 |
| [21 Fit joint operator models with block-Schur coupling](issues/21-operator-joint.md) | 16, 17, 20 | 25, 26, 29 |
| [22 Constrain source and foreground amplitudes](issues/22-joint-positive.md) | 19, 21 | 14, 26, 27, 32 |
| [23 Inspect native nodes and continuous source maps](issues/23-queries.md) | 03 | 2, 33, 34, 35 |
| [24 Export native FITS and inspect coverage](issues/24-fits.md) | 08, 23 | 32, 35, 36 |
| [25 Run simulated lens inference from a clean checkout](issues/25-examples.md) | 06, 17, 21, 24 | 30, 36, 37 |
| [26 Qualify end-to-end gradient accuracy](issues/26-gradients.md) | 18, 22 | 11, 29, 30, 31, 32 |
| [27 Qualify GPU memory and runtime](issues/27-gpu.md) | 18, 22 | 16, 25, 28, 39 |
| [28 Measure source reconstruction quality](issues/28-source-recovery.md) | 18, 25 | 6, 15, 18, 38 |
| [29 Measure lens mass bias and optimizer reliability](issues/29-mass-recovery.md) | 18, 25 | 23, 30, 38 |
| [30 Select defaults and qualify the integrated release](issues/30-release.md) | 26, 27, 28, 29 | 2, 23, 31, 37, 38, 39 |

## Earlier draft crosswalk

Use the delivery table above for current ticket identifiers. The original unclaimed draft had no implementation history.

| Former ticket | Replacement tickets |
| --- | --- |
| 01 Expose the unstructured source contract | 01–02 |
| 02 Generate reproducible image-plane anchors | 05–06 |
| 03 Trace dynamic and fixed scattered grids | 04 |
| 04 Bound sparse neighborhood storage | 07–08 |
| 05 Render and back-project compact MLS stencils | 03, 07–08 |
| 06 Validate source node areas and zeroth order | 09 |
| 07 Compare first-order prior candidates | 10–12 |
| 08 Separate placement and luminosity priors | 13, 18 |
| 09 Deliver dense reference inference | 02–04 |
| 10 Solve matrix-free source systems | 14–16 |
| 11 Differentiate operator evidence | 17 |
| 12 Support joint lens-light inference | 20–21 |
| 13 Constrain source and lens amplitudes | 19, 22 |
| 14 Query, visualize and export reconstructions | 23–24 |
| 15 Demonstrate reproducible inference workflows | 25 |
| 16 Qualify gradients across precision and geometry | 26 |
| 17 Measure scientific recovery and prior sensitivity | 28–29 |
| 18 Measure GPU capacity and scaling | 27 |
| 19 Select defaults and verify integration | 30 |
