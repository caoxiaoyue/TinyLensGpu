# Adaptive source pixelization

The [feature spec](spec.md) defines the target model, its compatibility path and the acceptance sequence. See the [runnable example and migration guide](../../docs/guides/adaptive-source.md) and [release verification](../../docs/validation/adaptive-source-release.md). The [parent spec](spec.md#comments) and all 25 tickets are resolved. The [final integration checks](../../docs/validation/adaptive-source-release.md#final-integration-verification) cover the review fixes and calibration fixture correction. The shared [glossary](../../GLOSSARY.md) distinguishes node placement, dependence on the lens and luminosity weighting.

| Decision | Why it matters |
| --- | --- |
| [0004 · MixCDF](../../docs/adr/0004-use-separable-mixture-cdf-source-pixelization.md) | Concentrate nodes around observed arcs while retaining separable axes and fixed topology. |
| [0005 · Physical energy](../../docs/adr/0005-normalize-source-regularization-energy-by-source-scale.md) | Integrate on the physical grid without reintroducing the former angular scaling. |
| [0006 · Derivative weighting](../../docs/adr/0006-weight-source-derivative-energies-by-geometric-mean-luminosity-priors.md) | Separate local smoothness strength from a preference for scaled brightness morphology. |

The [pixel-unit decision](../pixel-reg-and-dynamic-bbox-ad/spec.md) explains the historical problems with angular differences. The [congruence decision](../congruence-adaptive-regularization/spec.md) explains the advantages of node weighting for dark regions, conditioning and determinant reuse. Both remain relevant when reproducing existing fits.

## Historical evidence and limits

These are retained summaries of exploratory compact EPL plus shear simulations. They describe local optima with true foreground subtraction, a reference estimated from the full image, a fixed support annulus, dynamic MixCDF, cubic Hermite interpolation and a dense Gaussian source solve. They do not qualify the new defaults.

- **First order.** With true slope 2.30 and 64 new noise fields, changing the grid from 40² to 64² at 4×4 image integration shifted the mean fitted slope by −0.00945 with node weighting and −0.00343 with geometric-mean derivative weighting. At 8×8 the node-weighted shift was −0.00080. The effect of image integration must be separated from the effect of the prior.
- **Second order.** At 8×8, seven configurations, two grid resolutions, three weighting rules and 16 shared noise fields per configuration yielded 672 noisy fits. Mean absolute slope errors were 0.031536 for node weighting, 0.021090 for center weighting and 0.021064 for geometric means. The paired 95% interval for center minus geometric was [−0.000076, +0.000129]. The comparison did not establish a consistent advantage for center weighting.
- **Transfer limits.** The second-order comparison divided the interior energy by 39² and held endpoint differences in scaled brightness coordinates across all methods. The implementation drops that divisor and applies derivative weighting to each boundary penalty. The new example also uses bilinear interpolation at 4×4. See the current calibration and recovery studies below.

## Qualification inputs and outputs

Use the [compact simulation](../../examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light_compact/sim_data.py) as a starting point for paired injections. Record the generating truth, PSF, noise fields, masks and fit settings with each result. The following reports link regenerable inputs, commands and result summaries. No prototype checkout is required to read this record.

The [strength calibration](../../docs/validation/source-strength-calibration.md)
records the default prior bounds, anchor sensitivity and replication command.
The [CPU experiment](experiments/strength.py) generates the two EPL injections
and checks the [retained measurements](experiments/strength.csv).

The [paired EPL recovery report](../../docs/validation/source-recovery.md)
records the simulation matrix, replication results and coverage limits.
Its [CPU scan](experiments/qualification.py) verifies 504 [fits](experiments/qualification.csv).
The [paired reducer](experiments/recovery_summary.py) regenerates the
[per-truth and aggregate measurements](experiments/recovery.csv).

The [GPU qualification report](../../docs/validation/adaptive-source-resources.md)
compares synchronized RTX 3090 and CPU runs, including the fixed-seed SLQ
discrepancy and its correction. It links the measured rows and reproduction
commands for [ticket 22](issues/22-gpu-qualification.md).
