# Source prior migration and caller audit

Fresh dense and operator fits share the defaults of `PixelizedSourceModel`.
Their source grid is uniform and dynamic. The prior uses first-order
`metric_energy` with unit symmetric boundary anchors. Luminosity weighting
is off at rho zero. Enabling it selects geometric-mean derivative weighting
with the asinh envelope. Projection uses the source resolution. Interpolation
remains bilinear and library image integration remains `nsub=1`.

The [calibrated ranges](source-strength-calibration.md) apply to generated
natural-log strength priors, including a scalar later made dynamic.
A supplied ParamU retains its own prior and limits. Fixed values are never
clipped. Refit strengths when changing the prior. A numerical strength fitted
in pixel units has no general conversion to metric energy.

## Caller decisions

Paths below are relative to `examples/`. The migration keeps each script's
explicit order, fixed box, masks, interpolation, image integration, strength
search or prior and solver settings. Both dense and operator refer to the
corresponding `pix_src_demo` and `pix_src_demo_operator` directories.

| Caller | Decision |
| --- | --- |
| `mask_tool/auto/demo_basic.py` | Keep first order and its fixed log strength. Adopt metric energy. |
| Both simple `pix_src` and `pix_src_epl_sh` demos, fits, position-likelihood fits and the operator two-stage fit | Adopt the new prior. Keep first order except for the operator `pix_src/fit_src_pos_like.py` and `pix_compact_src/fit_src_pos_like.py`, which explicitly select second order. |
| Both simple joint `pix_src_lens_light` and `pix_src_lens_light_mge` fits, operator `pix_src_epl_sh_lens_light` and compact variant | Adopt first-order metric energy and derivative weighting when rho is active. Keep the foreground model and explicit priors. |
| Dense `pipe/slacs_examples` | Keep second order. Adopt metric energy and record the source settings in stage M. |
| Both `pipe/simult_fit_lens_source/mge_lens_light`, dense `pipe/pre_subtract_lens` base, Sérsic and MGE, operator MGE `model_split.py` | Adopt first-order metric energy. Check the saved B, M or M1/M2 settings on resume. The split fit also checks the transferred M1 strength. |
| Operator `pipe/pre_subtract_lens` base, Sérsic and MGE, `slacs_examples`, `euclid_examples`, `euclid_examples/minimal` (formerly `euclid_dr1_minimal`) | Adopt the new prior through all pixelized stages. Keep configured orders, stage-specific searches and reference images. Use the recorded objective to check reuse. |
| Operator `pipe/galan24_test/model.py` and `model_predefine_src_box.py` | Migrate both arms together. Retain their respective moving and predefined boxes and explicit first order. Refit the strength in each arm. |
| Operator `pipe/no_lens_light`, `subhalo_0946`, `param_suhbalo_search` | Apply the same migrated prior to calibration and inference, including both arms of each mass comparison. Keep the explicit strength transfer and grid choices. The subhalo comparison checks the source settings recorded in stage F before centering the G and H strength priors. |
| Both simple `bench_inversion.py`, `dump_jaxpr.py` and dense `profile_inversion.py` variants | Pin the historical pixel and node convention for timing and trace comparisons. Preserve first order or the selected profiling order. |
| Repository interpolation, fast SLQ/Overlap, operator dispatch and potential-correction resource benchmarks | Pin the original pixel-unit fixtures, including their individual orders. Adaptive qualification already selects geometry, order and weighting explicitly. |
| Single-step, iterative and L-BFGS-B correction | Direct construction uses the same new prior. `from_inversion` keeps the upstream grid, prior and scale. Potential regularization is unchanged. |

## Reproducing a historical fit

Prefer the [saved diagnostic record](../guides/pixelized-replay.md).
An intact record must specify the source convention. For simple posterior
caches missing the settings, rerun without `--skip-done` in a fresh output
directory. Preserve the original files for historical work.

For a manual reconstruction of the
[historical regression](../../tests/test_congruence_adaptive_regularization.py)
use the following source with its original SIE observation, fixed box
`(-0.45, 0.45, -0.45, 0.45)`, reference image, PSF, masks and `nsub=2`.

```python
from TinyLensGpu.PhysicalModel import PixelizedSourceModel

source = PixelizedSourceModel(
    4, source_grid_type="uniform", regularization_geometry="pixel",
    regularization_type="second-order", adaptive_reg_weighting="node",
    adaptive_reg_envelope="asinh", adaptive_reg_rho=1.5,
    strength_prior="historical", log_lambda_reg=5.5,
    interpolation="cubic_hermite",
)
```

This retains endpoint values and endpoint differences on both axes,
including both corner contributions. The historical generated strength
range is 0.001 to 10000, uniform in natural log. Substitute the actual
order, strength prior, envelope, projection and observing settings of the
earlier analysis when they differ. The unit-spacing finite-difference
helper also requires explicit `adaptive_reg_weighting="node"` for the
scaled-brightness rule.
