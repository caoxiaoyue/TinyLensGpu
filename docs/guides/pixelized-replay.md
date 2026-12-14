# Replaying a pixelized source fit

See the [default changes and caller audit](../validation/source-default-migration.md)
for manual reconstruction and cache migration.

Both image inversion backends capture the fitted point in host diagnostics.
The record includes the input observation and reference image, detector,
seed and support masks, physical axes, MixCDF maps, numerical settings,
natural-log strength and its actual prior limits. Keep the record with the
result. It can be large because it includes the native arrays.

```python
from TinyLensGpu.ObservationModel import replay_source_fit

result, diagnostics = likelihood.evaluate_with_diagnostics(theta)
record = diagnostics.source_record
replay, fitted_theta = replay_source_fit(
    record, lens_mass=mass_profiles, lens_light=foreground_profiles
)
repeated, check = replay.evaluate_with_diagnostics(fitted_theta)
```

Supply the original mass and foreground profile definitions, static values,
parameter modes and order. Omit `lens_light` for a source-only fit. Use the
same JAX precision. The helper rebuilds the source and observation model and
returns the fitted vector. It does not rerun posterior sampling. Dynamic
geometry follows the trial lens. Fixed MixCDF geometry restores the continuous
coordinate maps as well as the nodes.

The example helper `export_source_package` stores the record under
`package["source_record"]`. With `record_adapt_image=True` use
`package["reference_provenance"]["source_record"]` instead. The top-level
`adapt_image` is the rendered arc for the **next** stage. The original input
arc is in `record["observation"]["adapt_image"]`. The checkpoint format
supports NumPy arrays. Only load pickle files from trusted sources.

For posterior transfer, create `StagePosterior.from_likelihood` and pass
the stage to `save_stage`. Use `stage_from_payload` when restoring it.
The `fixed` and `gaussian` helpers bind transferred strengths to their
source settings. Gaussian strength priors retain the recorded limits unless
explicitly overridden. Supply a new strength or prior when changing the
source convention. For earlier results lacking source metadata, reconstruct
the original configuration explicitly and regenerate the record. A box alone
cannot reproduce an adaptive map.
