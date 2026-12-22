# Replaying a pixelized source fit

See the [default changes and caller audit](../validation/source-default-migration.md)
for manual reconstruction and cache migration.

Both image inversion backends capture the fitted point in host diagnostics.
The record includes the input observation and reference image, detector,
fit and arc masks, physical axes, MixCDF maps, numerical settings,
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

Current source records are version 3 and explicitly record
`adaptive_reg_normalization_region="arc_mask"`: adaptive regularization was
normalized over the arc. Versions 1 and 2 predate that explicit region. They
replay only when the fit mask and arc mask are identical, making the two
normalization regions equivalent, or when adaptive regularization is disabled.
Otherwise refit the source instead of relabeling the checkpoint.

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

## Finding the record in example outputs

Keep each stage's files together. In the no-lens-light operator workflow,
the M0 evidence scan and M1–M3 posterior archives each name the corresponding
`stage_<tag>_source.pkl` in their `source_record` field. The model archive
points to the same record and contains `source_x_axis` and `source_y_axis`.
For a trusted local run, load the M2 record as follows.

```python
import pickle
from pathlib import Path

import numpy as np

directory = Path("output/pixelized")
with np.load(directory / "stage_m2_posterior.npz") as posterior:
    with (directory / posterior["source_record"].item()).open("rb") as stream:
        record = pickle.load(stream)
```

The simple fits save `source_record.pkl` beside `fit_results.pkl.gz`.
The staged EPL position and joint lens-light examples use the plot stem
with the suffix `.source.pkl`. A posterior alone cannot reconstruct a fit.

The dense Stage M, joint Stage B and split M1/M2 workflows compare the
current likelihood with the saved objective before reusing a posterior.
For fits with lens light, the objective must record the same `evidence_mode`
and `lens_light_regularization`. A stage cache missing the mode requires a
refit, even though `replay_source_fit` can still evaluate an older fitted
point using the historical `joint` convention.
Changing a strength prior, image, mask, PSF, integration factor or upstream
model can require a refit. For a missing or mismatched objective, keep
the historical output and run in a fresh directory without `--skip-done`.

## Arc mask migration

Source fit records v2 store `mask` and `arc_mask`. Replay verifies the original
fingerprint before translating a v1 record. An omitted seed means the fit.
An explicit support must match the effective seed exactly. With no support,
the old model emitted on the entire PSF render footprint: replay is safe only
if every such pixel is in the effective seed. A delta PSF with the whole fit
as seed is one example. Otherwise refit rather than relabeling a checkpoint.
Sampler caches with both legacy mask fingerprints equal to the current arc
are reused only when the entire original objective and fingerprint match.
A fingerprint alone cannot establish equivalence for unrestricted emission.
Unstructured replay preserves fixed nodes or resolved image-plane anchors;
refit old dynamic records that lack their original anchors.
