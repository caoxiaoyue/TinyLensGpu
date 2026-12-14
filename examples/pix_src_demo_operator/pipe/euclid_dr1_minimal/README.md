# Euclid VIS lensed LAE pipeline

Install TinyLensGpu and activate the `tinylens_gpu` environment before running
the pipeline. To run an immediate self-contained smoke check from a fresh
checkout without external data files, use `--mock`:

```bash
python euclid_dr1_pipe.py --mock --fast --stop-after b --out-dir output_mock
```

For real data, pass an explicit FITS directory via `--data-dir`, or place
curated targets in the gitignored `dataset/<target>/` directory and run
`--target <name>` (writes to `output_<target>/`):

```bash
python euclid_dr1_pipe.py --target r3045 --stop-after b
python euclid_dr1_pipe.py --target r3045 --skip-done
```

The first command runs stages A and B, producing model and light-subtraction
diagnostics; the second continues through the remaining stages. Input and output
directories may instead be specified with `--data-dir` and `--out-dir`, or
simulated data may be generated with `--mock`. An observed-data directory must
contain `data.fits`, `noise_map.fits`, and `psf.fits`. The optional
`contamination_mask.fits` marks excluded pixels with a value of 1;
`arc_mask.fits` is not used in this workflow. Negative PSF values are clipped
and the PSF is normalized on loading.

For observed data, stage A reads `stage_a_predicted_image_family.json` from the
data directory by default. These image positions are predictions from an earlier
model, not independent observations. The default source-plane separation
threshold is 0.25 arcsec and can be changed with
`--stage-a-position-threshold`; the historical threshold in the JSON file does
not override the command-line setting. The pipeline raises an error if the file
is missing or its coordinate frame does not match the image. An alternative
file in the same format may be supplied with `--position-file`, or at least two
image positions may be specified directly with repeated `--stage-a-position X Y`
arguments. These two options cannot be used together. Stage A position
constraints are not used by default for simulated data.

The workflow runs A → B → C → D → F. The outer fit radius defaults to
2.0 arcsec and can be changed with `--r-out`. Stage B builds a safeguarded
automated lensed-arc mask (`TinyLensGpu.utils.build_lensed_arc_mask`) from
the Stage A light-subtracted residual, PSF, and Stage A posterior/source
predictions inside the Stage C fit annulus. The cyan outline in
`stage_b_check.png` and `stage_b_source_seed_mask.fits` show the kept arc mask
region. The FITS mask uses 1 for excluded pixels.
Use `--seed-r-in` and `--seed-r-out` together to override it with a manual radial
annulus.

Stage C fits the lens-subtracted annulus, sampling SIE, shear, and
`log_lambda_reg` with a log-uniform prior on λ from 10⁻³ to 10⁴. The Stage B
arc mask is passed as both `source_seed_mask` and `source_support_mask`, so
it defines the dynamic source box for each mass proposal and zeroes pre-PSF
pixelized source brightness outside the arc mask.
Stage D fits the double Sérsic light on the original full circle with the
Stage C median mass and regularization strength, their corresponding box, and
the same `source_seed_mask` / `source_support_mask`.
Stage F rescales the core noise from the Stage D residuals and updates the
image-position constraint using Stage C. It then samples EPL, shear, and
`log_lambda_reg` jointly over the full circle, with a log-uniform prior on λ
from 10⁻³ to 10⁴ and the Stage B arc mask as `source_seed_mask` /
`source_support_mask`.
All pixelized stages use first-order metric energy by default. Stage F
uses derivative weighting when `--adaptive-source-reg` is enabled. The
stage F summary records the resolved source settings.

With `--co-center`, the mass and light centers are shared in Stage A.
Stage C fixes its mass center to that shared median. Stage D fits the light
center while holding the Stage C mass fixed. Stage F fixes the mass center to
the Stage D light center and records the shift in `stage_f_summary.json`.
The maximum source-plane separation threshold for the stage F position
likelihood defaults to 0.25 arcsec and can be changed with
`--stage-f-position-threshold`.

The pixelized stages C, D, and F use GMG-PCG by default, with the `block`
method and a block width of 10 to approximate the determinant term in the
evidence. PCG does not enforce non-negativity, so source pixels and lens-light
amplitudes in the joint inversion may be negative. Stage A continues to use the
NNLS solver for the parametric model.

These defaults may be changed with `--pixel-solver`, `--pixel-preconditioner`,
`--evidence-logdet`, and `--source-interpolation`. The evidence methods are `block` (default) and
`overlap`. `--pixel-block-size`
controls the block width for the `block` method; `--evidence-block-size`
controls the block width only for the `overlap` method.
`--source-interpolation` selects `bilinear` (default) or `cubic_hermite` on
fresh runs; when resuming with `--skip-done`, the pipeline inherits the
checkpoint choice and rejects conflicting explicit values.

Use `--skip-done` to resume the same run. If the inputs, parameters, or
position constraints change, use a new output directory or rerun the stages.
The `--fast` option only reduces the sampling budget; it is not a substitute
for convergence checks on final results.
