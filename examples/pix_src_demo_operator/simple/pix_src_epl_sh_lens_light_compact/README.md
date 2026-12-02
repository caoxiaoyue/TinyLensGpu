# EPL + Shear with a Compact Sersic Source

The mock replaces the Gaussian source in `../pix_src_epl_sh_lens_light`
with a circular Sersic profile (`R_sersic=0.1` arcsec, `n_sersic=3.5`),
keeping the same source center and unit intrinsic total flux. The foreground
mass and light are unchanged. The single-stage fit and Stage B still
reconstruct the source on a pixel grid, without assuming a Sersic source.

Run from this directory in the `tinylens_gpu` environment:

```bash
python sim_data.py
python fit_lens_src_pos_like.py
python fit_lens_src_pos_like_pipe.py
```

`sim_data.py` writes the mock to `data/` and refuses to overwrite a nonempty
data directory. Each fit writes to a fresh run directory under `output_single/`
or `output_pipeline/`. `--data-dir` selects another mock directory. Both fit
scripts accept `--n-live` and `--n-eff`; the defaults are 200 and 800.
The source grid defaults to 80 x 80 and bilinear interpolation; set
`TINYLENS_SOURCE_INTERPOLATION=cubic_hermite` to use Hermite interpolation.

The circular data mask includes the lens galaxy center. A separate annular
source-seed mask controls the source-plane bounding box, not which image
pixels participate in the joint fit.

The single-stage fit is an idealized control: its seed uses the noiseless
simulated arc divided by the total noise, its position likelihood uses mock
truth, and its mass priors inherit the original truth-centered settings
(except the broad uniform EPL slope). The Sersic shape is sampled and its
unit-Ie amplitude is solved jointly with the pixelized source using PCG.

The two-stage fit uses a joint SIE + shear, MGE source and Sersic lens-light
model in Stage A, with NNLS for all source and lens-light amplitudes. Stage B
derives the seed from observed data minus the Stage A lens-light model, and
predicts the image positions from Stage A mass and source-center medians.
It transfers broadened Stage A marginal posteriors for the mass and Sersic
shape parameters; the Sersic priors are truncated Gaussians, with no uniform
mixture. The Stage B linear amplitudes are solved jointly with PCG.

Both stages use the same image, so Stage B's data-informed priors and
model-derived position constraint do not constitute independent data.
Neither PCG joint fit enforces non-negative linear amplitudes. Joint operator
effective degrees of freedom are not implemented, so the diagnostic plots
report chi-square per fitted datum rather than reduced chi-square.
