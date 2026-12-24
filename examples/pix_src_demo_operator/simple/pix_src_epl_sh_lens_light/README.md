# EPL + Shear with Sérsic or MGE lens light

## Single-stage dense foreground comparison

Use the same high-resolution Sérsic mock for both foreground models. Run
`python sim_data.py` once if the `data/` directory is missing.

```bash
python fit_lens_src_pos_like_mixcdf_dense.py --solver nnls --adaptive-reg
python fit_lens_src_pos_like_mixcdf_dense_mge.py --solver nnls --adaptive-reg
python fit_lens_src_pos_like_mixcdf_dense_mge.py --solver nnls --adaptive-reg --noiseless
```

Both dense fits use a 30 × 30 MixCDF source, the ideal arc for the grid and
adaptive regularization, truth-based positions and the same mass priors.
The MGE fit uses two independent centres and ellipticities. Within a group,
20 Gaussians share the geometry, with fixed widths from 0.02″ to 2″.
NNLS jointly solves all 40 fluxes and 900 source intensities. The default
`source_only` score uses the source curvature block for the determinant.

The MGE script defaults to NNLS and adaptive regularization. Its
`--noiseless` flag sums the ideal arc and lens light without changing
the original noise weights, PSF or masks. Results go into a fresh run
under `output_single_mixcdf_dense_mge/` or a new `--output-dir`.
Use `posterior.csv` for the marginal medians and 68% intervals. As the two
MGE groups can exchange labels, the reconstruction and its diagnostics
use the sampled point with the highest likelihood.

## Operator examples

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
The source grid defaults to 40 x 40 and bilinear interpolation; set
`TINYLENS_SOURCE_INTERPOLATION=cubic_hermite` to use Hermite interpolation.

The circular data mask includes the lens galaxy center and defines all image
pixels participating in the joint lens-light + source fit. A separate annular
source-arc mask infers the dynamic source-plane bounding box (from subpixel
rays with zero extra padding) and is also passed as `arc_mask` to
explicitly zero pre-PSF source mapping outside the arc annulus.

The single-stage fit is an idealized control: its seed uses the noiseless
simulated arc divided by the total noise, its position likelihood uses mock
truth, and its mass priors inherit the original truth-centered settings
(except the broad uniform EPL slope). The Sersic shape is sampled and its
unit-Ie amplitude is solved jointly with the pixelized source using PCG.
The pixelized fits use the `block` evidence approximation with a 10 x 10
source block size; PCG retains its default GMG-based preconditioner.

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
