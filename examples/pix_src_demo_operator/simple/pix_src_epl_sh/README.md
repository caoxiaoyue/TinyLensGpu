# EPL + Shear without Lens Light

This example mirrors `../pix_src_epl_sh_lens_light` with the single physical
difference that there is no foreground lens light (`lens_light=[]`). The mock,
fit scripts, shared utilities, masks, priors, outputs and diagnostics otherwise
follow the same structure as the lens-light example.

Run from this directory in the `tinylens_gpu` environment:

```bash
python sim_data.py
python fit_lens_src_pos_like.py
python fit_lens_src_pos_like_pipe.py
```

`sim_data.py` writes the mock to `data/` and refuses to overwrite a nonempty
data directory. Each fit writes to a fresh run directory under `output_single/`
or `output_pipeline/`. `--data-dir` selects another mock directory. All fit
scripts accept `--n-live` and `--n-eff`; the defaults are 200 and 800.
The source grid defaults to 40 x 40 and bilinear interpolation; set
`TINYLENS_SOURCE_INTERPOLATION=cubic_hermite` to use Hermite interpolation.

The circular data mask includes the lens galaxy center and defines all image
pixels participating in the joint source fit. A separate annular source-arc
mask infers the dynamic source-plane bounding box (from subpixel rays with zero
extra padding) and is also passed as `arc_mask` to explicitly zero pre-PSF
source mapping outside the arc annulus. Because there is no lens light, the
ideal simulated image consists only of the lensed source arc.

The single-stage fit is an idealized control: its seed uses the noiseless
simulated arc divided by the total noise, its position likelihood uses mock
truth, and its mass priors inherit the original truth-centered settings
(except the broad uniform EPL slope). The pixelized source is sampled with
PCG. The pixelized fits use the `block` evidence approximation with a 10 x 10
source block size; PCG retains its default GMG-based preconditioner. The
adaptive-regularization and MixCDF scripts mirror the lens-light example and
use `arc_ideal.fits` as their arc-derived input.

The two-stage fit uses a joint SIE + shear and MGE source model in Stage A,
with NNLS for all source amplitudes. Stage B derives the seed from the Stage A
model residual, and predicts the image positions from Stage A mass and
source-center medians. It transfers broadened Stage A marginal posteriors for
the mass parameters. The Stage B source amplitude is solved jointly with PCG.

Both stages use the same image, so Stage B's data-informed priors and
model-derived position constraint do not constitute independent data.
Neither PCG joint fit enforces non-negative linear amplitudes. Joint operator
effective degrees of freedom are not implemented, so the diagnostic plots
report chi-square per fitted datum rather than reduced chi-square.
