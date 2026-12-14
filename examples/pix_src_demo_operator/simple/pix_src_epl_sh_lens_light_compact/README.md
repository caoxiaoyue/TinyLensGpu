# EPL + Shear with a Sersic Source

The mock uses a single circular Sersic source with unit intrinsic flux,
`R_sersic=0.2` arcsec and `n_sersic=3`. It uses the foreground mass, lens light,
PSF, and noise model from `../pix_src_epl_sh_lens_light`. `truth.json` records
the source profile. The EPL density slope is `gamma=2.3` in the mock.

Run from this directory in the `tinylens_gpu` environment:

```bash
python sim_data.py
python fit_lens_src_pos_like.py
python fit_lens_src_pos_like.py --adaptive-reg
python fit_lens_src_pos_like_pipe.py
python fit_lens_src_pos_like_pipe.py --adaptive-reg
python fit_lens_src_pos_like.py --source-grid uniform
python fit_lens_src_pos_like_pipe.py --source-grid uniform --adaptive-reg
```

`sim_data.py` writes the mock to `data/` and refuses to overwrite a nonempty
data directory. If it already contains the earlier mock, pass the same fresh
`--data-dir` to the simulator and each fit. Each fit writes a fresh run
directory under `output_single/`, `output_single_adpt_reg/`, or
`output_pipeline/`. The fit scripts accept `--n-live` and `--n-eff`, which
default to 200 and 800. Set `TINYLENS_SOURCE_INTERPOLATION=cubic_hermite` for
Hermite interpolation. The default is bilinear.

Both fitting scripts default to `--source-grid mixture_cdf`. At each trial
lens, MixCDF back-projects the reference arc and redistributes the 100 × 100
source nodes along each physical axis. The single-stage control uses
`arc_ideal.fits` (noiseless simulated arc). Stage B uses the observed image
minus Stage A lens light and saves it in `stage_b_adapt_image.fits`.
The joint likelihood still fits the original image. Use `--source-grid uniform`
to recover equal spacing. Either choice supports `--adaptive-reg` independently.
Without this flag the source prior uses first-order metric energy with no
luminosity weighting. Image integration uses 4 × 4 rays per detector pixel.
MixCDF evaluates each 100-proposal sampler batch in groups of four to limit
the memory needed for per-trial grid construction.

The posterior records `source_grid_type`. The diagnostics JSON includes
`source_x_arcsec` and `source_y_arcsec` at the posterior medians. Source plots
use these physical axes, and aperture fluxes use the corresponding coordinate map.

Both single-stage fits use a 100 × 100 source grid, common
data and priors, and an annular seed and support mask derived from the ideal
arc. The annulus sets the source-plane bounding box and limits the pre-PSF
source mapping. The circular data mask includes the lens galaxy center in the
joint fit. The EPL slope is sampled with a uniform prior over `[1.2, 2.8]`.

These fits are idealized controls with truth-based positions and truth-centered
priors for the other mass parameters. The adaptive fit samples
`adaptive_reg_rho` uniformly over `[0, 20]` and uses the noiseless simulated arc
as its brightness reference. Both fits solve jointly for the pixelized source and
the lens-light amplitude using PCG. All pixelized fits use the `block` evidence
approximation with a 10 x 10 source block size and the default GMG-based PCG
preconditioner. `diagnostics.json` reports the posterior
slope interval and compares the reconstructed and injected **total source**
flux in source-plane apertures of radius 0.10 and 0.20 arcsec at the injected
source center. The flux diagnostics use the reconstruction at the posterior
medians and also report the injected Sersic contribution.

The two-stage fit uses a joint SIE + shear, MGE source and Sersic lens-light
model in Stage A, with NNLS for all source and lens-light amplitudes. Stage B
derives the seed from observed data minus the Stage A lens-light model, and
uses it both to infer the source-plane bounding box and to limit the pre-PSF
source mapping. It predicts the image positions from Stage A mass and
source-center medians.
It transfers broadened Stage A marginal posteriors for the mass and Sersic
shape parameters using truncated Gaussian priors for the Sersic shape. Stage B
uses a 100 × 100 source grid and solves the linear amplitudes jointly with PCG.

The pipeline defaults to constant source regularization. With `--adaptive-reg`,
Stage B uses the observed image minus the Stage A lens-light model as its
brightness reference and samples `adaptive_reg_rho` uniformly over `[0, 20]`.
The reference is saved in `stage_b_adapt_image.fits` with its original signed values. The
adaptive operator clips negative values to zero when constructing the weights.
Stage B still fits the observed image jointly with lens light. The
`stage_b_diagnostics.json` file records the regularization mode and slope
interval, and includes the source-plane aperture flux comparison.

Both stages use the same image for the fit, the transferred priors, and the
model-derived position constraint. PCG solves for unconstrained linear
amplitudes. The diagnostic plots report chi-square per fitted datum.
