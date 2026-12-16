# Choosing a pixelized source model

Run the [Einstein ring example](../../examples/pix_src_demo/mixcdf.py) from
the repository root after installation.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m examples.pix_src_demo.mixcdf
```

The script generates a noisy 24×24 image with seed 25, a circular Gaussian
behind an SIS, no foreground and a delta PSF. It uses that observed image
as the reference. It prints the dense Cholesky log evidence at one trial
Einstein radius and the range of physical x spacings. Smaller intervals
show where the 16×16 source has finer resolution. This center-sampled mock
demonstrates assembly. Use the [paired injection study](../validation/source-recovery.md)
to assess integration error and slope recovery.

## Change one setting at a time

```python
from examples.pix_src_demo.mixcdf import reconstruct

reference, info = reconstruct()
moving, _ = reconstruct(theta_E=0.62)
frozen, _ = reconstruct(theta_E=0.62, fixed_grid=reference.source_grid)
coarse, _ = reconstruct(projection_n=8)
fine, _ = reconstruct(nsub=8)
larger, _ = reconstruct(n=24, projection_n=16)
```

Compare moving and frozen at the **same** trial radius. Compare each of
the last three runs with the reference. Keep the observation, masks,
strength and solver fixed for this diagnostic. Refit strength for inference.

| Control | Public API and effect |
| --- | --- |
| Representation | `PixelizedSourceModel(n=16, source_grid_type="mixture_cdf")` places n nodes per physical axis. The library default is `"uniform"`. Both support bilinear (default) and `"cubic_hermite"` interpolation. |
| Grid update | Both image probability models infer dynamic geometry by default. Pass `fixed_source_grid=reference.source_grid` to freeze axes **and maps**. Match n. A `fixed_source_bbox` alone works only for uniform nodes. Trial rays and projected brightness still move on a fixed grid. |
| Reference projection | `adaptive_reg_projection_n` defaults to n. Choose an integer ≥2 for a separate projection grid. The model resamples brightness in computational coordinates before applying the envelope. |
| Image integration | `nsub=4` on the probability model uses 16 rays per native pixel. The library default is 1 per axis. Ray sampling also affects the inferred geometry and projection. Freeze the grid to hold node placement constant. |

Dynamic MixCDF and automatic unstructured anchors default to
`weighting="brightness"`, `power=1.0` and `snr_threshold=2.0`.
Supply a finite native PSF-convolved reference arc as `adapt_image` for
brightness or SNR weighting, even at `adaptive_reg_rho=0`. Remove foreground
light from the reference for real data.

| `weighting` | Native pixel weight before mixing |
| --- | --- |
| `brightness` | `max(I, 0) ** power` |
| `snr` | `max(I / noise_map - snr_threshold, 0) ** power` |
| `uniform` | 1 per eligible image pixel; no reference required for placement |

Equal image-plane weights still follow the distribution of back-projected rays.
They do not imply uniform source spacing. Luminosity-weighted regularization
requires `adapt_image` regardless of placement mode.

Use `mask` for the post-PSF fit and `arc_mask` for both grid construction
and pre-PSF source emission. True excludes a pixel. The arc defaults to the
fit and may be narrower. Placement weights do not alter this selection.
A truncated support can suppress real light that spreads into fitted pixels.

The static `mixture_cdf_config` accepts `MixtureCDFConfig` from
`TinyLensGpu.utils.lensing`. Each pixel's weight is split equally among its rays.
Each axis mixes a smoothed marginal
(24 kernels, bandwidth multiplier 1.2) with a uniform component in proportions
0.85 and 0.15. Inverting the CDF at equally spaced fractions gives the nodes.
Zero mixing or zero total weight gives uniform spacing. An empty seed region
cannot define a dynamic extent. Separable marginals may allocate nodes away
from a diagonal feature. Inspect both physical axes in `result.source_grid`
before interpreting structure or integrating flux.

## Migrate an earlier analysis

To reproduce earlier MixCDF placement, pass `MixtureCDFConfig(weighting="snr",
power=2, snr_threshold=2)`; `power` and `snr_threshold` replace `seed_power`
and `seed_snr_threshold`. For earlier unstructured defaults, pass
`UnstructuredConfig(weighting="uniform", power=2)` along with the original prior
settings. `weighting` replaces `placement`. For regularization, rename
`adaptive_reg_weighting` to `adaptive_reg_weighting_scheme` without changing its value.

In the earlier source-prior migration, three scientific defaults changed. First-order differences replace second
order, `metric_energy` replaces `pixel`, and `derivative` replaces `node`.
Luminosity weighting stays off at rho zero. Enable it with a positive
`adaptive_reg_rho` and an arc reference on either grid. The envelope remains
`asinh`, with `pow1` available. Set rho to zero on MixCDF to study placement
alone, or use uniform nodes with positive rho to study the prior alone.

Metric energy integrates squared brightness, gradient or pure second
derivatives with physical area and respective factors 1/A, 1 and A for
extent area A. For example, a horizontal first difference squared carries
the transverse control width divided by the horizontal spacing. This
preserves interior energy under uniform coordinate rescaling at fixed
brightness and weights. Refining the grid can still change the fit.
Positive orders anchor endpoint values on each axis. Second order also
anchors endpoint differences. Corners count on both axes.

Derivative weighting multiplies each squared difference by the geometric
mean of its participating local strengths (squared amplitude scales).
Constant physical brightness incurs no interior difference penalty, so
check faint plateaus for leakage. Node weighting takes differences of scaled
brightness and can favor the reference morphology. Both agree at order
zero. The global precision multiplier is exp(log_lambda_reg), applied once.

1. For replay, prefer the [diagnostic record](pixelized-replay.md). For an
   older configuration, set these arguments explicitly on the source.
   Restore the actual envelope, rho, log strength, prior, projection, grid
   update, interpolation, PSF, masks, reference, integration and solver
   budgets from that run. Keep any explicitly chosen order.
   Pass the following arguments with `PixelizedSourceModel(n, **historical)`
   and the original strength and observing settings.

   ```python
   historical = dict(
       source_grid_type="uniform", regularization_geometry="pixel",
       regularization_type="second-order", adaptive_reg_weighting_scheme="node",
       strength_prior="historical",
   )
   ```
   The [worked SIE replay and caller audit](../validation/source-default-migration.md)
   give the complete source settings and per-pipeline decisions.
2. For a new fit, regenerate stage outputs in a fresh directory. Inspect
   `diagnostics.source_record`, including the observation and actual strength
   limits. Rebuild compiled likelihoods after changing fixed inputs. Transfer
   strengths only across matching conventions. For potential correction
   follow the [physical grid handoff](potential-correction.md).
3. Refit ln λ. The generated uniform natural-log prior now uses
   `strength_prior="calibrated"`. For first-order metric energy λ spans
   0.001 to 100000. Historical bounds were 0.001 to 10000. A supplied
   ParamU retains its limits. Check the [six calibrated ranges and boundary
   sensitivity](../validation/source-strength-calibration.md), inspect
   posterior mass near both limits and widen and rerun if clipped. There
   is no universal strength conversion.
4. Compare residuals, physical peak, aperture flux, leakage and recovered
   lens parameters under refinement and support changes. Check iterative
   convergence and approximate evidence against small dense fits. See the
   [GPU measurements](../validation/adaptive-source-resources.md) and
   [release checks](../validation/adaptive-source-release.md). Stable slopes
   across resolutions can still be biased.
