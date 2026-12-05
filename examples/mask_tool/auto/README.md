# Automated Lensed-Arc Mask (`build_lensed_arc_mask`)

`TinyLensGpu.utils.build_lensed_arc_mask` builds a safeguarded, physics-guided
boolean mask around lensed arcs for pixelized source reconstruction.

Instead of relying on a single-pixel `S/N` cutoff (which drops faint
counter-images and low-surface-brightness arc wings) or a large circular annulus
centered on the lens (which retains ~40–50% empty sky and inflates
`source_bbox`), it combines:

1. **Variance-weighted dual-scale PSF matched filtering** + dual-threshold
   hysteresis & integrated-cluster SNR filtering.
2. **Stage-A posterior-ensemble source-plane pre-imaging** (`SIE + Shear`,
   optional `LOS SIS`): ray-traces sharp arc detections back to the source plane,
   fits a primary source cluster disk, and forward-selects all image-plane
   pixels inside that disk across up to `max_draws=48` posterior draws
   (`p >= 0.20`), naturally recovering faint counter-images while excluding
   unmasked outer contaminants and core residuals.
3. **Four-fold physics self-consistency safeguard**: automatically falls back to
   a coverage-regularized off-center elliptical annulus whenever Stage-A mass
   parameters are missing (`mass_params=None`) or inconsistent with the data.

All masks follow TinyLensGpu's boolean convention: **`True` = excluded**,
**`False` = kept**, strictly satisfying `(~mask) <= (~fit_mask)`.

## Quick Start

```python
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.utils import build_lensed_arc_mask

mask, info = build_lensed_arc_mask(
    lens_sub=lens_subtracted_image,
    noise_map=noise_map,
    psf_kernel=psf_kernel,
    fit_mask=annular_fit_mask,          # True = excluded
    dpix=0.1,
    lens_center=(cx_lens, cy_lens),
    mass_params=stage_a_medians,        # Optional; omit for image-only fallback
    posterior_samples=stage_a_samples,  # Dict of arrays or StagePosterior
    source_model=stage_a_source_image,  # Optional Stage-A predicted source image
    return_info=True,
)
print(info["diagnostics"]["mode"], info["diagnostics"]["n_kept"])

# Recommended: pass as BOTH source_seed_mask and source_support_mask
prob_model = PixelizedImageProbModelOperator(
    image_data=lens_subtracted_image,
    noise_map=noise_map,
    psf_kernel=psf_kernel,
    dpix=0.1,
    nsub=4,
    phys_model=phys_model,
    mask=annular_fit_mask,
    source_seed_mask=mask,
    source_support_mask=mask,
)
```

## Key Tunable Parameters

| Parameter | Default | Effect when changed |
|---|---|---|
| `p_thresh` | `0.20` | Lower (e.g. `0.05–0.10`) widens uncertain mask margins |
| `max_draws` | `48` | Number of posterior mass draws propagated into the pre-image |
| `source_quantile` | `0.90` | Higher (e.g. `0.95`) widens coverage for diffuse outer wings |
| `psf_dilate_sigma` | `1.6` | Image-plane PSF dilation multiplier around pre-image detections |
| `return_info` | `False` | Return `(mask, info)` with JSON-safe diagnostics and runtime |

## Running the Examples

Activate the `tinylens_gpu` environment first:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
# From the repository root
cd examples/mask_tool/auto

# 1. Minimal end-to-end demo (writes output/demo_basic.png)
python demo_basic.py

# 2. Full 8-case synthetic stress-test gallery
python run_stress_gallery.py
```

## Synthetic Stress-Test Gallery

`run_stress_gallery.py` compares three masking strategies across 8 challenging
synthetic regimes (`100x100`, `0.1"/pix`, `FWHM=0.17"` PSF, `nsub=4`):
- **Circular Annulus**: radial envelope of `S/N > 3` connected residuals around `lens_center`.
- **`arc_mask_from (SNR>3)`**: morphological `ignor_size=25` baseline (falls back to full `fit_mask` labeled `[fallback]` when wiped out).
- **`build_lensed_arc_mask`**: proposed safeguarded physics-hybrid tool.

Key highlights from the 8-case suite:
- **Off-center Double (faint CI `~2.3 sigma`)**: `Circular Annulus` misses the counter-image (`CI=0.00`), `arc_mask_from` collapses to full annulus (`[fallback]`), while `build_lensed_arc_mask` reduces kept area to **`0.29x`** and `source_bbox` area to **`0.19x`** with **`Rec=0.997, CI=1.00`**.
- **Partial Arc (`~100 deg`) & Cusp Triplet**: `build_lensed_arc_mask` recovers **`CI=1.00`** while compressing `source_bbox` area to **`0.18x–0.22x`**.
- **Core Residual + Unmasked/Masked Contaminants**: naturally excludes the unmasked outer neighbor galaxy (`A=0.60x`, `BBox=0.43x`, `Rec=0.997`).
- **Low-S/N Ring (`1–2.5 sigma`)**: retains `Rec=0.949` (`0.77x` area) where `arc_mask_from` drops to `Rec=0.502`.

![Synthetic Stress-Test Gallery](stress_gallery.png)

![Source-Plane BBox Compression Comparison](source_bbox_comparison.png)
