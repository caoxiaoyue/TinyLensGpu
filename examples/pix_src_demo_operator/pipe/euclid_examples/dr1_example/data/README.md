# Euclid DR1 strong-lens examples

**Keep the FITS arrays in their original orientation. Convert only the multiple-image positions: `(y_json, x_json) → (x_json, -y_json)`.** This keeps the TinyLensGpu image plane aligned with the default DS9 image display. Do not flip the science image, RMS map, PSF, or mask.

This guide describes the four examples in this directory. The annotation and mask conventions are specific to these files, not necessarily to other Euclid products.

## Files for each lens

| File | Contents and use |
| --- | --- |
| `Tile*.fits` | Multiband cutout named after the tile and sky coordinates. Append `.fits` to the `tile` field in `positions_meta.json` to locate it. |
| `artefact_binary.fits` | Binary map marking potential contaminants, such as nearby objects, on the science image grid. |
| `positions.json` | Candidate multiple-image positions stored as an AutoArray `Grid2DIrregular` in `arguments.values.array`. |
| `positions_meta.json` | Position selection history, retained positions, signal-to-noise estimates, and preliminary lens model parameters. |

| Lens | Retained positions | Pixels marked 1 out of 10,000 |
| --- | ---: | ---: |
| EUCL-DR1-L015334 | 4 | 491 |
| EUCL-DR1-L015798 | 4 | 1,134 |
| EUCL-DR1-L016410 | 4 | 335 |
| EUCL-DR1-L017142 | 4 | 600 |

## `Tile*.fits`: eight-band cutouts

The primary header/data unit (HDU 0) contains a header but no image. The remaining 24 HDUs form eight groups of three, in this order:

1. `<band>_BGSUB`: background-subtracted science image. **The foreground lens galaxy light is still present.**
2. `<band>_PSF`: point spread function kernel. Check its sum and whether the modeling code normalizes it. For example, the VIS kernel for L015334 sums to 0.938543.
3. `<band>_RMS`: per-pixel noise standard deviation, not variance or inverse variance.

| HDUs (zero-based) | Band prefix | Science image `BUNIT` | PSF shape |
| --- | --- | --- | --- |
| 1–3 | `VIS` | `ADU/s` | 21 × 21 |
| 4–6 | `NIR_Y` | `ELECTRON/s` | 45 × 45 |
| 7–9 | `NIR_J` | `ELECTRON/s` | 45 × 45 |
| 10–12 | `NIR_H` | `ELECTRON/s` | 45 × 45 |
| 13–15 | `DECAM_G` | `DN / pixel` | 49 × 49 |
| 16–18 | `DECAM_R` | `DN / pixel` | 49 × 49 |
| 19–21 | `DECAM_I` | `DN / pixel` | 49 × 49 |
| 22–24 | `DECAM_Z` | `DN / pixel` | 49 × 49 |

The first four bands are from Euclid and the last four from DECam. All science images and RMS maps are 100 × 100 pixels. The science image WCS gives a pixel scale of 0.1″ per pixel and a field of view of 10″ × 10″. The bands share a sampling grid but differ in angular resolution and photometric units. Check the photometric calibration before comparing fluxes across bands.

## `artefact_binary.fits`: contamination mask

The primary HDU contains a floating-point array with values 0 and 1. In the L015334 VIS overlay, pixels marked 1 cover nearby objects on both sides of the lens and several smaller regions. Treat these as candidates for exclusion. A value of 0 means unmarked, not necessarily usable. The header provides neither a description of the marking algorithm nor an independent WCS, so inspect the overlay before fitting.

If `True` means a pixel participates in the fit, use `valid = aperture & ~artefact`, where `artefact` is the Boolean mask. **This is not an arc mask.** An arc mask specifies where pixelized lensed source light may originate in the image plane before PSF convolution.

## Multiple-image positions: component order and axis direction

Each pair in `positions.json` is an offset `(y_json, x_json)` in arcseconds from the geometric center of the cutout, not an array index or a sky coordinate. For these annotations, `x_json` increases with column index, but `y_json` decreases as the row index increases.

NumPy accesses the unmodified FITS array as `image[row, col]`. The following conventions refer to that same array:

| Convention | Horizontal axis | Vertical axis | Reference point |
| --- | --- | --- | --- |
| DS9 Image coordinates, no rotation or flip | X increases rightward | Y increases upward | The bottom-left pixel center is `(1, 1)` in pixels. |
| TinyLensGpu `(x, y)`, displayed with `origin="lower"` | x increases rightward | y increases upward | The geometric center is `(0, 0)` in arcseconds. |
| JSON positions overlaid on that display | `x_json` increases rightward | `y_json` increases downward | The geometric center is `(0, 0)` in arcseconds. |

Swap the components, then negate **only the y component**. Do not negate x or transpose the image. This conversion follows the annotations supplied here, not a general FITS rule. If a loader has already flipped the arrays, recheck the mapping before using these formulas.

For these images, the pixel scale is `s = 0.1` arcsec per pixel. NumPy indices start at 0, so the center lies between the four central pixels at `c = (100 - 1) / 2 = 49.5` on each axis.

```text
JSON → NumPy:        row = c - y_json / s,  col = c + x_json / s
NumPy → TinyLensGpu: x = (col - c) * s,     y = (row - c) * s
NumPy → DS9 Image:   X = col + 1,           Y = row + 1
```

For L015334, the four positions in JSON order are:

| ID | JSON `(y, x)` (arcsec) | TinyLensGpu `(x, y)` (arcsec) | NumPy `[row, col]` | DS9 Image `(X, Y)` |
| --- | --- | --- | --- | --- |
| 1 | (+0.95, −0.25) | (−0.25, −0.95) | [40, 47] | (48, 41) |
| 2 | (−0.95, +0.85) | (+0.85, +0.95) | [59, 58] | (59, 60) |
| 3 | (−0.25, −0.95) | (−0.95, +0.25) | [52, 40] | (41, 53) |
| 4 | (+0.75, +0.85) | (+0.85, −0.75) | [42, 58] | (59, 43) |

Use the first position to check the orientation: `VIS_BGSUB[40, 47] / VIS_RMS[40, 47] ≈ 20.93`. Swapping the components without negating y selects `[59, 47]` instead, where the ratio is about 6.53. This single-pixel ratio is not the `snr` reported in the metadata.

## `positions_meta.json`: position selection history

- `tile`, `positions_sha`, `version`, `finder_version`: associated cutout, position identifier, and version information.
- `n_raw`, `positions_used`, `dropped`, `added`: original count and the positions retained, removed, or added. All four examples have `status: keep`. Their `positions_used` arrays match `positions.json`; apply the same conversion once to whichever array you read.
- `snr`, `method`, `threshold`, `s_min`, `s_final`: selection diagnostics. Consult the generating software for the exact statistical definitions.
- `light_centre` and `params`: light centroid and preliminary model parameters used during selection. For example, L015334 has `einstein_radius: 1.2898`. These are not final fit results. Check the coordinate and parameter conventions separately before reusing the centroid, ellipticity, or shear. Do not apply the position conversion blindly to these parameters.

## Read the VIS image and overlay the positions

Run the following Python example from this `data/` directory. The plot extent uses the outer pixel edges at ±5″, placing the outermost pixel centers at ±4.95″.

```python
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

folder = Path('EUCL-DR1-L015334')
meta = json.loads((folder / 'positions_meta.json').read_text())
positions = json.loads((folder / 'positions.json').read_text())
yx = np.asarray(positions['arguments']['values']['array'], dtype=float)
xy = np.column_stack((yx[:, 1], -yx[:, 0]))

with fits.open(folder / (meta['tile'] + '.fits')) as hdus:
    image = hdus['VIS_BGSUB'].data
    noise_map = hdus['VIS_RMS'].data
    psf = hdus['VIS_PSF'].data
artefact = fits.getdata(folder / 'artefact_binary.fits').astype(bool)

extent = (-5, 5, -5, 5)
fig, ax = plt.subplots()
ax.imshow(image, origin='lower', extent=extent, cmap='gray',
          vmax=np.percentile(image, 99.8))
ax.contour(artefact, levels=[0.5], origin='lower', extent=extent, colors='orange')
ax.scatter(*xy.T, facecolors='none', edgecolors='cyan')
ax.set(xlabel='x (arcsec)', ylabel='y (arcsec)')
plt.show()
```

Alternatively, run `python check_data.py EUCL-DR1-L015334` from this directory. The script lists the HDUs, checks the PSFs and RMS maps, and saves the eight-band images, both candidate y-axis orientations, and the mask overlay to `../output/`. In the panel labeled `row = centre − y / scale`, `y` refers to **the JSON y coordinate**.
