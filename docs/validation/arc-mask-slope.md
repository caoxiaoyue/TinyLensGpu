# Dynamic source box: arc-mask control

`benchmarks/arc_mask_slope.py` uses a 24 × 24 EPL + shear mock with an
analytic circular Sérsic n=1 source, no foreground, a delta PSF, 0.1 arcsec
pixels, Gaussian noise σ=0.03 (seed 42) and true γ=2. The 12 × 12 bilinear
grid follows the same back-projected annulus (0.32–0.83 arcsec) in each fit.
Only the pre-PSF emission selection changes. For each of 31 slopes from 1.70
to 2.30, the script builds the library's dense mapping, then solves an
unconstrained Gaussian problem in NumPy with fixed first-difference precision
10 and a 1e-4 ridge. It records χ², regularization energy, both log determinants
and log evidence up to a constant. Escape is the fraction of permitted rays
with an all-zero mapping row **before** convolution.

| Case | Rendering region | Escape range | Peak γ | Peak − truth |
| --- | --- | ---: | ---: | ---: |
| A, legacy | annulus | 0% | 1.94 | −0.06 |
| B, legacy | one-pixel cross dilation | 10.48–20.16% | 1.92 | −0.08 |
| C, legacy | entire fit (r ≤ 1.1 arcsec) | 38.54–48.44% | 1.92 | −0.08 |
| D, unified | annulus | 0% | 1.94 | −0.06 |

The CPU runs of A and D agreed at every point. The change in peak for B and C
is one scan step. Changing support changes the data fit as well as the Occam
term; this single noise realization does not isolate their contributions or
establish a population bias. Compare peak locations, not absolute evidence
across different models. This does not test fixed grids or scattered nodes.

Reproduce from the repository root in the project environment:

```bash
ref=$(mktemp -d)
git archive 8c3e3a5 TinyLensGpu | tar -x -C "$ref"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
PYTHONPATH="$ref" python benchmarks/arc_mask_slope.py --legacy > "$ref/abc.csv"
PYTHONPATH="$PWD" python benchmarks/arc_mask_slope.py > "$ref/d.csv"
diff <(grep '^A,' "$ref/abc.csv" | cut -d, -f2-) <(grep '^D,' "$ref/d.csv" | cut -d, -f2-)
```
