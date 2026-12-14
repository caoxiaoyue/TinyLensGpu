# Lens mass recovery on synthetic images

**Neither scattered prior qualifies as a default from this study.**
On these small dynamic grids both lost coverage and frequently reached the
lower regularization bound. Brightness placement reduced EPL slope bias
relative to uniform image-plane sampling. MixCDF recovered the injected
EPL mass more often than either scattered candidate.

See the [configuration and reproduction commands](../../.scratch/unstructured-source-pixelization/experiments/mass_results/README.md),
[full results](../../.scratch/unstructured-source-pixelization/experiments/mass_results/summary.csv)
and [paired comparisons](../../.scratch/unstructured-source-pixelization/experiments/mass_results/pairs.csv).
These FP64 Cholesky fits compare equal source dimensions (36 and 64)
on 20×20 detectors with six morphologies, two noise levels, three seeds
and two starts. The lens center, ellipticity and shear are known.
EPL includes joint Gaussian foreground amplitude recovery. These
measurements cannot establish performance at larger grids, matched cost
or matched source quality, or with operator determinants.

## Optimizer and coverage

Of 4,896 main starts, 3,446 improved and recovered the mass, 1,000
converged and improved but missed the mass tolerances, and 450 stopped
at an uncovered proposal. There were zero stationary starts, other
optimizer failures, Cholesky failures, invalid evidence or invalid
gradients on covered proposals. A successful optimizer status alone
would count all 4,446 completed fits as successes.

| Family | Starts | Recovered | Missed | Coverage failure |
| --- | ---: | ---: | ---: | ---: |
| SIS | 1,440 | 1,345 | 24 | 71 |
| SIE with shear | 1,440 | 1,366 | 36 | 38 |
| EPL with shear and foreground | 2,016 | 735 | 940 | 341 |

All 109 SIS and SIE coverage failures used brightness placement. Of
these, 24 starts failed at the injected mass itself. Even support scale
10 with full neighbor capacities leaves gaps. Check required rays over
the intended mass range before optimization. The separate fourth-power
aggregation control had 93 recoveries, 134 misses and 61 coverage
failures in 288 starts.

## Conditional EPL recovery

For each configuration there are 72 EPL observations counting both
source resolutions. Select the highest-evidence improved converged fit
from the two starts. A recovery requires radius error below 0.02 arcsec
and slope error below 0.1. Each bias and sample SD uses all selections,
including misses. Here luminosity weighting is off.

| Grid and prior | Selected | Recovered | Radius bias ± SD (arcsec) | Slope bias ± SD | Selected at lower strength |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform Hermite | 72 | 21 | −0.0036 ± 0.0039 | −0.135 ± 0.066 | 0 |
| MixCDF Hermite | 72 | 63 | −0.0008 ± 0.0022 | −0.013 ± 0.060 | 0 |
| Magnification graph | 71 | 23 | −0.0308 ± 0.0527 | −0.171 ± 0.144 | 54 |
| Magnification MLS | 70 | 21 | −0.0360 ± 0.0591 | −0.189 ± 0.147 | 52 |
| Brightness graph | 68 | 45 | −0.0042 ± 0.0153 | −0.083 ± 0.090 | 33 |
| Brightness MLS | 66 | 45 | −0.0063 ± 0.0209 | −0.058 ± 0.100 | 34 |

Of 3,582 completed scattered starts across the main study, 1,732
reached 0.001. None of 864 square starts did. None reached 100,000.
The lower bound needs further calibration. This run cannot determine
a replacement value or separate the effects of clipping and smoothing.

## Matched changes

The following uncertainties are standard errors across three noise
seed means. They measure noise variation conditional on common
successful optimizations. Missing pairs can bias the comparison.

* Without luminosity weighting, brightness MLS minus brightness graph
  changed absolute EPL slope error by −0.0079 ± 0.0053 over 66 pairs.
  The radius MAE change across all lenses was +0.00027 ± 0.00084 arcsec
  over 197 pairs. Relative to MixCDF, brightness MLS increased absolute
  slope error by 0.0372 ± 0.0112 over 66 pairs.
* Increasing source count from 36 to 64 changed optimized log evidence
  by +86.6 ± 10.7 for brightness MLS (94 pairs), +128.1 ± 5.3 for
  brightness graph (96), +24.1 ± 1.2 for MixCDF (108) and +144.3 ± 3.1
  for uniform (108), all with luminosity weighting off. At injected
  mass and unit strength the corresponding shifts were +239.4, +258.6,
  +7.6 and +182.8. Evidence is sensitive to discretization even with
  exact determinants.
* With rho 1.5, changing MLS geometric mean participation from squared
  to fourth powers shifted fitted slope by +0.0023 ± 0.0048 for
  brightness placement and −0.0135 ± 0.0094 for magnification (65
  pairs each). Node minus derivative weighting gave +0.0014 ± 0.0085
  and −0.0015 ± 0.0145 respectively (65 and 67 pairs). These controls
  give little reason to replace squared participation and cannot
  establish equivalence across morphologies.
