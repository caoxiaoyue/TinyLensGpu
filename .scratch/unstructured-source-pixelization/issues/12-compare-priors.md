# 12: Compare first-order priors on matched reconstructions

**What to build:** Give modelers a provisional choice backed by paired dense fits. Keep both candidates available for subsequent qualification.

**Blocked by:** [10 Fit with integrated MLS gradient energy](10-mls-energy.md), [11 Fit with weighted graph differences](11-graph-energy.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 18, 19, 20, 38

- [x] Hold data, nodes and strength treatment fixed. Compare spectra, analytic convergence, precision determinants, source residuals and preliminary mass bias across damping levels.
- [x] Document a provisional choice and failure cases. Carry both candidates to final validation without promising two public defaults.

## Comments

Claimed on `t3/compare-source-priors` from integration `77900fe`.

The [paired experiment](../experiments/compare_priors.py) generates all
inputs. The [FP64 results](../experiments/priors.txt) contain three tables.

1. Reuse [09 samples](../experiments/calibrate_areas.py) on the unit square.
   At sides 8, 16 and 32 the right half has repeated cells, uniform sampling,
   or 4 or 9 times the left density. Compare undamped unit-strength energy
   for x (target 1), 0.4 + x + 0.3 cos(2πy) (target 1 + 0.18π² ≈ 2.77653)
   and alternating ±1 cells at the base resolution. The last two columns
   repeat the smooth fields with exact cell areas split between duplicates.
   KDE scale 8 and regularization capacity 128 apply here and in the fits.
2. Reuse [10 disconnected patches](10-mls-energy.md) at scale 3, with
   and without an extra node 1e−6 or zero from a corner. Count undamped
   eigenvalues below 1e−12 and 1e−4 times the largest. Report damped
   extremes, condition number and natural log determinant at unit strength.
   All three damping levels multiply the normalized area diagonal.
3. Simulate a circular EPL at Einstein radius 0.55 arcsec and slope 2
   by analytic radial deflection of a two-Gaussian source. Use a full
   24×24 detector at 0.07 arcsec, delta PSF, nsub=1 and Gaussian noise
   σ=0.025 with paired seeds 41 and 42. Freeze 12² or 18² cell centers
   on a centered 1.1 arcsec square after jitter by up to 0.2 cells per
   axis (seed 12). Both Cholesky fits use identical nodes, KDE areas,
   linear MLS interpolation with capacity 256 and fixed strength 10.
   Scan 17×17 radius and slope proposals centered at truth with steps
   0.002 arcsec and 0.025. Require valid evidence throughout. Report
   truth and maximum log evidence, signed offsets from truth, a search
   boundary flag, native coefficient RMSE, interpolated brightness RMSE
   on a common central 32² grid at 0.02 arcsec, and image RMS in noise
   units. Both log determinants include strength. Check the prior value
   against the sum of log eigenvalues to 1e−6 absolute.

On uniform samples, smooth-field KDE energy falls from 3.276 to 2.836
for MLS and 3.497 to 2.904 for graph. Coarse boundary overweighting
persists (area 1.207 at side 8). At side 32 and 9:1 density the estimated
area is only 0.8605. The respective energies of 2.371 and 2.395 improve
to 2.765 and 2.791 with exact areas. Neither discretization fixes KDE
undersampling. Directional imbalance also affects graph even with known
areas (linear energy 1.020 at side 8 and 9:1).

On uniform cells the checkerboard penalty grows from 244 to 2985 for
graph but only 2.44 to 2.65 for MLS. Graph retains the two expected
constant modes on disconnected patches. MLS gains a third numerical
null with a duplicate or near duplicate. Damping restores positive
precision in every case. Graph still has the larger condition number
at coincidence (532071 versus 135505 at 0.001).

Mean signed offsets over the two noise seeds at each damping level
(1e−5, 0.001 and 0.1) are identical at this search resolution.

| Nodes | Prior | Δ Einstein radius (arcsec) | Δ slope |
| --- | --- | ---: | ---: |
| 144 | MLS | −0.002 | +0.050 |
| 144 | Graph | −0.005 | +0.150 |
| 324 | MLS | +0.003 | −0.100 |
| 324 | Graph | 0 | 0 |

The evidence preference reverses with resolution for both seeds. At 144
nodes and damping 0.001, MLS wins by 52 to 70 log units and fits the
image better. At 324 nodes graph wins by 167 to 176. Raising damping
from 1e−5 to 0.1 at 324 nodes increases the prior log determinant by
48.81 for MLS and 9.29 for graph. For seed 42 the corresponding best-fit
MLS native RMSE drops from 1.454 to 1.051, still far above graph at 0.097.

**Provisional choice.** Start with graph at damping 0.001 on the finer
grid for this scene. It suppresses the extra low modes and recovers both
mass parameters to grid precision. The middle damping improves conditioning
over 1e−5 without moving the mass peak. The evidence increases through
0.1, so these data do not establish an optimum. At 144 nodes prefer MLS
for this mass fit. Its central map RMSE at the peak is about 0.036 versus
0.077–0.104 for graph at damping 0.001 despite much worse native errors.
Weakly constrained oscillations in coefficients can cancel in interpolation.

Carry both explicit candidates through operator, resource, source and mass
qualification. Leave the public default undecided. These two noise draws,
one fixed geometry per resolution, one strength and a discrete mass scan
cannot establish population bias, strength calibration, dynamic placement
behavior or optimizer reliability. Zero offset means the true grid point
won. Changes smaller than a grid step may go undetected.

At 324 nodes and damping 0.001 the best-fit central map errors are
0.0101 and 0.0102 for graph versus 0.0479 and 0.0801 for MLS.

Implementation `e142294`. Reproduce on RTX 3090 GPU 0 from this checkout
without `workspace/`.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd .scratch/unstructured-source-pixelization/experiments
python -u compare_priors.py > priors.txt
cd "$PYTHONPATH/tests"
pytest -q -s --tb=short test_unstructured_{areas,mls_energy,graph}.py
pytest -q --tb=short test_unstructured_{areas,mls_energy,graph,dense}.py
```

Merged ticket 24 in `79bf947` before the retained run. All 6936 mass
evaluations had valid evidence. Verified all 48 truth and peak records
are present with no boundary maxima. The shared fit metrics matched
the earlier run before adding map errors to printed precision. The first
CUDA suite passed 24 checks. Ticket 14 merged in `45b7f6d` during the run
with operator and test changes. The second suite passed 62 checks after
that merge. Final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `0398aed`.
