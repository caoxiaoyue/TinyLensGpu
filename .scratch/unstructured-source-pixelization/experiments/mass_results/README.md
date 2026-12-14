# Mass recovery on small moving grids

Issue [29](../../issues/29-mass-recovery.md) supplies mass evidence to
[30](../../issues/30-release.md). This is a conditional mass study with
dense Cholesky and exact determinants. Source recovery, timing and
operator accuracy have separate tickets.

## Reproduction

The run used [mass_study.py](../mass_study.py) at `8251488` after merging
integration `0285ca5`. Commit `4a080ad` adds the report, formats code and
labels any non-coverage reconstruction and evidence failures separately.
No such failures occurred. No library files changed in this study.
The isolated [MLS control](../mass_aggregation.sh) edits only a temporary
package copy. Python 3.11.18, JAX and jaxlib 0.7.1, scipy 1.17.1,
numpy 1.26.4, caskade 1.1.5, FP64 on RTX 3090 GPU 3, driver 550.107.02.

From the repository root with no disposable experiment directory needed,
run the following commands. The report without arguments verifies the
committed [starts](starts.jsonl.gz) and regenerates both CSVs. The remaining
commands repeat the fits. The original run executed the four processes
concurrently on the same GPU. Timing is outside the scope of this study.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd .scratch/unstructured-source-pixelization/experiments
pytest -q test_mass_study.py --tb=short
ruff check mass_study.py mass_report.py test_mass_study.py
python mass_report.py
out=$(mktemp -d)
for family in SIS SIE EPL; do
    python mass_study.py "$family" > "$out/mass29-$family.jsonl"
done
bash mass_aggregation.sh > "$out/mass29-control.jsonl"
python mass_report.py "$out"
```

## Inputs and controls

* Six analytic sources per lens. The extended and compact exponential
  Sérsic profiles have half-light radii 0.24 and 0.075 arcsec. Gaussian
  components form a separated pair and four clumps. A bright core sits
  in a faint exponential envelope. A centered Gaussian spans the
  tangential caustic (a point for SIS). The SCENES table specifies each
  peak, center, radius and index. The mock uses the library deflections
  and analytic brightness independent of pixelized interpolation.
* The injected Einstein radius is 0.55 arcsec. SIS has no shear. SIE and
  EPL have ellipticity (0.13, −0.065) and external shear (0.025, 0.035).
  All centers, ellipticities and shears are held fixed. EPL also fits
  the slope (truth 2.08) and jointly solves the amplitude of circular
  Gaussian lens light (sigma 0.16 arcsec, integrated amplitude 0.12).
* Detector 20×20 at 0.1 arcsec, 2×2 subpixels averaged before convolution,
  PSF outer product of [1,4,1]/6, circular fit and seed radius 0.88 arcsec,
  full PSF halo. Independent standard normal fields from NumPy seeds
  29, 30, 31 are each reused across all comparisons with noise sigma
  0.02 or 0.05. The observed frame including foreground and noise supplies
  both placement and regularization references. This tests contaminated
  references on EPL.
* Equal source dimension 36 or 64 at fixed detector resolution. Uniform
  and MixCDF use cubic Hermite and first-order metric energy. Both graph
  and integrated MLS priors use linear MLS interpolation, CVT seed 41,
  uniform or brightness sampling (power 1, fraction 0.8), support scale
  10, regularization scale 4, damping 0.001, full node capacities and
  chunks of 1536. The dynamic grid follows every mass proposal. The
  [replay checks](../test_mass_study.py) compare the reused JIT objective
  and gradient with fresh public likelihoods on different observations.
* A stopped pilot at `cfd8e33` with support 5 and chunks of 256 failed
  coverage even at injected SIS radius for extended, side 6, noise 0.02,
  seed 30, brightness placement. The pilot regression observed 21
  uncovered rays and then zero with wider support. [Rejected pilot
  proposals](pilot_failures.jsonl) are excluded from all results.
* Off uses rho 0. Derivative uses rho 1.5 and native asinh weighting.
  EPL additionally compares node weighting at the same rho. The fourth
  control isolates aggregation within MLS derivative weighting. It
  replaces squared slope-column norm participation in the weighted
  geometric mean by fourth powers, emphasizing the most influential
  nodes while retaining smooth dropout. Graph edges retain equal endpoint
  participation. The fourth control is experimental only.

## Reading the evidence

Each start jointly maximizes log evidence over radius [0.43,0.67],
EPL slope [1.7,2.4] where applicable and natural log strength with a
uniform prior from ln(0.001) to ln(100000). The two starts offset the
injected mass and zero log strength by ±(0.05,0.15,2) in the same
direction, omitting slope outside EPL. L-BFGS-B works in those units
with JIT reverse-mode gradients, 80 iterations and ftol 1e−10.
The mock has no true strength.

[Summary](summary.csv) includes all starts and strata by family,
morphology, source side and noise. Stationary means mass moved less
than 1e−7 in max norm, regardless of optimizer status. Other failed
terminations or log evidence gains ≤1e−6 count as optimizer failures.
Any invalid proposal ends that start. Coverage records the rejected
parameter vector and uncovered ray count. Solver, evidence and gradient
failures are separate. Recovered requires improvement, successful
termination, radius error below 0.02 arcsec and, for EPL, absolute
slope error below 0.1. A miss is a moved, improved, converged fit
outside those tolerances.

Of each pair of starts, select the highest final evidence among recoveries
and misses. Success counts recovered selections. Bias is fitted minus
injected, SD is sample scatter and MAE is mean absolute error, all
conditional on a selection. Slope always uses EPL alone. Low and high
count selected strengths within 1e−6 natural log units of either bound.
The corresponding starts columns include all returned endpoints, never
an invalid trial.

[Paired contrasts](pairs.csv) subtract reference from model on matched
family, morphology, seed, noise and side. Resolution compares 64 minus
36 at fixed model. Score is optimized log evidence and truth evaluates
the injected mass at unit strength. The latter isolates grid drift
without optimizer movement. Radius and slope differences are signed.
MAE differences compare absolute errors. Columns ending in _abs give
mean absolute paired changes. Each signed estimate averages within
seed then across seeds, with _se equal to the sample SD of the seed
means divided by the square root of the number of represented seeds.
Three seeds give rough noise uncertainty only. Pair counts exclude
missing selections on either side. Selection and coverage can therefore
change the population across comparisons.
