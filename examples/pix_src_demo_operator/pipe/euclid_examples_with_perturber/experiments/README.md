# Euclid mock: subhalo sensitivity and recovery

How much of a Pseudo-Jaffe perturbation survives a smooth lens and pixelized
source refit? These are **single-realization experiments**, not a completeness
curve or a measured false-positive rate. Each `results/` directory holds a
small historical record, not inputs required to run the pipeline.

## Setup and reproduction

Use the `tinylens_gpu` environment and run from this directory. Each command
is independent and writes under `runs/`, never into the reference results.
The first needs only forward simulation. The others run full nested sampling
and can take tens of minutes on a GPU. For a repeat, supply a fresh
`--out-dir` (01) or `--run-dir` (02–05). Do not reuse the demo's `data/`.

```bash
python 01_position_scan/scan_perturber_positions.py
python 02_injection_recovery/run_experiment.py
python 03_gamma_prior/run_experiment.py
python 04_false_positive/run_experiment.py
python 05_sampling_budget/run_experiment.py
```

[experiment.py](experiment.py) sets the positions, strengths and stage order.
It calls the [demo](../README.md) simulator and pipeline. To reproduce the
archived results, experiments 02–04 use [arc_cdf_pipeline.py](arc_cdf_pipeline.py)
to supply the historical mask-only position transform (`uniform_arc_area_v1`).
The current demo instead searches the full bounding rectangle
(`uniform_arc_bbox_v1`); this changes the physical prior and the evidence.
For a new rectangular search, run `python ../euclid_slam_pipe.py` directly
with explicit `--data-dir` and `--out-dir` paths, not the historical runner.
The
[reference truth](02_injection_recovery/results/B_arc_peak_truth.json) gives
the EPL (γ = 2.3, θ_E = 1″), shear, Gaussian source and Sérsic lens light.
All mocks use 100 × 100 pixels at 0.1″, 16 × 16 subpixels, 0.16″ FWHM PSF,
400 s, background RMS 0.05 and noise seed 42. The noise variance follows
each perturbed ideal image; the standardized noise draw is shared.

Fits use dense Cholesky, 4 × 4 subpixels, a 30 × 30 dynamic MixCDF source,
and a target of 1500 effective samples per comparison fit. Experiments 02–04
explicitly retain 500 live points per fit. Each mock gets its own arc mask,
noise calibration and upstream fit. In 02–04 Search uses a uniform area prior on the entire allowed arc
and `b_sub ~ U(0, 0.3″)`. Truth is used only after fitting for diagnostics.
The comparison is conditional on the data-derived settings. Nested sampling
and floating-point reductions need not reproduce the last digits.

Within each mock, Δln Z = ln Z(Search) − ln Z(Control); positive values favor
Search. Δχ² = χ²(Control) − χ²(Search) at the best sampled models. CSV parameter
estimates are marginal medians, not a joint best fit. JSON reports preserve
the individual model results and prior limits. Repeated B rows in 02–04 refer
to the **same historical fits**, not independent trials.

## 01 · Position scan before refitting

At fixed `b_sub = 0.05″`, scan both coordinates from −0.85″ to −0.45″ in
0.1″ steps. Within 3.5″ measure peak |ΔI/σ|, quadrature SNR
`sqrt(sum((ΔI/σ)^2))` and pixel count above 3 in absolute value. ΔI is the
PSF-convolved difference at fixed lens and source, without a noise draw.
The largest total SNR (26.32) occurs at the grid boundary, C. This does not
measure detectability after refitting or establish a global maximum.

![Position scan](01_position_scan/results/scan.png)

[All 25 signed maps](01_position_scan/results/perturbations.png) · [CSV](01_position_scan/results/scan.csv)

## 02 · Injection recovery with the historical refined prior

The final two fits use the Refine-Mass γ median ±0.2, clipped to [1.3, 2.8].
The original steepest-gradient location is now supplied explicitly. C was
only fitted through Mass-Control; it has **no** search result.

| Case | (x, y) arcsec | Local residual RMS | Δln Z | Recovered b_sub (arcsec) |
| --- | --- | ---: | ---: | ---: |
| Original | (−0.55, −0.55) | 0.886 | −2.67 | 0.0108 |
| A, arc center | (−0.65, −0.65) | 1.110 | +8.88 | 0.0378 |
| B, brightest pixel | (−0.75, −0.55) | 0.993 | +10.24 | 0.0411 |
| C, largest scan SNR | (−0.45, −0.45) | 0.843 | — | — |

![Mass-Control residuals for the four positions](02_injection_recovery/results/comparison.png)

[Local metrics](02_injection_recovery/results/metrics.csv) use 49 pixels within
0.4″ of each injection. For residual `r = (data − model)/σ_fit` and template
`t = ΔI/σ_fit`, the correlations compare adjacent pixels or r with t; the
projection is `r·t / ||t||`. These are descriptive, not calibrated significances.
The only >3σ pixel in A and B is the same +3.45σ noise fluctuation at
(−0.85″, −0.85″). [Blind searches](02_injection_recovery/results/comparison.csv)
favor A and B despite weak visual residuals. The refined prior bounds also
change with position, so this does not isolate geometry alone.

## 03 · Slope prior at B

The [paired comparison](03_gamma_prior/results/comparison.csv) holds the image
and first six stages fixed. Both final hypotheses are resampled for each prior.
The refined interval [1.830, 2.230] excludes the injected slope. Widening it
moved the strength estimate closer to truth, while increasing its uncertainty.

| Prior | Δln Z | Search γ | b_sub, median [16%, 84%] (arcsec) |
| --- | ---: | ---: | ---: |
| [Refined](03_gamma_prior/results/refined_recovery.png) | +10.24 | 2.207 | 0.0411 [0.0359, 0.0460] |
| [Wide](03_gamma_prior/results/wide_recovery.png) | +11.93 | 2.279 | 0.0489 [0.0419, 0.0559] |

The wide prior is now the demo default. A single recovery does not establish
unbiased inference. Δln Z here compares subhalo hypotheses **within** each
prior, not the evidence for one prior versus the other.

## 04 · Negative control

Set `b_sub = 0` and run all eight stages from scratch with wide γ. The
[zero-strength mock](04_false_positive/results/D_no_subhalo_truth.json) has
zero ideal perturbation; its nominal coordinates have no physical meaning.
[Search versus Control](04_false_positive/results/comparison.csv) gives
Δln Z = −2.60 for D versus +11.93 for B. D improves χ² by 10.37 but the
evidence favors the smooth model. A positive strength median under a
non-negative continuous prior is not itself a detection. See the
[posterior](04_false_positive/results/perturber_posterior.png).

![Negative control](04_false_positive/results/perturber_comparison.png)

A false-positive rate would require a specified decision threshold and many
independent noise realizations. The historical locations were selected after
examining the scan and residuals; these runs are exploratory.

## 05 · Search sampling budget

[Experiment 05](05_sampling_budget/README.md) uses a new seven-stage B fit,
then compares 500, 1000 and 2000 live points in the rectangular search
against a 500-point Arc CDF reference. The two larger runs recovered the
injection; the 500-point rectangular run missed the dominant mode.
