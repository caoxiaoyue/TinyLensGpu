# 05 · Does the rectangular search find the injected mode?

Run `python run_experiment.py` in this directory with `tinylens_gpu` active.
Use `--run-dir PATH` for a fresh output tree (default `../runs/05_sampling_budget`).
The script generates [mock B](../02_injection_recovery/results/B_arc_peak_truth.json)
from scratch and runs through Mass-Control once, then copies those seven
stages into four separate directories. It verifies upstream checkpoint bytes,
prior kind and sampling budgets before exporting summaries to `results/` in
the run directory. No archived checkpoints or earlier experiments are needed.

## Design

B injects a Pseudo-Jaffe subhalo of strength 0.05″ at (−0.75″, −0.55″).
Use the [demo settings](../../README.md): dense Cholesky, wide γ prior
[1.3, 2.8], global search and target effective sample count 1500. Control
uses 500 live points. Only the Search live count changes across the first
three rows. The fourth uses the historical mask-only position prior instead.
The archived run used a fresh upstream fit, not the fit from experiment 03.
All four share the same Control fingerprint and ln Z = 5112.5664.

## Recorded searches

| Position prior | Live | Δln Z | Median b_sub (″) | Within 0.1″ | Search time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Box](results/bbox_500_posterior.png) | 500 | +5.87 | 0.14001 | 0.63% | 198 |
| [Box](results/bbox_1000_posterior.png) | 1000 | +12.47 | 0.04973 | 93.37% | 407 |
| [Box](results/bbox_2000_posterior.png) | 2000 | +12.52 | 0.04987 | 93.37% | 871 |
| [Arc CDF](results/arc_cdf_500_posterior.png) | 500 | +12.68 | 0.04974 | 93.68% | 187 |

[CSV](results/comparison.csv) · [Box 500](results/bbox_500.json) ·
[Box 1000](results/bbox_1000.json) · [Box 2000](results/bbox_2000.json) ·
[Arc CDF 500](results/arc_cdf_500.json). The original JSON files predate
per-stage budget fields. The CSV uses the original sampler timings, not total
pipeline times. `within_01` and `within_02` are fractions of posterior weight
within 0.1″ and 0.2″ of the injection. Coordinates and strengths are medians.

The 500-point box run put most weight in the upper right, despite its best
sample being near the injected position. A volume penalty alone cannot explain
the discrepancy: since the arc is contained in the box and likelihood is
non-negative, Z_box ≥ (7.59/11.20) Z_arc. The Arc CDF estimate implies a
box Δln Z of at least about 12.29 if that estimate is accurate. The larger
runs agree within 0.05 in Δln Z and recover the injected mode. The demo uses
1000 as a cost compromise, not a convergence guarantee. Each budget was run
only once; independent sampler seeds are needed to measure the miss rate.
