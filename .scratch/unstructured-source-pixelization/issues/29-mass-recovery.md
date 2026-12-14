# 29: Measure lens mass bias and optimizer reliability

**What to build:** Compare mass inference for the four grid configurations and both candidate priors across the approved synthetic scenes, noise levels, resolutions and initializations.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [25 Run simulated lens inference from a clean checkout](25-examples.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 23, 30, 38

- [x] Measure EPL slope and Einstein radius bias and scatter, evidence drift, solver failures and optimizer recovery. Count stationary failed starts separately from successful fits.
- [x] Report paired uncertainty, strength clipping over the initial prior range and sensitivity to luminosity aggregation. Retain inputs and commands to reproduce recommendations.

## Comments

Claimed on `t3/mass-recovery-study` from integration `91ffac6`.

Study implementation `8251488`, aggregation control `cfd8e33`,
audit and tests `4a080ad`, retained evidence and [validation report](../../../docs/validation/unstructured-mass-recovery.md)
`81668a5`. Merged integration through `83102c4`. The final merge
reported already up to date. No library changes for this issue.

[Inputs, commands and metric definitions](../experiments/mass_results/README.md)
cover the main run and disposable MLS aggregation control. On GPU 3
with the documented tinylens_gpu environment, from the experiments
directory, `pytest -q test_mass_study.py --tb=short` passed 15 checks.
`ruff check mass_study.py mass_report.py test_mass_study.py` passed.
`python mass_report.py /tmp` audited 5,184 starts from the four output
streams. Replaying `python mass_report.py` from the archived starts
reproduced both CSV hashes and `git diff --exit-code -- mass_results`
passed.

Of 4,896 main starts, 3,446 recovered, 1,000 improved and converged
outside tolerance, 450 failed coverage and none remained stationary.
No solver, evidence, gradient or other optimizer failure was observed.
The 288 aggregation controls are reported separately. Neither scattered
prior is qualified by these small-grid fits. Retain the coverage failures,
frequent lower-bound clipping and conditional slope bias for ticket 30.
