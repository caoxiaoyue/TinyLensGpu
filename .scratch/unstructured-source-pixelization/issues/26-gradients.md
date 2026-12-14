# 26: Qualify end-to-end gradient accuracy

**What to build:** Measure dense and operator likelihood gradients over the specified lens and prior parameters on matched data, geometry, active sets and probes.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [22 Constrain source and foreground amplitudes](22-joint-positive.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 11, 29, 30, 31, 32

- [x] Meet FP64 relative error below 1e-4 against step-converged differences, FP32 median relative difference below 1% versus FP64 and direction cosine above 0.999 on informative gradients.
- [x] Report component and norm errors, near-zero and invalid cases, support and bin crossings and coincident-node approaches. Separate SLQ bias from AD error.

## Comments

Claimed on `t3/implement-gradient-verification` from integration `0285ca5`. The approved verification interfaces are the compiled public scalar likelihood (total derivative) and evaluate() (geometry, solver validity and active sets). Matched dense scores isolate determinant approximation error.

Implementation `4c1662d`, [validation and reproduction](../../../docs/validation/unstructured-gradients.md)
in `80f319a`. [Raw measurements](../experiments/gradients.jsonl) and
[component, norm and SLQ errors](../experiments/gradient_errors.txt)
cover 52 jobs and 64 matched vectors in both precisions. Qualification
applies to the stated small configurations only. No release default
was selected.

All 36 conditioned checks passed, including both EPL priors with all
ten components, source-only and joint shear, active constraints and
the SIS boundary and near-zero controls. FP64 relative component errors
were below 1.79e−8. The largest FP32 median was 0.459% and minimum
cosine exceeded 0.9999895. First-order cases use damping 0.1 and
regularization bandwidth scale 8, changing the physical prior.

The unfiltered audit exits 1. Eight of 28 stress comparisons passed,
ten missed FP32 accuracy and ten had invalid FP32 gradients. Preserve
these restrictions for ticket 30. The issue 17 and 21 MLS reversals
persist at four probes and depth six despite correct FP64 AD. A complete
block and full depth restored both directions. The issue 18 graph rho
error persists with matched operator precision runs (4.72% automatic,
4.21% explicit anchors). For issue 22 the 1,000-step MLS solve failed.
At 20,000 steps FP64 missed the initial derivative check by 1.35e−7
above threshold and passed an extended step scan. FP32 still failed.
The original weak damping and partial budgets remain unqualified.

Ran the full generator and conditioning commands in the validation
report in this checkout without workspace files. Recheck the retained
records from the root and run the focused regressions with

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
D=.scratch/unstructured-source-pixelization/experiments
ruff check "$D"/gradient*.py tests/test_unstructured_slq.py
python "$D/gradient_report.py" --conditioned < "$D/gradients.jsonl" > /tmp/verified26
cmp /tmp/verified26 "$D/gradient_errors.txt"
cd tests
pytest -qs --tb=short test_unstructured_joint_positive.py -k 'weak_foreground or adjoint'
pytest -qs --tb=short test_unstructured_slq.py -k 'fixed_probe or converge or unresolved'
pytest -qs --tb=short test_unstructured_coverage.py -k 'capacity_failure or weak_nonzero or moving_node'
```

Ruff, audit replay and byte comparison passed. CUDA regressions passed
3, 5 and 5 cases respectively. Integration merge reported already up
to date at `0285ca5`.
