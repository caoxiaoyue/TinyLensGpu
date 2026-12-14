# 28: Measure source reconstruction quality

**What to build:** Compare both placement modes and both prior candidates to uniform and MixCDF cubic Hermite on paired synthetic scenes with known source truth.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [25 Run simulated lens inference from a clean checkout](25-examples.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 6, 15, 18, 38

- [x] Cover all six morphologies and the three lens families with matched PSF, masks, integration and noise. Measure residuals, source errors, peaks, total and local flux, including faint bridges.
- [x] Report uncertainty, failures and resolution trends at matched node budget, runtime and quality. Recommend area, mixing, support and prior damping settings.

## Comments

Claimed on `t3/source-recovery-evaluation` from integration `91ffac6`.

Implemented in `c984501` and `01c6480`. [Validation and reproduction commands](../../../docs/validation/unstructured-source-recovery.md)
and [paired runs](../experiments/source_recovery.csv) plus
[larger square controls](../experiments/source_recovery_runtime.csv)
are retained in `85c234f`. The two scans ran separately on RTX 3090
GPU 2 with FP64 and integration `0285ca5`, without workspace/.
Mass stayed at truth. All 1,296 baseline and 72 runtime fits succeeded.
Of 216 EPL sensitivity fits, 72 failed required-ray coverage and six
wide-support graph fits selected the lowest strength. At 324 nodes
median NRMSE was .203 for MixCDF and .294 for brightness MLS, the
best scattered result. See the report for bridge errors, uncertainty,
matched comparisons, area, support, mixing and damping guidance for 30.

Merged integration through `7d54b0e` in `9bbc1ae`. The intervening
library change guards empty graph padding during differentiation.
Verified the retained design and replayed all six pair-scene EPL methods
at seed 43, σ = .04 and 144 nodes using fresh non-batched evaluations
after the merge. Evidence, foreground flux, NRMSE and image residual
agreed within absolute 1e−7 plus relative 1e−8. All five benchmark
checks passed before and after integration. Ruff passed.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd benchmarks
p=../.scratch/unstructured-source-pixelization/experiments
python -u source_recovery_summary.py "$p/source_recovery.csv" "$p/source_recovery_runtime.csv" --replay
ruff check source_recovery*.py
cd ../tests
pytest -q test_source_recovery.py --tb=short
cd ..
ruff check tests/test_source_recovery.py
```

Final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `7d54b0e`.
