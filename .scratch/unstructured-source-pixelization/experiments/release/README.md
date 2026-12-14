# Repeat the integrated qualification

[Release report](../../../../docs/validation/unstructured-release.md) ·
[Issue 30](../../issues/30-release.md)

Use a fresh clone at the release commit. The records here are outputs.
None is an input to the simulations. The modes below are independent.
Keep each timed device free of other compute jobs. The original run
shared CPU compilation resources across four RTX 3090s. Repeating
sequentially is fine. Use a different process for each suite.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
test ! -e workspace
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda
D=.scratch/unstructured-source-pixelization/experiments
out=$(mktemp -d)
echo "$out"
```

## Precision, geometry and prior

From the root, generate every case. The two audits read the new runs.
A nonzero full audit means at least one comparison failed. Keep those
rows. Parallel jobs can write separate files and concatenate them before
the audit. The release run used up to five concurrent gradient jobs.
The last command runs a separate ten-parameter EPL check using the library
settings for both candidate priors, with the same data and anchors as
the other EPL checks. Its printed PASS/FAIL pairs are FP64 and FP32.

```bash
export CUDA_VISIBLE_DEVICES=1
python "$D/calibrate_areas.py" > "$out/areas.txt"
python -u "$D/compare_priors.py" > "$out/priors.txt"
python "$D/gradient_conditioning.py" > "$out/conditioning.txt"
python "$D/gradient_report.py" --jobs | while read -r scene backend; do
    python "$D/gradients.py" "$scene" "$backend" || exit 1
done > "$out/gradients.jsonl"
python "$D/gradient_report.py" --conditioned < "$out/gradients.jsonl" > "$out/conditioned.txt"
python "$D/gradient_report.py" < "$out/gradients.jsonl" > "$out/audit.txt"
python -u "$D/release_defaults.py" gradients > "$out/default-gradients.txt"
```

## Source and mass

The first two fixed-mass controls preflight each automatic grid, then
fit the 17 strengths and measure recovery only when all required rays
are valid. The second increases both active widths to the node count.
These controls share a device with other jobs. Ignore their timings.
The separately timed paired scan uses the exact settings from
[28](../../../../docs/validation/unstructured-source-recovery.md).

```bash
export CUDA_VISIBLE_DEVICES=1
for study in source resized; do
    python -u "$D/release_defaults.py" "$study" > "$out/$study.jsonl"
done
for family in SIS SIE EPL; do
    python -u "$D/release_defaults.py" "$family" > "$out/default-$family"
done
cat "$out"/default-{SIS,SIE,EPL} | gzip -n > "$out/default-mass.jsonl.gz"
export CUDA_VISIBLE_DEVICES=2
(
    cd benchmarks
    python -u source_recovery.py > "$out/source_recovery.csv"
    python -u source_recovery.py --runtime > "$out/source_recovery_runtime.csv"
    python -u source_recovery_summary.py "$out/source_recovery.csv" "$out/source_recovery_runtime.csv" --replay > "$out/source-report.txt"
)
```

[29](../mass_results/README.md) defines all fits, paired estimators and
thresholds. The aggregation control patches a temporary package copy.
Run the report in a fresh directory to avoid replacing the prior study.
The original isolated run wrote to its clone's mass_results directory.

```bash
export CUDA_VISIBLE_DEVICES=3
(
    cd "$D"
    for family in SIS SIE EPL; do
        python mass_study.py "$family" > "$out/mass29-$family.jsonl" &
    done
    bash mass_aggregation.sh > "$out/mass29-control.jsonl" &
    wait
    python - "$out" <<'PY'
from pathlib import Path
from collections import Counter
import gzip, json, sys
from mass_report import report, verify, design
out = Path(sys.argv[1])
report(out, out)
with gzip.open(out / "default-mass.jsonl.gz", "rt") as stream:
    rows = list(map(json.loads, stream))
for family in ("SIS", "SIE", "EPL"):
    verify([r for r in rows if r["family"] == family],
           (c for c in design(family) if c.method in ("graph", "mls")))
print(Counter(r["state"] for r in rows))
PY
    pytest -q test_mass_study.py --tb=short
)
```

## Synchronized GPU measurements

Use one process per row. The default-settings comparison retains the
explicit dynamic anchors, graph candidate, detector, two parameter vectors
and nsub from [27](../../../../docs/validation/unstructured-source-gpu.md).
It takes the bandwidths, storage and solver settings from the library.
A limit record gives a compiler allocation requirement before dispatch.
It does not establish a successful gradient.

```bash
export CUDA_VISIBLE_DEVICES=0
b=benchmarks/unstructured_resources.py
{
    for side in 2048 128 256 512 1024; do python "$b" "$side"; done
    python "$b" 256 --preconditioner block
    python "$b" 256 --width 32 --reg_width 48
    python "$b" 256 --chunk 1024
    python "$b" 256 --nsub 2
    python "$b" 256 --probes 16 --steps 24
    python "$b" 256 --prior mls
    XLA_CLIENT_MEM_FRACTION=0.94 python "$b" 4096
} > "$out/gpu.jsonl"
{
    for side in 128 256 512 1024; do python "$b" "$side" --defaults; done
    XLA_CLIENT_MEM_FRACTION=0.92 python "$b" 2048 --defaults
} > "$out/gpu-defaults.jsonl"
# Expected to exit nonzero at the PCG gate. Keep the JSON row.
XLA_CLIENT_MEM_FRACTION=0.92 python "$b" 2048 --defaults --prior mls > "$out/gpu-mls.jsonl"
```

The original resource runs used GPU 0. After the change in `3f70631`,
the 2048² and 4096² narrow runs used GPU 1. The 1024² and 2048²
constructor settings ran on GPU 2, with the 2048² graph retry on
GPU 0 and MLS on GPU 2. Unset XLA_CLIENT_MEM_FRACTION for the failed
allocator trials. For the earlier estimates, use `9292bad` with
the same commands and no fraction override. The intermediate
`psf-only.jsonl` case added only the PSF scan checkpoint to that revision.
The extra PSF-only gradient matrix used the same gradient commands
on that intermediate revision with the scan checkpoint unconditional.
These intermediate records are diagnostic. In particular,
`allocator-failure.jsonl` contains the GPU samples taken in the runner's
finally block before the OOM exception propagated.

## Regression suites

Use the environment above in a clone with no disposable directory.
Review example modules before selecting files and keep the dedicated
excluded workflow out of collection. Run from each suite directory.
The example run used per-file processes after combined collection failed.
The commands below continue through failures. For a diagnostic rerun
keep the CPU backend available to JAX host callbacks.

```bash
(
    cd tests
    export CUDA_VISIBLE_DEVICES=1
    for file in test_*.py; do
        pytest -q --tb=short "$file"
    done
)
(
    cd examples/tests
    export CUDA_VISIBLE_DEVICES=3
    for file in test_*.py; do
        [[ $file == *1938* ]] && continue
        pytest -q --tb=short "$file" -k 'not 1938'
    done
)
(
    cd benchmarks
    export CUDA_VISIBLE_DEVICES=0
    pytest -q --tb=short test_*.py
)
```

The measured core run split the sorted file list by parity on GPU 1
and 3. Two long modules restarted by node ID on GPU 3. Use this
equivalent partition for the final 64 and 153 cases. The callback
selector includes the whole parametrized function. Files from each
split ran in separate processes.

```bash
(
    cd tests
    export CUDA_VISIBLE_DEVICES=3
    nodes() {
        pytest --collect-only -q -o addopts= "$1" | sed -n 's@^tests/@@p'
    }
    nodes test_operator_inference.py | split -n r/8 -d - "$out/inference"
    nodes test_slq_evidence.py > "$out/slq.nodes"
    python - <<'PY' > "$out/callbacks"
import ast
from pathlib import Path
for f in ast.parse(Path("test_slq_evidence.py").read_text()).body:
    if isinstance(f, ast.FunctionDef) and "jax.debug.callback" in ast.unparse(f):
        print("test_slq_evidence.py::" + f.name)
PY
    grep -Fv -f "$out/callbacks" "$out/slq.nodes" | split -n r/7 -d - "$out/slq"
    for f in "$out"/slq[0-9][0-9]; do
        mapfile -t cases < "$f"
        pytest -q --tb=short "${cases[@]}"
    done
    export JAX_PLATFORMS=cuda,cpu
    for f in "$out"/inference[0-9][0-9]; do
        mapfile -t cases < "$f"
        pytest -q --tb=short "${cases[@]}"
    done
    while read -r node; do pytest -q --tb=short "$node"; done < "$out/callbacks"
)
```

For controls against the pre-implementation tree, extract
`git archive 59f656f` into an empty directory, reset PYTHONPATH to
its absolute path, change into its tests directory and run the same
failed node IDs with `JAX_PLATFORMS=cuda,cpu pytest -q --tb=short`.
Run precision controls in separate processes with `JAX_ENABLE_X64=1`.
The mask-tool check used temporary dependencies outside the checkout.

```bash
pip install --target "$out/extras" --no-deps matplotlib==3.10.8 ipython==8.37.0
pip install --target "$out/ipython" ipython==8.37.0
(
    cd examples/tests
    PYTHONPATH="$PYTHONPATH:$out/extras:$out/ipython" pytest -q test_mask_tool.py
    JAX_ENABLE_X64=1 pytest -q test_param_subhalo_search.py
    pytest -q test_joint_fit_plotting.py
)
```

The initial counts include failures observed before the local fixes.
Use [core.txt](core.txt), [examples.txt](examples.txt) and
[benchmarks.txt](benchmarks.txt) to identify modules and node IDs.
From the clone root, the focused rechecks are reproducible with

```bash
pip install --target "$out/lenstronomy" --no-deps lenstronomy==1.14.3
(
    cd tests
    export CUDA_VISIBLE_DEVICES=3 JAX_PLATFORMS=cuda,cpu
    pytest -q test_adapt_image.py -k 'updates_registered or evidence_floor_nan'
    pytest -q test_evidence_floor.py -k 'coarse_low_skips or coarse_low_skip_supports'
    pytest -q test_pixelized_source_support_mask.py -k legacy_m1
    pytest -q test_gmg_preconditioner.py -k 'respect_support_mask or mixed_dtype_promotion'
    pytest -q test_slq_evidence.py::test_zero_order_vmap_skips_supported_logdet_and_handles_mixed_chunks
    pytest -q test_schur_apg_solver.py -k 'masked_block_schur_and_masked_pcg_gmg_call_counts or masked_block_schur_skips_second_gmg or stage3_mge20_tight_polish or kkt_cancellation_guard'
    pytest -q test_overlap_evidence.py::test_chromatic_overlap_large_grid_joint_evaluation_and_fixed_geometry test_overlap_evidence.py::test_joint_chromatic_overlap_isolates_primary_schur_and_overflow_failures
    JAX_ENABLE_X64=1 pytest -q test_multiband_parametric.py
    JAX_ENABLE_X64=1 pytest -q test_adapt_image.py -k fixed_mass_gmg
    JAX_ENABLE_X64=1 pytest -q test_regularization.py::TestGaussianProcessRegularization::test_gaussian_regularization_uses_distance_kernel
    JAX_ENABLE_X64=1 PYTHONPATH="$PYTHONPATH:$out/lenstronomy" pytest -q test_light_profile.py test_mass_profile.py
    pytest -q test_unstructured_slq.py test_unstructured_preconditioning.py
)
(
    export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu
    (cd benchmarks && pytest -q test_performance.py::TestScalability::test_component_count_scaling)
    (cd tests && pytest -q test_slq_evidence.py::test_slq_value_and_grad_no_rematerialization_and_fast_vmap_grad)
)
(cd examples/tests && pytest -q test_unstructured_demo.py)
```
