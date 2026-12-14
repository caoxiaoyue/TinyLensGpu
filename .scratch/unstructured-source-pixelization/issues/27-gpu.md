# 27: Qualify GPU memory and runtime

**What to build:** Run the specified five-size synchronized sweep. Compare preconditioners, capacities, chunking, nsub and SLQ budgets for matched scenes.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [22 Constrain source and foreground amplitudes](22-joint-positive.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 16, 25, 28, 39

- [x] Demonstrate valid 2048² evidence and gradients with 20,000 nodes on one 24 GB GPU. Record 4096² with 50,000 nodes as a separate stress outcome or limit.
- [x] Record device, software, precision, PSF, masks, effective rays, compilation and reuse, warm timings, memory, iterations and SLQ cost. Keep timing assertions in benchmarks.

## Comments

Claimed on `t3/gpu-source-pixelization` from integration `0285ca5` for GPU 0.

Implementation `9e8cc5b` fixes NaN mass gradients from graph padding
outside the source cloud. The new four-node regression failed before
the fix and passed afterward. Benchmark `d034cae` and evidence `da873c7`
retain the [runner](../../../benchmarks/unstructured_resources.py),
[model, exact sweep commands and comparisons](../../../docs/validation/unstructured-source-gpu.md)
and [twelve records](../../../docs/validation/unstructured-source-gpu.jsonl).

All five sizes and six matched 256² variants passed on one RTX 3090.
The 2048² FP32 moving SIS grid used 20,000 nodes, 1,455,608 required
rays, graph regularization, Jacobi and four shared probes at depth 12.
Both parameter vectors reused each compiled executable. Evidence averaged
2.84 s and value with gradient 8.45 s warm, with a sampled device peak
of 18,684 MiB. The 4096² stress fit with 50,000 nodes produced finite
evidence twice. Compiled gradient temporaries alone required 54.72 GiB,
so gradients were not dispatched at this size. Budget sensitivity and
issue 26's precision findings remain relevant to release defaults.

Run the linked sweep from this checkout without disposable inputs.
Separate regression verification after integration through `636cf45`
passed 13 CUDA cases and Ruff.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
ruff check benchmarks/unstructured_resources.py tests/test_unstructured_graph.py TinyLensGpu/utils/inversion/graph_energy.py
cd tests
pytest -q test_unstructured_graph.py 'test_unstructured_slq.py::test_fixed_probe_likelihood_gradient[graph]' --tb=short
```

Final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `636cf45`.
