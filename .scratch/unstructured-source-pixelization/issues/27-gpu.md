# 27: Qualify GPU memory and runtime

**What to build:** Run the specified five-size synchronized sweep. Compare preconditioners, capacities, chunking, nsub and SLQ budgets for matched scenes.

**Blocked by:** [18 Fit luminosity-weighted operator models](18-operator-luminosity.md), [22 Constrain source and foreground amplitudes](22-joint-positive.md)

**Status:** ready-for-agent
**State:** claimed

[Specification](../spec.md) · User stories 16, 25, 28, 39

- [ ] Demonstrate valid 2048² evidence and gradients with 20,000 nodes on one 24 GB GPU. Record 4096² with 50,000 nodes as a separate stress outcome or limit.
- [ ] Record device, software, precision, PSF, masks, effective rays, compilation and reuse, warm timings, memory, iterations and SLQ cost. Keep timing assertions in benchmarks.

## Comments

Claimed on `t3/gpu-source-pixelization` from integration `0285ca5` for GPU 0.
