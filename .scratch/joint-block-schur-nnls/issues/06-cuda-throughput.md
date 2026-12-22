# 06: Fused CUDA elimination and solver throughput

**What to build:** Accelerate complete joint solves on NVIDIA GPUs while retaining numerical behavior across matrix sizes.

**Blocked by:** 05: Incremental updates for large zero sets

**Status:** ready-for-agent
**State:** open

- [ ] Qualify fused positive-definite elimination, parallel root evaluation, register reuse and reduced memory traffic against the prior robust implementation.
- [ ] Check aligned and partial panels, small and large work sets, signed corrections and supported fallback execution where specialized launches are unavailable.
- [ ] Report synchronized solver-only timings and worst numerical differences for fixed input sets, including difficult cases. Preserve validity and independent accuracy checks.
