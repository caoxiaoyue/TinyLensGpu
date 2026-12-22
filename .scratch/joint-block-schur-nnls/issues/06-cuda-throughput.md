# 06: Fused CUDA elimination and solver throughput

**What to build:** Accelerate complete joint solves on NVIDIA GPUs while retaining numerical behavior across matrix sizes.

**Blocked by:** 05: Incremental updates for large zero sets

**Status:** ready-for-agent
**State:** resolved

- [x] Qualify fused positive-definite elimination, parallel root evaluation, register reuse and reduced memory traffic against the prior robust implementation.
- [x] Check aligned and partial panels, small and large work sets, signed corrections and supported fallback execution where specialized launches are unavailable.
- [x] Report synchronized solver-only timings and worst numerical differences for fixed input sets, including difficult cases. Preserve validity and independent accuracy checks.

## Comments

- Claimed on main after 603ed74.
- RTX 5080, tinylens_gpu, CUDA_HOME pointing to nvidia-cuda-cccl-cu12 12.8.90. `JOINT_NNLS_COOPERATIVE=on python benchmarks/joint/active.py`: 14/14 incl. all nine pass reference checks, max solution and half-logdet change zero vs method 2 without resident prediction. 31 paired synchronized measurements after four warm-ups: `docs/validation/joint-fused.txt`. `cd tests && JOINT_NNLS_COOPERATIVE=off pytest -q test_joint_signed.py test_joint_nnls.py`: 3 passed.
