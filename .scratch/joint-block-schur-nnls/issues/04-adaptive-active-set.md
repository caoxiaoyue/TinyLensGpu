# 04: Active-set prediction and adaptive work sizes

**What to build:** Reduce work on joint proposals with different numbers of zero source intensities without changing the accepted solution.

**Blocked by:** 03: Robust corrections and explicit solve failures

**Status:** ready-for-agent
**State:** resolved

- [x] Use prediction only to initialize constraints; verify problems whose final zero set differs from the prediction.
- [x] Exercise dynamic sizes, zero versus free principal blocks and safely redundant lower bounds on sparse, dense and transition cases. Retain all variables in the final audit and full determinant.
- [x] Compare scores, reconstructions and feasibility with the reference and robust baseline. Record matched warmed-up timings by zero-set regime separately from routine correctness tests.

## Comments

- Claimed on main after ec637c5.
- `python benchmarks/joint/active.py` (RTX 5080, tinylens_gpu) passed direct and adaptive FP64 gates for five 900+40 systems spanning both principal blocks. See `docs/validation/joint-adaptive.txt` for 31 interleaved synchronized medians after warm-up; multi-step cases require corrections beyond prediction.
