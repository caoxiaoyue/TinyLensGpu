# 11: JIT and batched joint fits

**What to build:** Let users compile and vectorize joint likelihoods and reconstructions with different active-set sizes in the same batch.

**Blocked by:** 06: Fused CUDA elimination and solver throughput; 08: High-precision MGE and mixed lens-light fits

**Status:** ready-for-agent
**State:** resolved

- [x] Check scalar JIT and vmap at batch sizes 1, 4, 8 and 16 against individual evaluations for scores, diagnostics and reconstructed components.
- [x] Exercise mixed work sizes, difficult corrections and reordered or repeated proposals. Dynamic batch sizing must not change the solution or introduce cross-proposal state.
- [x] An invalid member remains identifiable without contaminating valid neighbors. Verify the same behavior for both scoring and reconstruction.

## Comments

- Claimed on main after d84b6a7.
- `python benchmarks/joint/batch.py`, RTX 5080, tinylens_gpu: passed 1,4,8,16 with duplicates, permutations, nine difficult points, large zero set and NaN strength. Invalid member isolated; worst absolute public score change 9.77e-4, relative source 1.51e-4 and component RMS 4.23e-5. Exercises the custom batch rules shipped with the corresponding solver operations.
