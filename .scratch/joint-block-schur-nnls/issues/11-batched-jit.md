# 11: JIT and batched joint fits

**What to build:** Let users compile and vectorize joint likelihoods and reconstructions with different active-set sizes in the same batch.

**Blocked by:** 06: Fused CUDA elimination and solver throughput; 08: High-precision MGE and mixed lens-light fits

**Status:** ready-for-agent
**State:** open

- [ ] Check scalar JIT and vmap at batch sizes 1, 4, 8 and 16 against individual evaluations for scores, diagnostics and reconstructed components.
- [ ] Exercise mixed work sizes, difficult corrections and reordered or repeated proposals. Dynamic batch sizing must not change the solution or introduce cross-proposal state.
- [ ] An invalid member remains identifiable without contaminating valid neighbors. Verify the same behavior for both scoring and reconstruction.
