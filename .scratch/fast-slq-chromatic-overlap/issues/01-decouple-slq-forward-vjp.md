# 01: Decouple SLQ forward probe parallelism from checkpointed VJP

**What to build:** A modeler calling `evidence_logdet="slq"` gets full-parallel `jax.vmap` probe execution in forward evaluation while `jax.grad` and `vmap(jax.grad)` remain bounded in peak device memory through a chunked checkpointed custom VJP, with identical numerical values and derivatives at unchanged probe and step counts.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

- [x] Forward `evidence_logdet="slq"` evaluations execute all probing vectors in a single vectorized `jax.vmap` pass rather than mapping small probe chunks sequentially in forward mode.
- [x] Reverse-mode differentiation (`jax.grad` and `vmap(jax.grad)`) routes through a `custom_vjp` backward pass that recomputes per-probe derivatives via checkpointed `lax.map` chunking (`batch_size=2` for large step counts, `batch_size=4` otherwise) without storing full Krylov basis tensors across probes in the forward residuals.
- [x] Existing Golub–Kahan double reorthogonalization, Daleckii–Krein spectral VJPs (`e1_log_svd`, `e1_log_e1`, `e1_log_one_minus`), second-order cyclic-reduction accuracy checks, and block-QR fallback behavior remain intact.
- [x] Zero-, first-, and second-order precision cases agree with pre-refactor scalar forward scores and Float64 analytical-versus-finite-difference derivatives at matching probe and step budgets.
- [x] `make_likelihood` preserves scalar/batched parity and bounded device memory during forward and gradient execution across SLQ regressions.

## Comments

- Claimed on `integration/fast-slq-chromatic-overlap` (assigned to implementer 01 worktree).
- Resolved on `integration/fast-slq-chromatic-overlap`: implementation commit `9f67c961e1d1324468590d05420a6d01fc45ecb2` on `t3/decouple-slq-forward-vjp`, merged via `cbc605a51b6645a9f6e6b77e292b71ba9a4b94c0`; verified in `tinylens_gpu` with `XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 pytest tests/test_slq_evidence.py -m "not slow"` (`122 passed, 25 deselected in 598.05s`).
