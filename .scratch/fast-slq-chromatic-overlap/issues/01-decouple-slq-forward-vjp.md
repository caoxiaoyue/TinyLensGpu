# 01: Decouple SLQ forward probe parallelism from checkpointed VJP

**What to build:** A modeler calling `evidence_logdet="slq"` gets full-parallel `jax.vmap` probe execution in forward evaluation while `jax.grad` and `vmap(jax.grad)` remain bounded in peak device memory through a chunked checkpointed custom VJP, with identical numerical values and derivatives at unchanged probe and step counts.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** claimed

**Spec:** [Parent specification](../spec.md)

- [ ] Forward `evidence_logdet="slq"` evaluations execute all probing vectors in a single vectorized `jax.vmap` pass rather than mapping small probe chunks sequentially in forward mode.
- [ ] Reverse-mode differentiation (`jax.grad` and `vmap(jax.grad)`) routes through a `custom_vjp` backward pass that recomputes per-probe derivatives via checkpointed `lax.map` chunking (`batch_size=2` for large step counts, `batch_size=4` otherwise) without storing full Krylov basis tensors across probes in the forward residuals.
- [ ] Existing Golub–Kahan double reorthogonalization, Daleckii–Krein spectral VJPs (`e1_log_svd`, `e1_log_e1`, `e1_log_one_minus`), second-order cyclic-reduction accuracy checks, and block-QR fallback behavior remain intact.
- [ ] Zero-, first-, and second-order precision cases agree with pre-refactor scalar forward scores and Float64 analytical-versus-finite-difference derivatives at matching probe and step budgets.
- [ ] `make_likelihood` preserves scalar/batched parity and bounded device memory during forward and gradient execution across SLQ regressions.

## Comments

- Claimed on `integration/fast-slq-chromatic-overlap` (assigned to implementer 01 worktree).
