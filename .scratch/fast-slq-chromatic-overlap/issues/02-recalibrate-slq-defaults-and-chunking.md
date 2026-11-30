# 02: Recalibrate SLQ default probe budgets and vectorized chunking

**What to build:** A modeler or sampler running default `evidence_logdet="slq"` benefits from newly calibrated first- and second-order probe/step defaults and safe automatic `make_likelihood` batch chunking that maximizes GPU throughput without triggering second-order row-paired cyclic-reduction register spilling.

**Blocked by:** [01 — Decouple SLQ forward probe parallelism from checkpointed VJP](01-decouple-slq-forward-vjp.md)

**Status:** ready-for-agent
**State:** claimed

**Spec:** [Parent specification](../spec.md)

- [ ] Default probe stride and Krylov step budgets for first- and second-order regularization are recalibrated (targeting `P3(9, k=12)` / `P4(16, k=12)` for first-order and `P3(9, k=8)` for second-order after verification) with explicit constructor arguments continuing to override defaults.
- [ ] Automatic likelihood batch chunk selection for `"slq"` reflects full-parallel forward probing while explicitly guarding against the second-order row-paired cyclic-reduction GPU register-spilling cliff, and explicit `vectorized_chunk_size` overrides remain honored.
- [ ] Batched `make_likelihood` evaluations match scalar evaluations across identical proposals, including batch sizes not divisible by the chunk width.
- [ ] Float64 accuracy, analytical gradient checks, and default/chunk regression assertions align with the newly qualified `"slq"` defaults across zero-, first-, and second-order regularization.

## Comments

- Claimed on integration/fast-slq-chromatic-overlap (assigned to implementer 02 worktree).
