# 05: Qualify FastSLQ and ChromaticOverlap accuracy, throughput, and VRAM on GPU

**What to build:** A maintainer verifies on the target CUDA GPU that both recalibrated `evidence_logdet="slq"` (`FastSLQ`) and accelerated `evidence_logdet="overlap"` (`ChromaticOverlap`) satisfy accuracy, single/batched throughput, peak VRAM, and zero-scratch-dependency requirements across source-only and joint semi-linear inversion benchmarks.

**Blocked by:** [02 — Recalibrate SLQ default probe budgets and vectorized chunking](02-recalibrate-slq-defaults-and-chunking.md), [04 — Support joint semi-linear inversion, autodiff, and batched chunking on accelerated Overlap](04-joint-autodiff-and-batching-accelerated-overlap.md)

**Status:** ready-for-agent
**State:** claimed

**Spec:** [Parent specification](../spec.md)

- [ ] Same-host CUDA qualification in `tinylens_gpu` measures matched `40×40` exact dense comparisons and `80×80` source-only (first- and second-order) plus joint semi-linear inversion benchmarks (`"slq"`, `"overlap"`, and `"block"` baseline).
- [ ] Qualification records preparation time, first JIT compilation time, warmed single-point and `make_likelihood` batched throughput (`prop/s`), forward and `vmap(grad)` peak GPU memory, and relative accuracy against dense Cholesky.
- [ ] All affected core test suites (SLQ, Overlap, evidence floor, adaptive image, pixelized operator, pixelized inversion, and repository boundaries) pass cleanly without importing or referencing disposable scratch directories or `B1938+666`.
- [ ] Reproducible commands, exact configurations, and numerical qualification outcomes are published in a maintained validation document and linked from ticket completion comments.

## Comments

- Claimed on integration/fast-slq-chromatic-overlap (assigned to implementer 05 worktree).
