# 05: Incremental updates for large zero sets

**What to build:** Keep fits efficient when many source pixels are zero and only a few bounds change between corrections.

**Blocked by:** 04: Active-set prediction and adaptive work sizes

**Status:** ready-for-agent
**State:** open

- [ ] Exercise baseline elimination and signed incremental updates with simultaneous additions and removals, including non-aligned matrix sizes.
- [ ] When changes exceed capacity or pivots are unsafe, recover through direct corrections without changing the prior or bypassing final checks.
- [ ] Compare objective, KKT, full determinant and reconstructed images against independent references; measure large-zero-set workloads against direct updates.
