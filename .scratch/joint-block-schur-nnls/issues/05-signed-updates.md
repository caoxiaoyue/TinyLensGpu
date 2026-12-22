# 05: Incremental updates for large zero sets

**What to build:** Keep fits efficient when many source pixels are zero and only a few bounds change between corrections.

**Blocked by:** 04: Active-set prediction and adaptive work sizes

**Status:** ready-for-agent
**State:** resolved

- [x] Exercise baseline elimination and signed incremental updates with simultaneous additions and removals, including non-aligned matrix sizes.
- [x] When changes exceed capacity or pivots are unsafe, recover through direct corrections without changing the prior or bypassing final checks.
- [x] Compare objective, KKT, full determinant and reconstructed images against independent references; measure large-zero-set workloads against direct updates.

## Comments

- Claimed on main after 6e45ddc.
- RTX 5080: `cd tests && pytest -q test_joint_signed.py` passed 60 mixed-order panel systems and a simultaneous six-add/six-drop 67-variable case, including capacity fallback. `python benchmarks/joint/active.py` passed all five independent FP64 checks; 466 zeros: 1.361 ms vs wide direct 3.065 ms (31 synchronized medians; prior adaptive direct 1.804 ms in a separate run).
