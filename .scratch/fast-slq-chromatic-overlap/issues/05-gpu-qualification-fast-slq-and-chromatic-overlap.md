# 05: Qualify FastSLQ and ChromaticOverlap accuracy, throughput, and VRAM on GPU

**What to build:** A maintainer verifies on the target CUDA GPU that both recalibrated `evidence_logdet="slq"` (`FastSLQ`) and accelerated `evidence_logdet="overlap"` (`ChromaticOverlap`) satisfy accuracy, single/batched throughput, peak VRAM, and zero-scratch-dependency requirements across source-only and joint semi-linear inversion benchmarks.

**Blocked by:** [02 — Recalibrate SLQ default probe budgets and vectorized chunking](02-recalibrate-slq-defaults-and-chunking.md), [04 — Support joint semi-linear inversion, autodiff, and batched chunking on accelerated Overlap](04-joint-autodiff-and-batching-accelerated-overlap.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

- [x] Same-host CUDA qualification in `tinylens_gpu` measures matched `40×40` exact dense comparisons and `80×80` source-only (first- and second-order) plus joint semi-linear inversion benchmarks (`"slq"`, `"overlap"`, and `"block"` baseline).
- [x] Qualification records preparation time, first JIT compilation time, warmed single-point and `make_likelihood` batched throughput (`prop/s`), forward and `vmap(grad)` peak GPU memory, and relative accuracy against dense Cholesky.
- [x] All affected core test suites (SLQ, Overlap, evidence floor, adaptive image, pixelized operator, pixelized inversion, and repository boundaries) pass cleanly without importing or referencing disposable scratch directories or `B1938+666`.
- [x] Reproducible commands, exact configurations, and numerical qualification outcomes are published in a maintained validation document and linked from ticket completion comments.

## Comments

- Claimed on integration/fast-slq-chromatic-overlap (assigned to implementer 05 worktree).
- Resolved on `integration/fast-slq-chromatic-overlap`: implementation commit `e2187e8e7e3e53a77457536147bbe5d06335976e` on `t3/qualify-fast-slq-overlap-gpu`, merged via `--no-ff` commit `7d1a2962971f429e3c0af2dcbd97f3f453061d7b`.
- Maintained artifacts: validation report [docs/validation/fast-slq-and-chromatic-overlap-qualification.md](../../../docs/validation/fast-slq-and-chromatic-overlap-qualification.md) and qualification script [benchmarks/qualify_fast_slq_chromatic_overlap.py](../../../benchmarks/qualify_fast_slq_chromatic-overlap.py).
- RTX 5080 (16,303 MiB VRAM, `tinylens_gpu`, Float32 operator vs Float64 exact dense Cholesky) headline qualification summary:
  - `40×40` exact dense parity & optimum recovery: dense helper agrees with `PixelizedImageProbModel` (`solver_type="cholesky"`) to `1.09e-11` (source-only) / `1.14e-11` (joint Sérsic); both `"slq"` and `"overlap"` recover exact dense optima (`Δ ln λ* = 0.00`, `Δγ* = 0.00`, `Δθ_E* = 0.00`) while `"block"` shifts `ln λ*` by `+0.25` and `γ*` by `-0.01`; regularization sweep rel. RMSE across 1st / 2nd / wide-PSF (`0.15"`) / adaptive (`ρ = 3.0`): `"slq"` `11.139 / 0.239 / 15.746 / 5.199` nats, `"overlap"` `2.751 / 3.035 / 2.505 / 1.693` nats vs `"block"` `363.691 / 25.152 / 242.789 / 138.651` nats.
  - `80×80` accuracy vs dense Cholesky (rel. RMSE): `"slq"` (`P3(9, k=12)` 1st-order, `P3(9, k=8)` 2nd-order) `1.506` (source 1st), `0.799` (source 2nd), `3.098` (wide PSF `0.15"`), `1.507` (joint Sérsic 1st); `"overlap"` (`ChromaticOverlap`, `tile=10`) `4.824` (source 1st), `8.509` (source 2nd), `2.682` (wide PSF `0.15"`), `4.828` (joint Sérsic 1st); vs `"block"` `372.033 / 16.826 / 135.197 / 372.186` nats.
  - `80×80` single-point & batched (`B=48` + remainder-11 parity) throughput and VRAM:
    - Single-point: `"slq"` `98.22 / 98.14 / 59.31 prop/s` (`10.18 / 10.19 / 16.86 ms`, `144.3–146.4 MiB` live / `254.0 MiB` pool) for source 1st / source 2nd / joint Sérsic 1st; `"overlap"` `151.77 / 121.23 / 67.89 prop/s` (`6.59 / 8.25 / 14.73 ms`, `380.2–391.8 MiB` live / `510.0–542.0 MiB` pool).
    - Batched `make_likelihood(..., vectorized=True)` (`B=48`): `"slq"` (`chunk=4/2/4`) `144.24 / 138.20 / 108.19 prop/s` (`530.7 / 274.2 / 530.7 MiB` live, `638.0 / 382.0 / 638.0 MiB` pool); `"overlap"` (`chunk=8`) `160.75 / 136.16 / 106.46 prop/s` (`2355.3 / 2726.5 / 2187.5 MiB` live, `3070.0 / 5246.0 / 3070.0 MiB` pool), with exact remainder-11 parity.
    - Reverse-mode (`grad` and `vmap(grad)` `B=4`) & HLO audit: `"slq"` `717.6–761.8 MiB` live (`1278.0 MiB` pool) `grad` and `2767.7–3165.6 MiB` live (`4350.0 MiB` pool) `vmap(grad)`; `"overlap"` `636.2 MiB` live (`766.0 MiB` pool) `grad` and `2316.1–2319.9 MiB` live (`4606.0 MiB` pool) `vmap(grad)`, with zero prohibited full-grid tensors and `color_stride = 34` (`p^2 / n^2 = 0.1806`).
- Verification outcomes:
  - Ticket 05 branch (`t3/qualify-fast-slq-overlap-gpu`, `e2187e8e7e3e53a77457536147bbe5d06335976e`): 9-file core suite (`tests/test_slq_evidence.py`, `tests/test_overlap_evidence.py`, `tests/test_evidence_floor.py`, `tests/test_adapt_image.py`, `tests/test_pixelized_operator.py`, `tests/test_operator_autodiff.py`, `tests/test_pixelized_inversion.py`, `tests/test_repository_boundaries.py`, `tests/test_boundary.py` `-m "not slow"`) yielded `524 passed, 1 failed, 38 deselected in 1723.06s (0:28:43)` — sole failure is the pre-existing `evidence_logdet="block"` Float32 PNPG FD jitter in `test_operator_reconstruction_and_evidence_jacobian[True-True-pnpg]`, which passed standalone (`8 passed, 16 deselected in 54.34s`) and has `0.000000` diff in Float64; `pytest tests/test_repository_boundaries.py tests/test_boundary.py` yielded `20 passed in 7.30s`.
  - Post-merge on `integration/fast-slq-chromatic-overlap` (`7d1a2962971f429e3c0af2dcbd97f3f453061d7b`) in `tinylens_gpu`: `pytest tests/test_repository_boundaries.py tests/test_boundary.py` -> `20 passed in 7.29s`; `python -m py_compile benchmarks/qualify_fast_slq_chromatic_overlap.py` -> exit `0`; hygiene `git grep` checks across `TinyLensGpu/`, `tests/`, `benchmarks/qualify_fast_slq_chromatic_overlap.py`, and `docs/validation/fast-slq-and-chromatic-overlap-qualification.md` -> `0` matches.
