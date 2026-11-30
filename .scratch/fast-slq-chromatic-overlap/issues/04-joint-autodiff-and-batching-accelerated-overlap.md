# 04: Support joint semi-linear inversion, autodiff, and batched chunking on accelerated Overlap

**What to build:** A modeler running accelerated `evidence_logdet="overlap"` can fit joint semi-linear inversion models, differentiate moving-mass and adaptive-regularization objectives cleanly with `jax.grad` and `vmap(jax.grad)`, and evaluate batched sampler calls through recalibrated default chunking.

**Blocked by:** [03 — Accelerate source-only Overlap evidence with ChromaticOverlap](03-accelerate-source-only-overlap-evidence.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

- [x] Joint semi-linear inversion under accelerated `evidence_logdet="overlap"` enforces unit-amplitude lens-light bases and positive `lens_light_regularization` per established ADRs, preserves Exact QR Schur over the physical source–lens-light cross curvature block, and matches dense small-grid joint references within `1e-10`.
- [x] Continuous moving-mass scans verify $C^1$ smoothness (`max_d2_kink` without truncation discontinuities), and Float64 `jax.grad` / `vmap(jax.grad)` agree with central finite differences across moving mass, dynamic `adaptive_reg_rho` and `log_lambda_reg`, and joint models in both `compact_gemm` and `masked_gemm` paths.
- [x] Primary linear solve failures and auxiliary evidence failures (including forced `compact_k` overflow) remain cleanly isolated and produce invalid-gradient signals when evidence computation fails.
- [x] Automatic `default_vectorized_chunk_size` for `"overlap"` is recalibrated above `1` after removing the sequential window scan, honoring explicit `vectorized_chunk_size` overrides and matching scalar proposals across arbitrary batch sizes including remainder batches.
- [x] Compiled forward and reverse workspace assertions confirm bounded window-batched allocations without legacy sequential-scan (`prod == 1`) assumptions and with unit-chunk assertions updated to match the qualified automatic policy.

## Comments

- Claimed on integration/fast-slq-chromatic-overlap (assigned to implementer 04 worktree).
- Resolved on `integration/fast-slq-chromatic-overlap`: implementation commit `ef592d495631c861ce7e8d249f679e337d21260e` on `t3/joint-overlap-autodiff-batching`, merged via `78146bd79da8cbd5d575d853e4e3e8370f827f5d`.
- GPU chunk calibration summary (`DEFAULT_OVERLAP_CHUNK_SIZE = 8` on NVIDIA GeForce RTX 5080 16,303 MiB, `80×80` synthetic model, `evidence_block_size=10`, `nsub=4`, `cubic_hermite`, `first-order`, `n_batch=48`, `compact_gemm`):
  - Float32 source-only `psf=0.05"` (`p=34`): `chunk=8` achieved `184.54 prop/s` (`260.10 ms`, `2400.6 MiB` peak alloc / `3070.0 MiB` pool), beating `chunk=12` (`177.55 prop/s`) and `chunk=16` (`107.35 prop/s`, `9342.0 MiB` pool); `chunk=24` hit `cuFFT scratch OOM`.
  - Float32 joint Sersic `psf=0.05"` (`p=34`): `chunk=8` achieved `142.78 prop/s` (`336.19 ms`, `2232.8 MiB` alloc / `3198.0 MiB` pool) — `3.00×` faster than `chunk=1` (`47.56 prop/s`, `1009.16 ms`) and ahead of `chunk=12` (`132.18 prop/s`) and `chunk=16` (`137.48 prop/s`, `9342.0 MiB` pool).
  - Float32 wide PSF `psf=0.15"` (`p=38`): `chunk=8` achieved `153.69 prop/s` (`312.32 ms`, `2624.6 MiB` alloc / `5246.0 MiB` pool), avoiding the `chunk=16` `10366.0 MiB` pool spike.
  - Float64 headroom (`p=34`, `tile=10`): `chunk=8` stayed within 16 GiB VRAM for source-only (`4564.9 MiB` alloc / `6313.1 MiB` pool, `14.45 prop/s`) and 8-basis joint Gaussian (`4459.0 MiB` alloc / `8450.0 MiB` pool).
- Verified on `integration/fast-slq-chromatic-overlap` in `tinylens_gpu` with `XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`:
  - `pytest tests/test_overlap_evidence.py tests/test_operator_autodiff.py -m "not slow"` (`58 passed, 3 deselected in 676.11s (0:11:16)`, 0 failed)
  - `CASKADE_BACKEND=jax pytest tests/test_evidence_floor.py -k "default_chunk_sizes"` (`1 passed, 17 deselected in 3.37s`, 0 failed)
