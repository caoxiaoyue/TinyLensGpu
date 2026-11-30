# FastSLQ and ChromaticOverlap GPU Qualification

Same-host CUDA qualification of the integrated operator evidence paths (`"slq"`, `"overlap"`, and `"block"` baseline) in [`PixelizedImageProbModelOperator`](../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py) and [`make_likelihood`](../../TinyLensGpu/Inference/build_likelihood.py). All measurements were generated directly from maintained `TinyLensGpu` modules using [`benchmarks/qualify_fast_slq_chromatic_overlap.py`](../../benchmarks/qualify_fast_slq_chromatic_overlap.py) with zero external-directory or local-scratch dependencies. Supporting design and empirical records: [FastSLQ and ChromaticOverlap technical note](../technical-notes/fast-slq-and-chromatic-overlap-evidence.md) and [feature specification](../../.scratch/fast-slq-chromatic-overlap/spec.md).

## Qualification Summary

- **Accuracy vs. exact dense Cholesky:** On `80×80`, `"slq"` (`P3(9, k=12)` 1st-order, `P3(9, k=8)` 2nd-order) reduces relative evidence RMSE from `372.03` to `1.506` nats (source 1st-order), `16.83` to `0.799` nats (source 2nd-order), `135.20` to `3.098` nats (wide PSF `0.15"`), and `372.19` to `1.507` nats (joint Sérsic 1st-order). `"overlap"` (`ChromaticOverlap`, `tile=10`) achieves `4.824` nats (source 1st-order), `8.509` nats (source 2nd-order), `2.682` nats (wide PSF `0.15"`), and `4.828` nats (joint Sérsic 1st-order). On `40×40` parameter scans, both `"slq"` and `"overlap"` recover exact dense optima (`Δ ln λ* = 0.00`, `Δγ* = 0.00`, `Δθ_E* = 0.00`), whereas `"block"` shifts `ln λ*` by `+0.25` and `γ*` by `-0.01`.
- **Single-point & batched throughput (`80×80`):** At qualified defaults (`slq` `1st chunk=4`, `2nd chunk=2`; `overlap` `chunk=8`), single-point latency is `9.53–16.73 ms` (`59.78–104.94 prop/s`) for `"slq"` and `6.66–14.61 ms` (`68.46–150.11 prop/s`) for `"overlap"`. Batched `make_likelihood(..., vectorized=True)` (`B=48`) reaches `145.43 prop/s` (1st-order), `138.18 prop/s` (2nd-order), and `108.81 prop/s` (joint Sérsic) for `"slq"`, and `159.16 prop/s` (1st-order), `139.13 prop/s` (2nd-order), and `109.37 prop/s` (joint Sérsic) for `"overlap"`, with Float32 remainder-11 scalar/batched parity (max abs diff `2.64e-02–7.62e-02` for `"slq"`, `4.88e-04–1.56e-02` for `"overlap"`, and `0.00e+00–1.56e-02` for `"block"` on `~3,200–6,000`-nat scores).
- **Peak GPU VRAM & bounded workspaces:** All forward, batched, `grad`, and `vmap(grad)` (`B=4`) runs fit comfortably within 16 GiB VRAM (`144.2–146.4 MiB` live / `254 MiB` pool single forward, `274.2–530.7 MiB` live / `382–638 MiB` pool batched, and `2,767.7–3,165.6 MiB` live / `4,350 MiB` pool `vmap(grad)` for `"slq"`; `380.2 MiB` live / `510 MiB` pool single forward, `2,187.5–2,726.5 MiB` live / `3,070–5,118 MiB` pool batched, and `2,316.1–2,319.9 MiB` live / `4,606 MiB` pool `vmap(grad)` for `"overlap"`), with zero prohibited full-grid tensors and `p^2 / n^2 = 0.1806` chromatic channel width in `"overlap"` HLO audits.

## Provenance and Configuration

| Field | Value |
| --- | --- |
| Library revisions | `693bd928fb2cdf276c0b2c40c6d2518103dd736b` (`40×40` and `80×80` accuracy sweeps); `b09ab89394eb85c828c5657e98f4947d0c86957b` (refreshed `perf80` qualification and full core/slow verification pass) |
| GPU | NVIDIA GeForce RTX 5080 (16,303 MiB VRAM, driver 615.71.09) |
| Conda environment | `tinylens_gpu` (Python 3.11.14, JAX 0.7.1, jaxlib 0.7.1, NumPy 2.4.6, SciPy 1.17.1) |
| Runtime flags | `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `CASKADE_BACKEND=jax`, `JAX_ENABLE_COMPILATION_CACHE=false` |
| Working precision | Float32 (`JAX_ENABLE_X64=false`) for operator models; Float64 (`JAX_ENABLE_X64=true`) for exact dense Cholesky references |

### Synthetic Benchmark Configuration

- **Observation & mask:** `100 × 100` image at `dpix = 0.05"` (`N_native = 10,000`), circular outer mask `r > 1.90"` leaving `N_fit = 4,548` active fitted pixels.
- **PSF:** Normalized `15 × 15` 2D Gaussian kernel with `σ = 0.05"` (default) or `σ = 0.15"` (wide-PSF accuracy case).
- **Truth profiles:** `SIE` (`θ_E = 1.0"`, `e1 = 0.1`, `e2 = 0.0`, center `(0, 0)`), `GaussianEllipse` source (`flux = 1.0`, `σ = 0.15"`, center `(0.1", 0.1")`), and for joint semi-linear inversion a `SersicEllipse` foreground (`R_sersic = 1.0"`, `n_sersic = 4.0`, `Ie = 30.0`, `e1 = 0.1`, `e2 = 0.0`, center `(0, 0)`), rendered at `nsub = 8` with noise map `sqrt(max(full_noiseless, 0) / 100 + 0.05^2)` and deterministic `np.random.default_rng(42)` noise.
- **Operator setup:** `nsub = 4`, `cubic_hermite` source interpolation, `fixed_source_bbox = (-0.3, 0.5, -0.3, 0.5)`, `solver_type = "pcg"`, `preconditioner_type = "gmg"`, `block_size = 10`, `evidence_block_size = 10`.
- **Joint semi-linear inversion:** Adds the `SersicEllipse` component as a unit-amplitude lens-light basis (`Ie = 1.0` static, 6 dynamic geometry parameters, `lens_light_regularization = 1e-6`) in compliance with [ADR 0002](../adr/0002-require-unit-amplitude-lens-light-bases.md), using Block–Schur preconditioning per [ADR 0001](../adr/0001-use-block-schur-for-joint-operator-inversion.md) and Exact QR Schur (`_logdet_lens_schur`) for `"slq"` and `"overlap"` evidence scoring.

## Qualified Defaults and Auto-Calibration

| Method | Regime | Qualified Budget / Tile | Automatic `vectorized_chunk_size` | Notes |
| --- | --- | --- | ---: | --- |
| `"slq"` (`FastSLQ`) | `zero-order` | `stride=4` (16 probes), `steps=12` | `4` | Scaled via `DEFAULT_SLQ_ZERO_ORDER_VECTOR_BUDGET = 3072` |
| `"slq"` (`FastSLQ`) | `first-order` | `stride=3` (9 probes), `steps=12` | `4` | Forward `vmap` decoupled from checkpointed `lax.map` VJP |
| `"slq"` (`FastSLQ`) | `second-order` | `stride=3` (9 probes), `steps=8` | `2` | Strictly `< 4` to avoid row-paired CR register-spilling cliffs |
| `"overlap"` (`ChromaticOverlap`) | `40×40` (`σ=0.05"`) | `tile=10`, `p=29`, `r=(1.70, 3.09)` | `8` | `compact_gemm` (`k=2304`, fixed mass) |
| `"overlap"` (`ChromaticOverlap`) | `40×40` (`σ=0.15"`) | `tile=10`, `p=34`, `r=(3.30, 6.00)` | `8` | `compact_gemm` (`k=2560`, fixed mass) |
| `"overlap"` (`ChromaticOverlap`) | `80×80` (`σ=0.05"`) | `tile=10`, `p=34`, `r=(3.21, 5.84)` | `8` | `compact_gemm` (`k=896` fixed mass; `k=1792` moving mass; `p^2/n^2 = 0.1806`) |
| `"overlap"` (`ChromaticOverlap`) | `80×80` (`σ=0.15"`) | `tile=10`, `p=38`, `r=(4.40, 8.00)` | `8` | `compact_gemm` (`k=1024`, fixed mass; `p^2/n^2 = 0.2256`) |
| `"block"` | All | `block_size=10` | `None` (unchunked `vmap`) | Historical block-diagonal preconditioner determinant |

## Matched `40×40` Exact Dense Cholesky Comparisons

The `40×40` exact reference evaluates integrated [`PixelizedImageProbModel`](../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model.py) (`solver_type="cholesky"`) in Float64 (`N_s = 1,600`). Cross-checking our chunked Float64 dense Cholesky helper against `PixelizedImageProbModel` at `ln λ = -9.23` agreed to `1.09e-11` (source-only) and `1.14e-11` (joint Sérsic), well inside `1e-10`.

### Regularization Sweeps (`ln λ ∈ [-13.3, -11.5, -9.23, -7.0, -5.0, -2.0, 0.0, 3.0]`)

Relative errors are anchored at `ln λ = -9.23`. Every evaluation across all three methods returned `valid=True`, `evidence_valid=True`, and `converged=True` (max PCG iterations: `105–106` for 1st-order, `18` for 2nd-order, `133–137` for wide PSF, `79` for adaptive `ρ = 3.0`).

| Regime (`40×40`) | Method | Rel. RMSE (nats) | Max Abs. Rel. Err (nats) | Signed Err @ `-13.3` | Signed Err @ `-9.23` |
| --- | --- | ---: | ---: | ---: | ---: |
| 1st-order (`σ_PSF=0.05"`) | `"slq"` | `11.139` | `28.048` | `-34.28` | `-6.23` |
| 1st-order (`σ_PSF=0.05"`) | `"overlap"` | `2.751` | `6.366` | `+8.51` | `+2.14` |
| 1st-order (`σ_PSF=0.05"`) | `"block"` | `363.691` | `942.793` | `-963.28` | `-20.49` |
| 2nd-order (`σ_PSF=0.05"`) | `"slq"` | `0.239` | `0.541` | `-0.09` | `-0.18` |
| 2nd-order (`σ_PSF=0.05"`) | `"overlap"` | `3.035` | `4.675` | `+4.93` | `+4.68` |
| 2nd-order (`σ_PSF=0.05"`) | `"block"` | `25.152` | `57.549` | `+74.14` | `+16.59` |
| 1st-order Wide PSF (`0.15"`) | `"slq"` | `15.746` | `44.041` | `-45.14` | `-1.10` |
| 1st-order Wide PSF (`0.15"`) | `"overlap"` | `2.505` | `5.228` | `+7.66` | `+2.43` |
| 1st-order Wide PSF (`0.15"`) | `"block"` | `242.789` | `660.213` | `-632.82` | `+27.39` |
| 1st-order Adaptive (`ρ = 3.0`) | `"slq"` | `5.199` | `13.839` | `-14.95` | `-1.11` |
| 1st-order Adaptive (`ρ = 3.0`) | `"overlap"` | `1.693` | `3.608` | `+5.29` | `+1.68` |
| 1st-order Adaptive (`ρ = 3.0`) | `"block"` | `138.651` | `372.626` | `-327.95` | `+44.68` |

### Parameter-Optimum Recovery (`40×40`, 1st-order)

Scans cover `ln λ ∈ [-10.0, -6.5]` (step `0.25`, 15 points), EPL mass slope `γ ∈ [1.85, 2.20]` (step `0.01`, 36 points at `θ_E = 1.0"`, `ln λ = -8.25`), and SIE Einstein radius `θ_E ∈ [0.85", 1.15"]` (step `0.025"`, 13 points at `ln λ = -9.23`).

| Scan | Exact Dense Opt | Method | Recovered Opt | `Δ Opt` | Rel. RMSE (nats) | End-to-End Tilt (nats) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `log_lambda_reg` | `-8.25` | `"slq"` | `-8.25` | `0.00` | `2.173` | — |
| `log_lambda_reg` | `-8.25` | `"overlap"` | `-8.25` | `0.00` | `0.568` | — |
| `log_lambda_reg` | `-8.25` | `"block"` | `-8.00` | `+0.25` | `55.722` | — |
| EPL `γ` | `2.06` | `"slq"` | `2.06` | `0.00` | `0.499` | `+1.20` |
| EPL `γ` | `2.06` | `"overlap"` | `2.06` | `0.00` | `0.103` | `+0.38` |
| EPL `γ` | `2.06` | `"block"` | `2.05` | `-0.01` | `6.828` | `-22.55` |
| SIE `θ_E` | `1.00` | `"slq"` | `1.00` | `0.00` | `0.732` | `-2.33` |
| SIE `θ_E` | `1.00` | `"overlap"` | `1.00` | `0.00` | `0.233` | `+0.72` |
| SIE `θ_E` | `1.00` | `"block"` | `1.00` | `0.00` | `16.830` | `-54.24` |

## Matched `80×80` Exact Dense Cholesky Accuracy

Exact Float64 Cholesky references on the `80×80` source grid (`N_s = 6,400`) evaluate the full normal equations (`6,400 × 6,400` source-only; `6,401 × 6,401` joint Sérsic) over `ln λ ∈ [-13.3, -11.5, -9.23, -7.0, -5.0, -2.0, 0.0, 3.0]` anchored at `ln λ = -9.23`. All evaluations returned `valid=True`, `evidence_valid=True`, and `converged=True` (max PCG iterations: `59` for source 1st, `32–36` for source 2nd, `76–77` for wide PSF, `41` for joint Sérsic 1st).

| Regime (`80×80`) | Method | Rel. RMSE (nats) | Max Abs. Rel. Err (nats) | Signed Err @ `-13.3` | Signed Err @ `-9.23` |
| --- | --- | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `1.506` | `3.410` | `+0.92` | `+0.63` |
| Source 1st-order | `"overlap"` | `4.824` | `9.860` | `+15.07` | `+5.21` |
| Source 1st-order | `"block"` | `372.033` | `1007.831` | `-975.07` | `+32.76` |
| Source 2nd-order | `"slq"` | `0.799` | `1.952` | `-1.99` | `-0.03` |
| Source 2nd-order | `"overlap"` | `8.509` | `15.418` | `+23.22` | `+7.80` |
| Source 2nd-order | `"block"` | `16.826` | `41.400` | `+50.07` | `+8.67` |
| Source 1st-order Wide PSF (`0.15"`) | `"slq"` | `3.098` | `6.716` | `-9.70` | `-2.99` |
| Source 1st-order Wide PSF (`0.15"`) | `"overlap"` | `2.682` | `3.847` | `+6.12` | `+3.85` |
| Source 1st-order Wide PSF (`0.15"`) | `"block"` | `135.197` | `373.308` | `-340.34` | `+32.96` |
| Joint Sérsic 1st-order | `"slq"` | `1.507` | `3.404` | `+0.91` | `+0.63` |
| Joint Sérsic 1st-order | `"overlap"` | `4.828` | `9.854` | `+15.07` | `+5.21` |
| Joint Sérsic 1st-order | `"block"` | `372.186` | `1007.848` | `-971.82` | `+36.03` |

## Matched `80×80` GPU Throughput, Latency, and Peak VRAM

Each `(case, method, phase)` measurement executed in an isolated fresh CUDA subprocess with `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `JAX_ENABLE_COMPILATION_CACHE=false`, following an idle-GPU check. After compilation and first execution, each phase ran 3 synchronized warmup calls before timing 5 synchronized repeats (reporting median and min). The batched phase directly compiles, warms, and times the real public `ll_fn = make_likelihood(model, vectorized=True)` callable on `48` distinct moving-geometry proposals at each method's automatic chunk size (recording combined first-call compile-plus-execution time, warmed throughput, and peak VRAM before verifying Float32 scalar/batched parity via `ll_fn` on an 11-proposal remainder batch). Reverse-mode `vmap(jax.value_and_grad)` evaluated `B = 4` proposals.

### Forward Single-Point Evaluation

| Case (`80×80`) | Method | Prep (s) | Compile (s) | First Exec (s) | Warm Median (ms) | Warm Min (ms) | Throughput (`prop/s`) | JAX Live Peak (MiB) | Device Pool Peak (MiB) | Compiled Temp (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `1.96` | `10.23` | `0.224` | `9.53` | `9.32` | `104.94` | `144.2` | `254.0` | `90.9` |
| Source 1st-order | `"overlap"` | `3.11` | `3.18` | `0.129` | `6.66` | `6.65` | `150.11` | `380.2` | `510.0` | `189.2` |
| Source 1st-order | `"block"` | `2.25` | `2.34` | `0.061` | `4.72` | `4.70` | `211.73` | `76.6` | `142.0` | `47.0` |
| Source 2nd-order | `"slq"` | `1.86` | `6.76` | `0.221` | `10.47` | `10.12` | `95.54` | `145.4` | `254.0` | `101.5` |
| Source 2nd-order | `"overlap"` | `3.16` | `3.75` | `0.169` | `8.29` | `8.27` | `120.61` | `380.2` | `510.0` | `189.2` |
| Source 2nd-order | `"block"` | `2.61` | `2.62` | `0.182` | `5.85` | `5.81` | `171.07` | `76.6` | `142.0` | `47.0` |
| Joint Sérsic 1st | `"slq"` | `1.87` | `11.71` | `0.385` | `16.73` | `16.36` | `59.78` | `146.4` | `254.0` | `91.0` |
| Joint Sérsic 1st | `"overlap"` | `3.17` | `5.12` | `0.197` | `14.61` | `14.56` | `68.46` | `380.2` | `510.0` | `162.5` |
| Joint Sérsic 1st | `"block"` | `2.28` | `3.40` | `0.091` | `7.50` | `7.49` | `133.28` | `76.7` | `142.0` | `47.1` |

### Batched `make_likelihood(..., vectorized=True)` (`B = 48` + Float32 Remainder-11 Parity)

| Case (`80×80`) | Method | Eff. Chunk | Prep (s) | First Call (s) | Warm Batch (ms) | Throughput (`prop/s`) | JAX Live Peak (MiB) | Device Pool Peak (MiB) | Remainder-11 Max Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `4` | `1.87` | `16.05` | `330.05` | `145.43` | `530.7` | `638.0` | `2.64e-02` |
| Source 1st-order | `"overlap"` | `8` | `3.12` | `5.28` | `301.58` | `159.16` | `2355.3` | `3198.0` | `4.88e-04` |
| Source 1st-order | `"block"` | `None` | `2.31` | `3.61` | `103.72` | `462.77` | `2599.8` | `4238.0` | `0.00e+00` |
| Source 2nd-order | `"slq"` | `2` | `1.91` | `13.58` | `347.37` | `138.18` | `274.2` | `382.0` | `7.62e-02` |
| Source 2nd-order | `"overlap"` | `8` | `3.21` | `6.00` | `344.99` | `139.13` | `2726.5` | `5118.0` | `9.77e-04` |
| Source 2nd-order | `"block"` | `None` | `2.66` | `4.90` | `123.82` | `387.66` | `2604.6` | `4238.0` | `7.81e-03` |
| Joint Sérsic 1st | `"slq"` | `4` | `1.92` | `19.92` | `441.14` | `108.81` | `530.7` | `638.0` | `3.91e-02` |
| Joint Sérsic 1st | `"overlap"` | `8` | `3.22` | `8.14` | `438.87` | `109.37` | `2187.5` | `3070.0` | `1.56e-02` |
| Joint Sérsic 1st | `"block"` | `None` | `2.29` | `5.28` | `85.98` | `558.29` | `2728.0` | `4238.0` | `1.56e-02` |

### Reverse-Mode `jax.value_and_grad` and `vmap(jax.value_and_grad)` (`B = 4`)

All scalar and batched gradients across all three methods and all three cases were finite (`grad_norm` `1,189.93–1,304.55` for source 1st, `2,437.78–2,443.47` for source 2nd, `19,602.39–19,605.11` for joint Sérsic), with Float32 `vmap(grad)` vs scalar `grad` max component differences at `6.10e-4 – 1.32e-2` (source-only) and `1.08–1.16` (`~5.5–5.9e-5` relative on joint Sérsic).

| Case (`80×80`) | Method | Phase | Prep (s) | Compile (s) | First Exec (s) | Warm Median (ms) | Throughput (`prop/s`) | JAX Live Peak (MiB) | Device Pool Peak (MiB) | Compiled Temp (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `grad` | `1.91` | `30.89` | `0.648` | `97.61` | `10.25` | `757.0` | `1278.0` | `740.7` |
| Source 1st-order | `"slq"` | `vmap_grad` (`B=4`) | `1.89` | `68.80` | `1.361` | `352.34` | `11.35` | `3165.6` | `4350.0` | `3146.9` |
| Source 1st-order | `"overlap"` | `grad` | `3.12` | `6.27` | `0.182` | `24.08` | `41.53` | `636.2` | `766.0` | `389.2` |
| Source 1st-order | `"overlap"` | `vmap_grad` (`B=4`) | `3.14` | `8.11` | `0.428` | `80.77` | `49.53` | `2316.1` | `4606.0` | `1842.7` |
| Source 1st-order | `"block"` | `grad` | `2.31` | `4.22` | `0.100` | `14.03` | `71.29` | `76.6` | `142.0` | `61.3` |
| Source 1st-order | `"block"` | `vmap_grad` (`B=4`) | `2.26` | `5.45` | `0.211` | `17.89` | `223.58` | `352.1` | `590.0` | `339.1` |
| Source 2nd-order | `"slq"` | `grad` | `1.90` | `26.91` | `0.648` | `73.07` | `13.69` | `717.6` | `1278.0` | `700.2` |
| Source 2nd-order | `"slq"` | `vmap_grad` (`B=4`) | `1.88` | `59.89` | `1.127` | `254.30` | `15.73` | `2767.7` | `4350.0` | `2748.1` |
| Source 2nd-order | `"overlap"` | `grad` | `3.18` | `6.85` | `0.162` | `28.09` | `35.60` | `636.2` | `766.0` | `389.2` |
| Source 2nd-order | `"overlap"` | `vmap_grad` (`B=4`) | `3.14` | `9.74` | `0.370` | `82.59` | `48.43` | `2316.3` | `4606.0` | `1843.0` |
| Source 2nd-order | `"block"` | `grad` | `2.66` | `4.80` | `0.105` | `15.28` | `65.43` | `76.6` | `142.0` | `61.3` |
| Source 2nd-order | `"block"` | `vmap_grad` (`B=4`) | `2.59` | `6.79` | `0.224` | `17.62` | `227.04` | `325.6` | `590.0` | `312.6` |
| Joint Sérsic 1st | `"slq"` | `grad` | `1.87` | `35.98` | `0.813` | `119.15` | `8.39` | `761.8` | `1278.0` | `743.3` |
| Joint Sérsic 1st | `"slq"` | `vmap_grad` (`B=4`) | `1.88` | `78.91` | `1.362` | `373.22` | `10.72` | `3123.3` | `4350.0` | `3104.6` |
| Joint Sérsic 1st | `"overlap"` | `grad` | `3.16` | `9.68` | `0.318` | `44.34` | `22.55` | `636.2` | `766.0` | `394.1` |
| Joint Sérsic 1st | `"overlap"` | `vmap_grad` (`B=4`) | `3.16` | `12.74` | `0.520` | `102.92` | `38.86` | `2319.9` | `4606.0` | `1846.5` |
| Joint Sérsic 1st | `"block"` | `grad` | `2.26` | `6.16` | `0.169` | `26.56` | `37.65` | `76.7` | `142.0` | `61.5` |
| Joint Sérsic 1st | `"block"` | `vmap_grad` (`B=4`) | `2.27` | `7.95` | `0.261` | `19.59` | `204.21` | `371.6` | `654.0` | `358.5` |

### `ChromaticOverlap` Workspace Audit (`80×80`)

In all six audited `"overlap"` programs (`single` and `vmap_grad` across `source_1st`, `source_2nd`, and `joint_sersic_1st`), lowered HLO, optimized XLA text, and live device arrays contained **zero** prohibited full-grid matrices (`(10000, 10000)`, `(4548, 4548)`, `(10000, 6400)`, `(4548, 6400)`, `(6400, 6400)`, and joint `6401` variants). Chromatic channel dimensions stayed bounded at `color_stride = 34` (`p^2 / n^2 = 0.1806`), with `compact_gemm` (`compact_k = 1792`) and largest optimized custom-call byte workspace `5.5 MiB` (`single`) and `32.0 MiB` (`vmap_grad`).

## Reproduce and Regression Verification

Run the zero-scratch qualification suite from the repository root in `tinylens_gpu` with exclusive GPU access:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CASKADE_BACKEND=jax

python benchmarks/qualify_fast_slq_chromatic_overlap.py --section all --output /tmp/fast_slq_chromatic_overlap_qual.json
```

Sections can also be invoked independently via `--section accuracy40`, `--section accuracy80`, or `--section perf80`.

### Core Regression & Hygiene Suite

All core and slow test suites ran sequentially in separate CUDA processes in `tinylens_gpu` after commit `b09ab89`:

| Command | Scope | Outcome |
| --- | --- | --- |
| `pytest tests/test_overlap_evidence.py tests/test_adapt_image.py tests/test_pixelized_operator.py tests/test_slq_evidence.py tests/test_evidence_floor.py tests/test_pixelized_inversion.py tests/test_repository_boundaries.py tests/test_boundary.py -m "not slow"` | 8-file core non-slow suite (Overlap, adaptive image, operator, SLQ, floor, inversion, boundary, repository boundaries) | `503 passed, 1 failed, 35 deselected in 1569.43s (0:26:09)` (100% pass across all 7 non-SLQ files; sole failure is pre-existing Float32 reduction jitter in `test_slq_operator_decoupled_vjp_preserves_scalar_batched_and_vmap_grad_parity[first-order]`: `7.410828` vs `7.410645`, `abs_diff = 1.831e-4` vs `1.741e-4` threshold on a cancelled `~7.4`-nat score) |
| `pytest tests/test_slq_evidence.py -k "test_slq_operator_decoupled_vjp_preserves_scalar_batched_and_vmap_grad_parity" -v` | Isolated SLQ scalar/batched/`vmap(grad)` parity check across all three regularization orders | `3 passed, 153 deselected in 175.23s (0:02:55)` |
| `pytest tests/test_operator_autodiff.py -m "not slow"` | Standalone non-slow operator autodiff suite (including all `ChromaticOverlap` AD checks) | `21 passed, 3 deselected in 204.54s (0:03:24)` |
| `pytest tests/test_overlap_evidence.py tests/test_operator_autodiff.py -m slow` | Slow Overlap + Hermite autodiff derivative checks | `3 passed, 58 deselected in 42.52s` |
| `pytest tests/test_slq_evidence.py -k "test_slq_recalibrated_defaults_float64_accuracy_and_gradients"` | Recalibrated Float64 SLQ accuracy & gradient checks (`zero-order`, `first-order`, `second-order`) | `3 passed, 153 deselected in 194.31s (0:03:14)` |
| `pytest -m "not slow" --ignore=tests/test_slq_evidence.py --ignore=tests/test_overlap_evidence.py --ignore=tests/test_evidence_floor.py --ignore=tests/test_adapt_image.py --ignore=tests/test_pixelized_operator.py --ignore=tests/test_operator_autodiff.py --ignore=tests/test_pixelized_inversion.py --ignore=tests/test_repository_boundaries.py --ignore=tests/test_boundary.py` | Remaining core library non-slow tests outside the 9-file set | `816 passed, 1 failed, 21 deselected in 695.31s (0:11:35)` (sole failure is pre-existing untouched `tests/test_schur_apg_solver.py::test_dirichlet_masked_gmg_cached_cross_and_kkt_cancellation_guard`: Float32 GPU GMG `M_inv` symmetry diff `1.199e-5` vs `1.114e-5` tolerance at `2/20736` entries `[120, 133]`/`[133, 120]`, reproduced identically in isolation in `8.55s` and with `NVIDIA_TF32_OVERRIDE=0` in `5.64s`; zero GMG or Schur-APG files modified in `3876e63..HEAD`) |
| `pytest tests/test_repository_boundaries.py` + `git grep` hygiene audit | Repository boundary test and reference checks across modified targets | `1 passed`; `0` `workspace/` or `B1938` matches across all modified files, and `0` `.scratch/` imports/refs in `TinyLensGpu/`, `tests/`, `benchmarks/qualify_fast_slq_chromatic_overlap.py`, and `docs/guides/guide.md` (this validation report links `.scratch/fast-slq-chromatic-overlap/spec.md` solely as a supporting record per `docs/agents/issue-tracker.md`) |
