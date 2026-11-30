# FastSLQ and ChromaticOverlap GPU Qualification

Same-host CUDA qualification of the integrated operator evidence paths (`"slq"`, `"overlap"`, and `"block"` baseline) in [`PixelizedImageProbModelOperator`](../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py) and [`make_likelihood`](../../TinyLensGpu/Inference/build_likelihood.py). All measurements were generated directly from maintained `TinyLensGpu` modules using [`benchmarks/qualify_fast_slq_chromatic_overlap.py`](../../benchmarks/qualify_fast_slq_chromatic_overlap.py) with zero external-directory or local-scratch dependencies.

## Qualification Summary

- **Accuracy vs. exact dense Cholesky:** On `80×80`, `"slq"` (`P3(9, k=12)` 1st-order, `P3(9, k=8)` 2nd-order) reduces relative evidence RMSE from `372.03` to `1.506` nats (source 1st-order), `16.83` to `0.799` nats (source 2nd-order), `135.20` to `3.098` nats (wide PSF `0.15"`), and `372.19` to `1.507` nats (joint Sérsic 1st-order). `"overlap"` (`ChromaticOverlap`, `tile=10`) achieves `4.824` nats (source 1st-order), `8.509` nats (source 2nd-order), `2.682` nats (wide PSF `0.15"`), and `4.828` nats (joint Sérsic 1st-order). On `40×40` parameter scans, both `"slq"` and `"overlap"` recover exact dense optima (`Δ ln λ* = 0.00`, `Δγ* = 0.00`, `Δθ_E* = 0.00`), whereas `"block"` shifts `ln λ*` by `+0.25` and `γ*` by `-0.01`.
- **Single-point & batched throughput (`80×80`):** At qualified defaults (`slq` `1st chunk=4`, `2nd chunk=2`; `overlap` `chunk=8`), single-point latency is `10.18–16.86 ms` (`59.31–98.22 prop/s`) for `"slq"` and `6.59–14.73 ms` (`67.89–151.77 prop/s`) for `"overlap"`. Batched `make_likelihood(..., vectorized=True)` (`B=48`) reaches `144.24 prop/s` (1st-order), `138.20 prop/s` (2nd-order), and `108.19 prop/s` (joint Sérsic) for `"slq"`, and `160.75 prop/s` (1st-order), `136.16 prop/s` (2nd-order), and `106.46 prop/s` (joint Sérsic) for `"overlap"`, with exact remainder-11 parity.
- **Peak GPU VRAM & bounded workspaces:** All forward, batched, `grad`, and `vmap(grad)` (`B=4`) runs fit comfortably within 16 GiB VRAM (`144–146 MiB` live / `254 MiB` pool single forward and `2.77–3.17 GiB` live / `4.35 GiB` pool `vmap(grad)` for `"slq"`; `380–392 MiB` live / `510–542 MiB` pool single forward and `2.32 GiB` live / `4.61 GiB` pool `vmap(grad)` for `"overlap"`), with zero prohibited full-grid tensors and `p^2 / n^2 = 0.1806` chromatic channel width in `"overlap"` HLO audits.

## Provenance and Configuration

| Field | Value |
| --- | --- |
| Library revision | `693bd928fb2cdf276c0b2c40c6d2518103dd736b` |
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

Each `(case, method, phase)` measurement executed in an isolated fresh CUDA subprocess with `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `JAX_ENABLE_COMPILATION_CACHE=false`, following an idle-GPU check. After compilation and first execution, each phase ran 3 synchronized warmup calls before timing 5 synchronized repeats (reporting median and min). Batched `make_likelihood(..., vectorized=True)` evaluated `48` distinct moving-geometry proposals at each method's automatic chunk size and verified scalar parity on an additional 11-proposal remainder batch. Reverse-mode `vmap(jax.value_and_grad)` evaluated `B = 4` proposals.

### Forward Single-Point Evaluation

| Case (`80×80`) | Method | Prep (s) | Compile (s) | First Exec (s) | Warm Median (ms) | Warm Min (ms) | Throughput (`prop/s`) | JAX Live Peak (MiB) | Device Pool Peak (MiB) | Compiled Temp (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `1.89` | `9.44` | `0.193` | `10.18` | `9.76` | `98.22` | `144.3` | `254.0` | `90.9` |
| Source 1st-order | `"overlap"` | `3.13` | `3.24` | `0.120` | `6.59` | `6.54` | `151.77` | `380.2` | `510.0` | `189.2` |
| Source 1st-order | `"block"` | `2.26` | `2.25` | `0.061` | `4.60` | `4.55` | `217.61` | `76.6` | `142.0` | `47.0` |
| Source 2nd-order | `"slq"` | `1.88` | `6.76` | `0.206` | `10.19` | `9.91` | `98.14` | `145.4` | `254.0` | `101.5` |
| Source 2nd-order | `"overlap"` | `3.18` | `3.78` | `0.165` | `8.25` | `8.20` | `121.23` | `391.8` | `542.0` | `189.2` |
| Source 2nd-order | `"block"` | `2.61` | `2.68` | `0.065` | `5.73` | `5.72` | `174.47` | `76.6` | `142.0` | `47.0` |
| Joint Sérsic 1st | `"slq"` | `1.90` | `11.66` | `0.233` | `16.86` | `16.50` | `59.31` | `146.4` | `254.0` | `91.0` |
| Joint Sérsic 1st | `"overlap"` | `3.14` | `4.81` | `0.195` | `14.73` | `14.42` | `67.89` | `380.2` | `510.0` | `162.5` |
| Joint Sérsic 1st | `"block"` | `2.23` | `3.42` | `0.102` | `8.33` | `8.28` | `119.99` | `76.7` | `142.0` | `47.1` |

### Batched `make_likelihood(..., vectorized=True)` (`B = 48` + 11-Proposal Remainder Parity)

| Case (`80×80`) | Method | Eff. Chunk | Prep (s) | Compile (s) | First Exec (s) | Warm Batch (ms) | Throughput (`prop/s`) | JAX Live Peak (MiB) | Device Pool Peak (MiB) | Compiled Temp (MiB) | Remainder-11 Max Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `4` | `1.89` | `14.80` | `0.694` | `332.78` | `144.24` | `530.7` | `638.0` | `415.5` | `3.91e-03` |
| Source 1st-order | `"overlap"` | `8` | `3.20` | `4.58` | `0.438` | `298.59` | `160.75` | `2355.3` | `3070.0` | `1416.4` | `7.32e-04` |
| Source 1st-order | `"block"` | `None` | `2.28` | `3.26` | `0.452` | `103.28` | `464.76` | `2599.8` | `4238.0` | `2583.0` | `0.00e+00` |
| Source 2nd-order | `"slq"` | `2` | `1.90` | `12.61` | `0.654` | `347.34` | `138.20` | `274.2` | `382.0` | `228.1` | `5.18e-02` |
| Source 2nd-order | `"overlap"` | `8` | `3.16` | `5.32` | `0.493` | `352.53` | `136.16` | `2726.5` | `5246.0` | `1787.6` | `9.77e-04` |
| Source 2nd-order | `"block"` | `None` | `2.72` | `4.36` | `0.631` | `123.14` | `389.80` | `2604.6` | `4238.0` | `2587.8` | `7.81e-03` |
| Joint Sérsic 1st | `"slq"` | `4` | `1.93` | `18.41` | `0.961` | `443.65` | `108.19` | `530.7` | `638.0` | `417.4` | `1.56e-02` |
| Joint Sérsic 1st | `"overlap"` | `8` | `3.24` | `6.99` | `0.642` | `450.87` | `106.46` | `2187.5` | `3070.0` | `1248.6` | `1.37e-02` |
| Joint Sérsic 1st | `"block"` | `None` | `2.28` | `4.89` | `0.337` | `85.88` | `558.91` | `2728.0` | `4238.0` | `2710.7` | `1.17e-02` |

### Reverse-Mode `jax.value_and_grad` and `vmap(jax.value_and_grad)` (`B = 4`)

All scalar and batched gradients across all three methods and all three cases were finite (`grad_norm` ~`1,189.93–1,304.55` for source 1st, `2,437.77–2,443.47` for source 2nd, `19,602.38–19,605.13` for joint Sérsic), with Float32 `vmap(grad)` vs scalar `grad` max component differences at `1.22e-3 – 3.27e-2` (source-only) and `1.09–1.11` (`~5.6e-5` relative on joint Sérsic).

| Case (`80×80`) | Method | Phase | Prep (s) | Compile (s) | First Exec (s) | Warm Median (ms) | Throughput (`prop/s`) | JAX Live Peak (MiB) | Device Pool Peak (MiB) | Compiled Temp (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 1st-order | `"slq"` | `grad` | `1.90` | `31.17` | `0.741` | `97.77` | `10.23` | `757.0` | `1278.0` | `740.7` |
| Source 1st-order | `"slq"` | `vmap_grad` (`B=4`) | `1.87` | `68.59` | `1.217` | `352.40` | `11.35` | `3165.6` | `4350.0` | `3146.9` |
| Source 1st-order | `"overlap"` | `grad` | `3.25` | `6.35` | `0.147` | `28.33` | `35.29` | `636.2` | `766.0` | `389.2` |
| Source 1st-order | `"overlap"` | `vmap_grad` (`B=4`) | `3.14` | `7.93` | `0.249` | `80.83` | `49.49` | `2316.1` | `4606.0` | `1842.7` |
| Source 1st-order | `"block"` | `grad` | `2.29` | `4.12` | `0.099` | `14.64` | `68.32` | `76.6` | `142.0` | `61.3` |
| Source 1st-order | `"block"` | `vmap_grad` (`B=4`) | `2.27` | `5.39` | `0.185` | `20.09` | `199.14` | `352.0` | `590.0` | `339.1` |
| Source 2nd-order | `"slq"` | `grad` | `1.90` | `26.92` | `0.599` | `73.06` | `13.69` | `717.6` | `1278.0` | `700.2` |
| Source 2nd-order | `"slq"` | `vmap_grad` (`B=4`) | `1.87` | `60.76` | `1.122` | `253.07` | `15.81` | `2767.7` | `4350.0` | `2748.1` |
| Source 2nd-order | `"overlap"` | `grad` | `3.14` | `7.20` | `0.300` | `24.78` | `40.35` | `636.2` | `766.0` | `389.2` |
| Source 2nd-order | `"overlap"` | `vmap_grad` (`B=4`) | `3.19` | `9.53` | `0.367` | `82.08` | `48.73` | `2316.4` | `4606.0` | `1843.0` |
| Source 2nd-order | `"block"` | `grad` | `2.63` | `4.90` | `0.111` | `15.17` | `65.93` | `76.6` | `142.0` | `61.3` |
| Source 2nd-order | `"block"` | `vmap_grad` (`B=4`) | `2.60` | `6.66` | `0.197` | `19.49` | `205.27` | `325.4` | `590.0` | `312.6` |
| Joint Sérsic 1st | `"slq"` | `grad` | `1.94` | `36.10` | `0.791` | `119.08` | `8.40` | `761.8` | `1278.0` | `743.3` |
| Joint Sérsic 1st | `"slq"` | `vmap_grad` (`B=4`) | `1.90` | `77.98` | `1.405` | `373.93` | `10.70` | `3123.3` | `4350.0` | `3104.6` |
| Joint Sérsic 1st | `"overlap"` | `grad` | `3.09` | `9.36` | `0.310` | `46.04` | `21.72` | `636.2` | `766.0` | `394.1` |
| Joint Sérsic 1st | `"overlap"` | `vmap_grad` (`B=4`) | `3.12` | `12.14` | `0.447` | `103.82` | `38.53` | `2319.9` | `4606.0` | `1846.5` |
| Joint Sérsic 1st | `"block"` | `grad` | `2.25` | `6.00` | `0.154` | `23.77` | `42.08` | `76.7` | `142.0` | `61.5` |
| Joint Sérsic 1st | `"block"` | `vmap_grad` (`B=4`) | `2.26` | `7.93` | `0.264` | `18.54` | `215.76` | `371.6` | `654.0` | `358.5` |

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

All affected core test suites ran in separate CUDA processes in `tinylens_gpu` after qualification:

| Command | Scope | Outcome |
| --- | --- | --- |
| `pytest tests/test_slq_evidence.py tests/test_overlap_evidence.py tests/test_evidence_floor.py tests/test_adapt_image.py tests/test_pixelized_operator.py tests/test_operator_autodiff.py tests/test_pixelized_inversion.py tests/test_repository_boundaries.py tests/test_boundary.py -m "not slow"` | All affected core evidence, operator, autodiff, inversion, and boundary suites | `524 passed, 1 failed, 38 deselected in 1723.06s (0:28:43)` (all SLQ, Overlap, floor, adaptive, operator, inversion, boundary, and 20/21 autodiff tests passed; sole failure is pre-existing Float32 `pnpg` + `"block"` FD jitter in `test_operator_reconstruction_and_evidence_jacobian[True-True-pnpg]`) |
| `pytest tests/test_operator_autodiff.py -k "test_operator_reconstruction_and_evidence_jacobian" -v` | Isolated Jacobian check across `pcg`/`pnpg`, source-only/joint, uniform/adaptive | `8 passed, 16 deselected in 54.34s` |
| `pytest tests/test_operator_autodiff.py -m "not slow"` | Standalone operator autodiff suite (including all ChromaticOverlap AD checks) | `20 passed, 1 failed, 3 deselected in 204.24s` (same Float32 `pnpg` + `"block"` `step=1e-3` FD jitter: `actual[0,2]=1.122989` vs `expected[0,2]=1.007557`; Float64 control gives `actual=1.123025`, `expected=1.123025`, `diff=0.000000`; 6 Float32 trials give `actual=1.123000–1.123025` vs FD `1.017–1.089`) |
| `pytest tests/test_repository_boundaries.py tests/test_boundary.py` | Explicit repository boundary and numerical edge-case checks | `20 passed in 7.30s` |
| Hygiene audit (`git grep` across `TinyLensGpu/`, `tests/`, `benchmarks/qualify_fast_slq_chromatic_overlap.py`, and this validation doc) | Check for prohibited scratch, ignored-workspace, or out-of-scope target references | `0` matches (`TinyLensGpu/`, `tests/` scratch refs, `benchmarks/qualify_fast_slq_chromatic_overlap.py`, and this doc all clean) |
