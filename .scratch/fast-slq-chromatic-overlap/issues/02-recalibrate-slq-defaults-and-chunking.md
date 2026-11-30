# 02: Recalibrate SLQ default probe budgets and vectorized chunking

**What to build:** A modeler or sampler running default `evidence_logdet="slq"` benefits from newly calibrated first- and second-order probe/step defaults and safe automatic `make_likelihood` batch chunking that maximizes GPU throughput without triggering second-order row-paired cyclic-reduction register spilling.

**Blocked by:** [01 — Decouple SLQ forward probe parallelism from checkpointed VJP](01-decouple-slq-forward-vjp.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

- [x] Default probe stride and Krylov step budgets for first- and second-order regularization are recalibrated (targeting `P3(9, k=12)` / `P4(16, k=12)` for first-order and `P3(9, k=8)` for second-order after verification) with explicit constructor arguments continuing to override defaults.
- [x] Automatic likelihood batch chunk selection for `"slq"` reflects full-parallel forward probing while explicitly guarding against the second-order row-paired cyclic-reduction GPU register-spilling cliff, and explicit `vectorized_chunk_size` overrides remain honored.
- [x] Batched `make_likelihood` evaluations match scalar evaluations across identical proposals, including batch sizes not divisible by the chunk width.
- [x] Float64 accuracy, analytical gradient checks, and default/chunk regression assertions align with the newly qualified `"slq"` defaults across zero-, first-, and second-order regularization.

## Comments

- Claimed on integration/fast-slq-chromatic-overlap (assigned to implementer 02 worktree).
- Resolved on `integration/fast-slq-chromatic-overlap`: implementation commit `f6f7c2dd204d5092273188ae89ff827c3c802d2a` (`f6f7c2d`), final branch commit `55bbbb22dedf66c4ba09ae9bbaeae2342b54ebb6` on `t3/recalibrate-slq-defaults`, merged via `--no-ff` commit `916629f708cca7c70915551076ec46adfa45373f`.
- Recalibrated defaults: `first-order -> (3, 12)` (`P3(9, k=12)`), `chunk=4`; `second-order -> (3, 8)` (`P3(9, k=8)`), `chunk=2` (strictly `< 4` to guard against the row-paired cyclic-reduction GPU register-spilling cliff); `zero-order -> (4, 12)` (`P4(16, k=12)`), `_zero_order_slq_chunk_size` (`4` at default `(4, 12)`); preserves `DEFAULT_OVERLAP_CHUNK_SIZE = 8` from Ticket 04.
- RTX 5080 (16 GB VRAM) benchmark summary (`tinylens_gpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`):
  - Probe/step budget calibration: `first-order` `P3(9, k=12)` beat `P4(16, k=12)` on `80×80` rel RMSE (`1.507` / `3.098` vs `5.469` / `5.671` for 1st / WidePSF), `n=14` Float64 max err vs dense (`0.1102` vs `0.4213`, tol `1.5`), `n=11` Float64 AD vs FD (`max_rel = 1.682e-08`), throughput (`141.4 prop/s` vs `117.4 prop/s` at `chunk=4`), and compiled memory (`415.5 MiB` vs `637.1 MiB`). `second-order` `P3(9, k=8)` achieved `40×40` rel RMSE `0.236` (`2nd`) / `0.595` (`2nd_AdaptRho3`), `80×80` rel RMSE `0.828`, `n=14` Float64 max err vs dense `0.4509`, `n=11` Float64 AD vs FD `max_rel = 8.527e-08`, and passed `128×128` prior-dominated Float32/Float64 (`max_diff = 0.00621 <= 0.05` for `factor <= 1e4`, `0.05423 <= 0.15` at `1e7`, jump `0.00611 < 1e-2`), weak-data adaptive Float32(BQR)/Float64(CR) (`diff = 0.069` at `n=80, rho=5.5`; `0.013` at `n=128, rho=3.0`), and scale invariance (`max_vs_f64 = 0.00000 < 1e-3`). `zero-order` `P4(16, k=12)` remained unchanged (`n=14` Float64 max err vs dense `0.1495`).
  - Vectorized chunking calibration (Float32): `first-order` `P3(9, k=12)` peaked at `chunk=4` (`80×80` source-only `141.4/s`, `415.5 MiB`; `80×80` joint Sersic `107.0/s`, `417.4 MiB`; `128×128` source-only `113.5/s`, `541.8 MiB`, avoiding `c=8` `42.6/s` cliff). `second-order` `P3(9, k=8)` at `chunk=2` gained `29%–80%` over `chunk=1` (`80×80` moving-mass `136.9/s` vs `103.3/s`, fixed-mass `167.5/s` vs `106.1/s`, joint Sersic `98.3/s` vs `54.6/s` at `228.4 MiB`; `128×128` pure-CR moving `87.5/s` vs `64.6/s`, joint Sersic `64.7/s` vs `50.2/s` at `379.3 MiB`) while staying strictly below `>= 4` (avoiding `80×80` joint Sersic `c=8` cliff at `35.8/s`, `913.1 MiB`). `zero-order` `P4(16, k=12)` keeps `_zero_order_slq_chunk_size` (`chunk=4`: `20.3/s`, `746.4 MiB` on `80×80`; `14.1/s`, `988.4 MiB` on `128×128`).
- Verified on `integration/fast-slq-chromatic-overlap` (`916629f708cca7c70915551076ec46adfa45373f`) in `tinylens_gpu` with `XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`:
  - Defaults check (`DEFAULT_OVERLAP_CHUNK_SIZE == 8`, `_DEFAULT_SLQ_BUDGETS == {'zero-order': (4, 12), 'first-order': (3, 12), 'second-order': (3, 8)}`, chunk sizes `overlap=8`, `first-order=4`, `second-order=2`, `zero-order=4` at `(4, 12)`): passed.
  - `pytest tests/test_slq_evidence.py -m "not slow"` -> `127 passed, 29 deselected in 677.70s (0:11:17)` (0 failures).
  - `CASKADE_BACKEND=jax pytest tests/test_evidence_floor.py -m "not slow"` -> `15 passed, 3 deselected in 47.63s` (0 failures).
  - `pytest tests/test_overlap_evidence.py -k "chunk or batch"` -> `7 passed, 30 deselected in 167.02s (0:02:47)` (0 failures).
