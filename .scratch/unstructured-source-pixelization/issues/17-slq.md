# 17: Optimize a lens with matrix-free evidence

**What to build:** Expose a JIT-compatible scalar operator likelihood with differentiable prior and curvature SLQ log determinants, fixed probes, seed, count and depth.

**Blocked by:** [15 Run both first-order priors through PCG](15-operator-priors.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 28, 29, 30, 32

- [x] Compare scores, differences and gradients to exact dense results across probe budgets. Separate fixed-probe AD checks from approximation error. Share compatible probes.
- [x] Check repeated calls, compiled reuse and evidence-only failure with valid source retention. Exercise first-order mass and log-strength gradients.

## Comments

Claimed on `t3/implement-slq-pixelization-1` from integration `03f620b`.

Implementation `7ec79d7` adds paired SLQ to source-only PCG. Both terms
use the same signed Walsh rows, sampled without replacement per block
after padding the column count to a power of two. Only requested rows are
generated. The empirical probe covariance is identity for a complete block.
Each determinant adds its exact diagonal contribution to SLQ on the
equilibrated operator. Nonpositive quadrature estimates of eigenvalues
invalidate evidence. The provisional options are `slq_probe_count=16`,
`slq_lanczos_steps=24` (capped by node count) and `slq_seed=42`.
This small case cannot establish a release budget. Merge `b0f2203`
retains the ticket 13 guard on operator luminosity weighting.

The [public regressions](../../../tests/test_unstructured_slq.py) use
the ticket 15 masked ramp, varying noise, asymmetric PSF, nsub=2 and shear
(0.1, 0.05). Back-project a 3×4 lattice with spacing 0.55 and Gaussian
jitter σ=0.04 (NumPy seed 7). Use linear MLS, both bandwidth scales 3,
widths 16, chunks of 8, strength 25 and damping 0.001. The optimizer and dense comparisons
use FP64 and probe seed 9. The two gradients are with respect to
the first shear component and natural log strength.

For fixed probes, compile `jax.value_and_grad(make_likelihood(model))`
once and run that executable at the initial point, centered differences
with steps 1e−5 and 5e−6, a repeat and L-BFGS-B proposals. Both methods
passed 1e−4 relative gradient tolerance at four probes and six steps.
With bounds [−0.1, 0.3] and [2, 4], graph improved from −1.65035 to
−1.17276 at (0.08775, 2.01310) and MLS from −7.58492 to −2.15043 at
(0.22130, 2). Both optimizers reported convergence. MLS reached the
strength bound. These are improvements in approximate scores only.

Separately compare with dense Cholesky at the same parameters and for
a score difference after adding (0.015, −0.12). Absolute errors follow.

| Prior | Probes × depth | logdet R | logdet A | Score | Difference | Shear gradient | Strength gradient |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Graph | 4 × 6 | 6.142 | 0.982 | 3.562 | 0.0281 | 1.292 | 0.280 |
| Graph | 16 × 12 | 4.7e−11 | 1.1e−13 | 2.9e−11 | 6.0e−12 | 9.2e−11 | 5.2e−14 |
| MLS | 4 × 6 | 14.113 | 6.188 | 3.962 | 0.0393 | 9.810 | 0.324 |
| MLS | 16 × 12 | 3.1e−8 | 3.2e−11 | 1.6e−8 | 6.2e−10 | 6.9e−8 | 2.5e−11 |

The four-probe MLS shear derivative is +7.981 versus −1.829 for dense.
Correct differentiation of a fixed approximation can give a poor search
direction. The larger budget uses a complete probe block and full depth
on this problem. At strength 1e16 and seed 8, three shared probes with depth
five cancel to within 1e−8 when data precision is negligible. Zeroth order
checks partial-budget seed replay and full-budget score agreement.

At graph damping 1e−30 and seed 42 the prior constant mode is unresolved. The prior
log determinant is nonfinite and the curvature log determinant is 46.2477.
PCG converges and the source and image match reconstruction alone. The
likelihood returns −1e10 and rejects derivatives with NaNs.

Reproduce from the checkout without `workspace/` on RTX 3090 GPU 1.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -qs test_unstructured_slq.py --tb=short
pytest -qs test_slq_evidence.py -k 'constructor or negative_slq_seed or make_likelihood_defaults or probing_slq' --tb=short
JAX_PLATFORMS=cpu pytest -qs test_unstructured_slq.py -k 'unresolved or converge' --tb=short
```

The three runs at `b0f2203` passed 13 CUDA unstructured cases, 16 CUDA
square-grid and quadrature checks and three CPU cases. The table records
that CUDA run. The smallest errors vary with floating-point accumulation.

An additional FP32 smoke check on the same small fixture using the
default seed and budget gave graph score −5.2344 and gradient
(17.8645, −0.68755). The MLS solve missed the true residual tolerance
after 28 iterations (JIT residual 0.0354). Host diagnostics also reported
a nonfinite prior log determinant. The score was penalized and gradients
were NaN. Neither the FP32 graph gradient nor the MLS fit is qualified
by this check. Preserve this case for ticket 26. Reproduce in the same
environment from `tests/`.

```bash
python - <<'PY'
import jax
from tests.test_unstructured_slq import fit
with jax.experimental.disable_x64():
    for method in ("graph", "mls"):
        model = fit(method)
        theta = model.get_values()
        print(method, jax.jit(jax.value_and_grad(model))(theta))
        print(jax.jit(model.evaluate)(theta).solver_info)
        _, diag = model.evaluate_with_diagnostics(theta)
        print(diag.scaled_prior_logdet, diag.scaled_curvature_logdet)
PY
```

Merged ticket 16 in `9ed47fa`, preserving both PCG preconditioners.
Four focused CUDA tests passed after the merge, including both optimizer
runs, evidence-only failure and spatial blocks. The expanded block check
passed again with `5d73594`. Graph score and gradient agree to 1e−7
relative and 1e−8 absolute tolerance with Jacobi and size-five spatial
blocks at seed 42, four probes and depth six. The fit record retains
the block size. Run from `tests/` with the environment above.

```bash
pytest -qs test_unstructured_slq.py -k 'spatial_blocks or fixed_probe or unresolved' --tb=short
pytest -qs test_unstructured_slq.py -k spatial_blocks --tb=short
```

Final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `a018444`.
