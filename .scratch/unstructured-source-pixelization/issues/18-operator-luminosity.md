# 18: Fit luminosity-weighted operator models

**What to build:** Reproduce both dense luminosity priors through sparse inference while independently selecting anchor weights.

**Blocked by:** [13 Control sampling and luminosity priors independently](13-luminosity.md), [17 Optimize a lens with matrix-free evidence](17-slq.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 21, 22, 23, 29

- [x] Compare coefficients, image, prior normalization, evidence differences and rho gradients under both weighting modes and both candidate discretizations.
- [x] Exercise distinct references, projection resolutions and zero rho. Confirm no dense prior allocation.

## Comments

Claimed on `t3/operator-luminosity-issue` from integration `33cc6f6b`.

Implementation `7180414` projects the regularization reference through
the same fitted rays as dense inversion. Node weighting scales both
axes of the prior. Derivative weighting uses ticket 13's sparse graph
or MLS rows and local damping. PCG and its spatial blocks operate on
physical brightness. The two SLQ diagnostics each subtract twice the
sum of log amplitude factors for comparison in dense solve coordinates.
The evidence uses the physical determinant difference.

[Public regressions](../../../tests/test_unstructured_operator_luminosity.py)
reuse the [ticket 13 ramp](../../../tests/test_unstructured_luminosity.py)
with nine nodes, seed 41, zero shear, strength 2.5 and asinh envelope.
Brightness placement uses the ramp, regularization its vertical reflection.
Native projection checks the coefficients and image against Cholesky
(absolute tolerance 1e−7), both scaled determinants and evidence (1e−6),
and the physical and scaled curvature actions and diagonals. Uniform
placement with the original ramp checks block size four against Jacobi
at zero rho, dense evidence at rho 1.2 and rejection of negative rho.
This includes zeroth order and both first-order candidates.

For a separate 4×4 bilinear projection, compare the compiled FP64
likelihood at rho 1.2 and its change to 1.4. With seed 9, each fixed
budget passes centered differences at 1e−5 and 5e−6 with relative
tolerance 1e−4 and absolute tolerance 1e−7. Absolute errors against
Cholesky for four probes and depth six follow.

| Prior | Weighting | Score | Score change | Rho derivative |
| --- | --- | ---: | ---: | ---: |
| Graph | Node | 2.495 | 0.0442 | 0.224 |
| Graph | Derivative | 2.252 | 0.0802 | 0.407 |
| MLS | Node | 3.269 | 0.0183 | 0.138 |
| MLS | Derivative | 3.122 | 0.0485 | 0.228 |

At 16 probes and depth nine, the complete probe block and full depth
reduce these errors below 2.3e−11, 3e−12 and 3e−13 respectively on
this small fixture. Fixed-probe differentiation alone cannot establish
accuracy against the exact likelihood.

The large FP64 storage check uses a 100×100 ramp, unit noise and pixel
scale, delta PSF, 10,000 lattice anchors, shear (0.01, 0), strength 0.1,
widths 32, chunks of 128, two probes and depth four. The compiled
likelihood and rho gradient have no 10,000×10,000 tensor in lowered IR.
Temporary storage was 42,380,800 bytes for node-weighted graph and
128,178,688 bytes for derivative-weighted MLS. One dense FP64 prior
would require 800,000,000 bytes. This checks storage only.

Reproduce from the checkout without `workspace/` on RTX 3090 GPU 0.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -qs test_unstructured_operator_luminosity.py -k weighted_fit --tb=short
pytest -qs test_unstructured_operator_luminosity.py -k fixed_probe --tb=short
pytest -qs test_unstructured_operator_luminosity.py -k large --tb=short
pytest -qs test_unstructured_operator_luminosity.py -k zero_rho --tb=short
pytest -qs --tb=short test_unstructured_slq.py -k 'spatial_blocks or unresolved or rejects_invalid or seed_replays'
python - <<'PY'
import jax
from tests.test_unstructured_operator_luminosity import weighted
with jax.experimental.disable_x64():
    for method in ("graph", "mls"):
        for mode in ("node", "derivative"):
            model = weighted(method, mode, projection=4, slq_seed=9,
                             slq_probe_count=16, slq_lanczos_steps=9)
            print(method, mode, jax.jit(jax.value_and_grad(model))(model.get_values()))
PY
```

The FP32 smoke run produced finite rho derivatives of −6.12879,
−0.81458, −4.45473 and −0.31880 in loop order. The corresponding
FP64 dense values were −6.12877, −0.87821, −4.45187 and −0.31527.
Graph derivative weighting differs by about 7.2%. These automatic
placement runs do not qualify precision or supersede the ticket 17
MLS failure on a different scene. Retain both for ticket 26.

The five CUDA pytest runs passed 4, 4, 2, 3 and 9 cases respectively.
The new test module also passed Ruff. Final
`git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `33cc6f6b`. Ticket 21 remains separate.
