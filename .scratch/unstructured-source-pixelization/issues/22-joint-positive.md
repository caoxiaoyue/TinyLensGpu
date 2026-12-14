# 22: Constrain source and foreground amplitudes

**What to build:** Complete dense joint NNLS and operator PNPG for source-only and joint fits with the same positivity and approximate evidence conventions.

**Blocked by:** [19 Constrain dense source coefficients](19-nnls.md), [21 Fit joint operator models with block-Schur coupling](21-operator-joint.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 14, 26, 27, 32

- [x] Compare feasibility, optimality and recovery between backends for mixed active and free components. Preserve both interpolation orders.
- [x] Verify implicit gradients where the active set is stable, report invalid gradients otherwise and document determinant limitations.

## Comments

Claimed on `t3/joint-positive-pixelization` at integration `2ca3e6e`.

Implementation `d52c2f5` enables joint and moving-grid dense NNLS and
reuses the matrix-free PNPG solver on the full physical system. Jacobi
or spatial source blocks and the joint block-Schur preconditioner
supply the warm start and masked adjoint. PNPG uses diagonal equilibration
for its projected steps. Dense refinement differentiates the free normal
equations. Both solvers flag unstable active sets and retain a valid
primal fit at a transition. A positive forward gradient flag cannot
guarantee that the subsequent adjoint converges.

[Public tests](../../../tests/test_unstructured_joint_positive.py) extend
the [independent masked SIS design](../../../tests/test_unstructured_joint.py)
from issue 20 to linear MLS. Use radius 0.42, five anchors, strength 2.5,
foreground precision 0.37, asymmetric PSF and nsub=2. Generate pixels
from coefficients (1, −0.5, 0.3, −0.2, 0.7) and optionally lens amplitudes
(0.2, −0.15). Fit both MLS orders, moving anchors and frozen nodes with
areas, with and without both Gaussian columns. Compare with SciPy NNLS
on the whitened design augmented by the prior square root. Test primal
and dual feasibility, complementarity, coefficients, objective and image.
Both diagnostic records label the score `unconstrained_curvature`.
It uses all variables in both determinants, including binding variables.
It omits the normalization for a truncated Gaussian. Only order zero
preserves nonnegative brightness between nodes.

For linear MLS, JIT reverse-mode derivatives of the amplitudes and
likelihood use the moving grid and three-node spatial blocks for PNPG.
Check both parameters against independent centered differences at 1e−5
and 5e−6 with relative tolerance 1e−4 and absolute tolerance 1e−7.
The joint score was −3.65316189 with Einstein radius and log-strength
derivatives (−11.83816374, 1.39331210) on both backends. A constructed
zero dual margin at the second Gaussian exposed a finite dense amplitude
derivative despite invalid diagnostics. Both amplitude and score derivatives
now return NaNs there. Separate budget checks distinguish failed primary,
Schur and adjoint solves.

An additional FP64 check reuses issue 21's moving shear scene, linear MLS,
12 anchors, strength 25, damping 0.001, rho 1.2, reflected ramp and seed 9.
With 16 probes and full depth, graph NNLS and PNPG gave −8.60943706
and gradient (28.28745395, −1.09607674). For the MLS prior, 1,000 PNPG
steps missed tolerance (metric 0.06452) and returned −1e10 and NaN
gradients. At 20,000 steps the metric was 2.30e−11 and the score was
−16.13395345 versus dense −16.13395342. The respective gradients were
(−1.13699082, −3.80446927) and (−1.13699061, −3.80446927). This small
case does not qualify iteration budgets, FP32 or partial SLQ budgets.
The precision and gradient-direction limitations of issues 17, 18 and
21 still apply.

Reproduce from the prepared checkout without `workspace/` on RTX 3090 GPU 1.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
ruff check tests/test_unstructured_joint_positive.py
cd tests
pytest -qs test_unstructured_joint_positive.py -k 'mixed_constraints or pnpg_failure' --tb=short
pytest -qs test_unstructured_joint_positive.py -k 'adjoint or weak_foreground or stable_derivatives' --tb=short
pytest -qs test_unstructured_joint.py test_unstructured_nnls.py test_unstructured_operator_joint.py -k 'not likelihood_differences and not invalid_prior and not luminosity' --tb=short
pytest -qs test_solver_autodiff.py test_operator_joint_positive.py -k pnpg --tb=short
python - <<'PY'
import jax
from tests.test_unstructured_operator_joint import joint_shear_fit, DATA
with jax.experimental.enable_x64():
    for method in ("graph", "mls"):
        for budget in ([None, 1000] if method == "graph" else [None, 1000, 20000]):
            options = dict(dense=True, solver_type="nnls") if budget is None else dict(
                solver_type="pnpg", slq_seed=9, pnpg_rtol=1e-9, pnpg_max_iter=budget)
            model = joint_shear_fit(method, rho=1.2, adapt_image=DATA[::-1], **options)
            theta = model.get_values()
            print(method, budget, jax.jit(model.evaluate)(theta).solver_info)
            print(jax.jit(jax.value_and_grad(model))(theta))
PY
```

All 65 selected CUDA tests passed. The 17 mixed and failure cases passed
together. The seven gradient cases ran in two groups, five joint checks
and the two source-only checks added in `fd3dd1b`. Both source-only
gradients were (−6.01680646, 1.51599972). The previous unstructured
and square-grid/solver regressions passed 20 and 21 checks respectively.
Ruff passed on the new module. After the tests, merge `04d66cf` incorporated
issue 25 from integration `91ffac6` without changing library or core test
files. The final
`git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `91ffac6`.
