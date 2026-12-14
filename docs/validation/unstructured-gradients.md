# Unstructured likelihood gradients on small CUDA inversions

[Issue 26](../../.scratch/unstructured-source-pixelization/issues/26-gradients.md) · [Raw evaluations](../../.scratch/unstructured-source-pixelization/experiments/gradients.jsonl) · [Component errors](../../.scratch/unstructured-source-pixelization/experiments/gradient_errors.txt)

**All 36 conditioned comparisons passed.** Maximum relative FP64
component error was 1.79e−8, maximum relative norm error 3.10e−9
and maximum step drift 7.72e−9 (upper bounds rounded upward).
The largest FP32 median was 0.459% and minimum cosine 0.9999895.
The unfiltered suite fails. In particular the provisional damping
0.001 does not qualify for general FP32 operator use. Of 28 stress
comparisons, eight passed both precisions, ten missed FP32 accuracy
and ten returned invalid FP32 gradients. The latter include one
FP64 solver failure and one FP64 step-test failure. Each precision
pair counts once, including repeats and different probe budgets.

## Scope

Run on RTX 3090 GPU 1 with JAX and jaxlib 0.7.1, NumPy 1.26.4,
integration 0285ca5 and the measurement code in 4c1662d. No production
defaults changed. The conditioned suite covers both first-order priors
with damping 0.1 and regularization bandwidth scale 8 plus the zeroth-order
SIS controls. These settings are an experimental response to earlier failures.
They change the scientific prior. Retain FP64 for weakly damped fits and
verify solver convergence and SLQ budgets separately. This experiment
cannot qualify large grids, choose a physical prior or establish mass recovery.

## Measurements

[Generator](../../.scratch/unstructured-source-pixelization/experiments/gradients.py)
uses the scalar log evidence from public evaluate(), the same output as
the callable likelihood. A single compiled reverse-mode executable per
precision and configuration also returns coefficients, solver status and
nodes. It supplies the scores at all finite-difference points. Each operator
precision uses the same signed Walsh probes. Full uses seed 9, 16 probes,
12 steps capped by node count. Default uses seed 42, 16 probes and 24
steps capped likewise. Low uses seed 9, four probes and six steps.
PCG uses the library precision defaults. PNPG uses relative tolerance
1e−9 in FP64 and 1e−5 in FP32. Positive fits use unconstrained curvature
for both determinants. Zero indices in source then foreground order
describe the active set only for successful constrained solves.

[Audit](../../.scratch/unstructured-source-pixelization/experiments/gradient_report.py)
uses central differences at 4e−5, 2e−5, 1e−5 and 5e−6. For the 20,000-step
positive MLS replay, the initial four-step run is named repeat. Full
adds 3.2e−4, 1.6e−4 and 8e−5 before those four because cancellation
affected the smallest steps. The FD index identifies the first step
of the adjacent pair with smallest maximum relative component change,
using differences alone. Both estimates must agree with AD to below
1e−4 per informative component and in relative vector norm. Their
relative drift must also be below 1e−4. No invalid stencil or change
of active set is accepted. For the stationary radius use absolute
error below 1e−7 in FP64 and report FP32 absolute error separately.

Compare each FP32 vector to its own FP64 backend at identical inputs
up to casting. Require median absolute relative component difference
below 0.01 and cosine above 0.999 on the informative components
(|FP64 derivative| > 1e−7). The report gives relative norm error as
well. Missing derivatives are null. No finite-difference test of an
invalid solve is meaningful. The separate vs dense64 lines show signed
score error, error in a score change, signed component errors, relative
vector error and cosine. The proposal adds (0.015, −0.12) for two
parameters, 0.2 for rho and 0.001 per parameter otherwise. This larger
proposal is independent of the local gradient check. FP32 shifted
penalties are flagged. The dense comparison includes iterative solve
error as well as SLQ error.

## Inputs and interpretation

- EPL uses all ten dynamic parameters in order of Einstein radius,
  slope, e1, e2, center x and y, shear 1 and 2, natural log strength
  and luminosity rho. The 4×4 ramp, varying noise, excluded pixel,
  asymmetric PSF, nsub 2 and 12 jittered image anchors follow issue 17.
  Use bandwidth 5, linear interpolation, derivative weighting, native
  projection of the vertically reversed ramp and strength 2.5.
  Weak uses damping 0.001 with the same bandwidths.
- Boundary uses the five-anchor joint SIS of issue 20 with order-zero
  interpolation. At radius 0.25 the third anchor projects across x=0,
  a bin edge at any positive search scale. The first and third nodes
  are separated by |1−2b| at radius b. Approach from both sides through
  gaps 0.002, 0.00002 and zero. At 0.85090322963 an independent
  all-node KDE and adaptive radius calculation places the third node
  at the support edge of subray (0.7, 0.3). Every central stencil
  there straddles the edge. The stationary control replays the dense
  FP64 radius root near 0.23844242239. Positive uses the independent
  mixed-sign design of issue 22 with linear interpolation, two foreground
  Gaussians, three-node PNPG blocks and binding indices 1, 2, 3 and 6.
- Source and joint use the moving shear fixtures from 17 and 21.
  Dynamic parameters are shear 1 and log strength. Joint adds two
  Gaussian columns and uses blocks of five. Positive graph and MLS
  use the luminosity-weighted joint fits of 22, fixed rho 1.2, Jacobi,
  and binding index 13 in the successful reference fits. Use 1,000
  PNPG steps for graph and short MLS, 20,000 for full MLS and both
  wide runs. Wide changes regularization scale from 3 to 8 and damping
  from 0.001 to 0.1. This also changes KDE areas and interpolation radii.
- Rho reproduces issue 18's graph derivative weighting, brightness
  placement seed 41, reflected reference and 4×4 projection at zero
  shear. Rhoweak and rhostable replay the same explicit FP64 anchors
  across dtypes with widths and chunk size 16. Only damping differs
  between these two. The nine-node full budget caps depth at nine.

## Findings

For the ten-component EPL likelihood, FP32 relative medians and direction
cosines against the corresponding FP64 gradients were as follows.

| Prior | Damping | Dense median | Operator median | Operator cosine |
| --- | ---: | ---: | ---: | ---: |
| Graph | 0.1 | 0.000043% | 0.051% | 0.9999993 |
| MLS | 0.1 | 0.000312% | 0.072% | 0.9999985 |
| Graph | 0.001 | 0.00847% | 3.94% | 0.9928568 |
| MLS | 0.001 | 0.00486% | 9.77% | 0.9951512 |

Even the passing graph operator run had 3.32% error on center x.
A separate recompile gave median 0.0813%, cosine 0.9999989 and
3.14% error on center x. Small components deserve individual checks.
The stationary SIS radius derivative had FP32 absolute errors 1.91e−6
dense and 2.15e−6 operator. The strength derivative remained informative.

### Fixed-probe AD and determinant bias

The low-budget FP64 MLS source and joint gradients pass their own
step tests with maximum component errors below 2e−7. Both reverse the
shear direction compared with Cholesky. Source gives +7.98124 versus
−1.82890 and joint +9.23009 versus −0.58004. The corresponding vector
cosines against dense are 0.084 and 0.291. Both have score error
+3.96247 and score-change error +0.03934. Full probes and depth reduce
the absolute errors below 1.7e−8 in score, 6e−9 in score change and
2.1e−7 in shear derivative. Separately, the issue 17 regression found
source MLS absolute prior and curvature log determinant errors of
14.113 and 6.188 at low budget versus 3.17e−8 and 2.95e−11 at full
budget. Increasing probes alone does not establish gradient accuracy
on larger or ill-conditioned problems.

### Precision and solver failures

The earlier 7.25% graph rho comparison mixed FP32 operator and FP64
dense. Here the FP64 derivative was −0.878213 on both. Dense FP32
differed by 0.00212%, operator FP32 by 4.72%. A separate scalar-only
JIT of the same operator yielded −0.82060 (6.56% error). With shared
explicit anchors the operator error remained 4.21%, falling to 0.0100%
at damping 0.1. A scalar cosine of one cannot detect magnitude errors.

[Condition numbers](../../.scratch/unstructured-source-pixelization/experiments/gradient_conditioning.py)
come from explicit FP64 graph and MLS precisions checked against dense
prior normalization. Diagonal equilibration leaves the graph rho prior
at 62,429 versus 625 with stronger damping. For the shear source fits
the equilibrated graph and MLS condition numbers are 86,831 and
50,833,818 versus 693 and 364 for wide. The original MLS prior exceeds
the reciprocal of FP32 machine epsilon even after equilibration.
Loss of precision affects dense Cholesky too. Its original source
shear derivative becomes +16.28 in FP32. Both shifted dense MLS scores
are penalized. Matrix-free source and joint MLS fail the FP32 true
residual checks across the three budgets. The original joint graph
operator has 6.08% median error with seed 9 and 10.8% with seed 42.

The graph PNPG replay at 1,000 steps retains the same active set but
misses FP32 accuracy with 5.26% median error. Its wide counterpart at
20,000 steps gives 0.459%. Two settings changed, so the difference
cannot be attributed to iteration count alone.

The original weighted MLS PNPG fit fails at 1,000 steps (FP64 metric
0.06452). At 20,000 steps the FP64 gradient agrees with dense to
5.7e−8 in relative norm with identical binding index 13. The initial
step scan misses the component gate at 1.00135e−4. Extending the
scan finds an adjacent pair at 1.6e−4 and 8e−5 with drift 4.20e−5
and maximum AD discrepancy 3.38e−5. The finest stencil is noisier.
In FP32 the original dense NNLS fit reports an invalid derivative
despite convergence. The original PNPG fit misses tolerance even
at 20,000 steps. Treat zero vectors from penalized solves as invalid,
never as active-set measurements. The separate weak-foreground
regressions also reject derivatives at a zero dual margin.

## Reproduction

From the repository root, each job writes both precisions. Parallel
execution is optional. Floating-point reductions vary across compilations,
especially on ill-conditioned models. The complete audit exits nonzero
when any configuration fails. The conditioned audit prints the same
stress results and checks the stated conditioned suite.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
D=.scratch/unstructured-source-pixelization/experiments
python "$D/gradient_conditioning.py"
python "$D/gradient_report.py" --jobs | while read -r scene backend; do
    python "$D/gradients.py" "$scene" "$backend" || exit 1
done > /tmp/gradients.jsonl
python "$D/gradient_report.py" --conditioned < /tmp/gradients.jsonl
python "$D/gradient_report.py" < /tmp/gradients.jsonl
```


For the scalar-only rho check, rerun in the same root environment.

```python
import jax
from tests.test_unstructured_operator_luminosity import weighted

for x64 in (True, False):
    with jax.experimental.enable_x64(x64):
        model = weighted("graph", "derivative", projection=4, slq_seed=9,
                         slq_probe_count=16, slq_lanczos_steps=9)
        print(jax.jit(jax.value_and_grad(model))(model.get_values()))
```
