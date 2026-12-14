# 21: Fit joint operator models with block-Schur coupling

**What to build:** Reproduce dense joint inference using matrix-free PCG, spatial source preconditioning and the physical Schur determinant correction.

**Blocked by:** [16 Compare spatial block Jacobi with Jacobi](16-preconditioning.md), [17 Optimize a lens with matrix-free evidence](17-slq.md), [20 Recover foreground light and a scattered source together](20-dense-joint.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 25, 26, 29

- [x] Compare both sets of amplitudes, residuals, evidence differences and gradients against the dense joint reference.
- [x] Verify preconditioner damping leaves the physical objective and undamped determinant correction unchanged. Exercise joint failure reporting.

## Comments

Claimed on `t3/joint-operator-pixelization` at integration `33cc6f6b`.

Implementation `37530da` enables joint unstructured PCG with Jacobi or
spatial source blocks inside the existing damped block-Schur preconditioner.
The [operator](../../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py)
solves the undamped joint equations. For source curvature A, cross B and
foreground curvature D, solve AX=B with independent true residual checks.
Accumulate D−BᵀX as the Gram of the whitened foreground residual plus
XᵀR_source X and the foreground precision. Cholesky factors only that
small Schur matrix for the correction. SLQ still estimates the two source
determinants. Include the foreground prior energy and normalization.

Merged issue 18 at `21a14de` in `8797ef3`. The weighted regression exposed
a 0.17395 score error when applying square-grid amplitude rescaling to the
physical scattered cross and response. Fix `83c641b` retains physical
coordinates for both and preserves luminosity diagnostics.

[Public regressions](../../../tests/test_unstructured_operator_joint.py)
reuse the [issue 20 masked SIS](../../../tests/test_unstructured_joint.py)
and [issue 17 moving shear](../../../tests/test_unstructured_slq.py) fixtures.
Both add two circular unit-flux Gaussians with (sigma, x) of (0.2, 0.1)
and (0.35, −0.2), y=0 and foreground precision 0.37. FP64 on CUDA GPU 1
(RTX 3090), without workspace files.

- Five SIS nodes, zero order, strength 2.5, nsub=2 and asymmetric PSF.
  Both sets of amplitudes agree with Cholesky at 1e−6 relative tolerance
  and whitened residuals at 1e−7 absolute tolerance with Jacobi or
  three-node blocks. For Jacobi the explicit approximate Schur minimum
  eigenvalue is −116.84577, forcing damping. Jacobi and one full source
  block recover the physical correction 4.73835149 and score −4.93010520.
  The independent physical objective 8.76638986 agrees to 1e−10 relative.
- Twelve jittered anchors, shear (0.1, 0.05), strength 25, first-order
  damping 0.001, blocks of five, seed 9, 16 probes and depth 12.
  For graph and MLS respectively, compiled operator scores were −7.983499
  and −14.643822. Adding (0.015, −0.12) to shear and log strength gave
  differences 0.250923 and 0.478883. Gradients were (18.81732, −0.59375)
  and (−0.58004, −4.00631), agreeing with dense to 1e−5 relative with
  1e−6 absolute allowance. The weighted graph check uses Jacobi, rho 1.2
  and the vertically reversed ramp as the independent luminosity reference.
- One iteration with the SIS ramp rejects the primary reconstruction.
  Zero data solves the primary system but the two-iteration auxiliary
  budget fails. Diagnostics distinguish these failures and both scores
  return −1e10 with NaN gradients. Graph damping 1e−30 invalidates the
  prior determinant while retaining nonzero source and foreground fits.

From the checkout root, reproduce the post-merge tests with

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -qs test_unstructured_operator_joint.py --tb=short -k luminosity
pytest -qs test_unstructured_operator_joint.py --tb=short -k "not luminosity"
pytest -qs 'test_unstructured_operator_luminosity.py::test_weighted_fit_matches_cholesky[derivative-graph]' test_unstructured_slq.py::test_spatial_blocks_preserve_physical_score_and_gradient test_unstructured_pcg.py::test_failed_pcg_rejects_gradients_and_only_zeroes_failed_forward test_pixelized_operator.py::test_operator_joint_inversion_returns_source_and_lens_light_intensities test_pixelized_operator.py::test_nonconverged_joint_solve_returns_exact_penalty_and_zero_components --tb=short
```

Issue 17 limitations persist. Before the luminosity merge, the same joint
shear fixture with four probes and six steps in FP64 gave an MLS shear
gradient of +9.23009, opposite to dense. With FP32 and default SLQ settings
graph gave −8.00640 and gradient (21.90878, −0.59412). MLS returned −1e10
and NaN gradients. These smoke checks do not qualify either setting.
Reproduce from tests in the same environment with

```bash
python - <<'PY'
import jax
from tests.test_unstructured_operator_joint import joint_shear_fit
for x64 in [True, False]:
    with jax.experimental.enable_x64(x64):
        for method in (['mls'] if x64 else ['graph','mls']):
            options = dict(slq_probe_count=4, slq_lanczos_steps=6, slq_seed=9) if x64 else {}
            model = joint_shear_fit(method, preconditioner_type="block", block_size=5, **options)
            print(x64, method, jax.jit(jax.value_and_grad(model))(model.get_values()))
PY
```

At `83c641b` the three CUDA runs passed 1, 8 and 6 cases respectively.
The final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `21a14de`.
