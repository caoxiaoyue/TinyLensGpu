# 20: Use physical source coordinates in potential correction

**What to build:** Carry the selected source grid and regularization into supported potential-correction workflows.

**Blocked by:** 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** resolved

- [x] Compare physical source gradients on non-uniform axes against analytic fields and finite differences, including the coordinate-map derivative.
- [x] Verify the downstream correction uses the upstream physical brightness, map and prior for applicable fixed and dynamic workflows.
- [x] Check correction predictions and recovered perturbations against matched small-system references while retaining the historical uniform case.

## Comments

Claimed by t3/implement-potential-correction at f274ce8. Ticket and spec verification seams are physical renderer gradients (coordinate response), upstream image model (brightness and precision), and public correction fits (predictions and perturbations). Small systems do not qualify GPU scaling.

Implemented in `f41569eb79e561de952221c1bb30490aec4c33d1`. The three public
fitters now share a physical unit-strength precision and a `from_inversion`
factory. A fixed-macro correction freezes the evaluated grid and scale.
Recreate it for each sampled macro. The [guide](../../../docs/guides/potential-correction.md)
describes sampled parameters and joint foreground subtraction. Default changes
remain with ticket 24.

[CPU regression evidence](../../../tests/test_potential_correction_adaptive.py)
uses float64 and reports maximum absolute errors with `-s`.

- For an 11×11 MixCDF field linear in computational coordinates, bilinear
  and Hermite physical gradients agreed with the analytic mixture density
  within 1e-12 and centered differences (step 1e-6) within 4.13e-10.
- The 4×4 first-order metric derivative-weighted reconstruction used a
  3×3 projection, rho 2.3, strength 3.7, a masked 6×6 observation, PSF
  and nsub 2. Dynamic bilinear used 8% padding to avoid differencing across
  the hard edge. Fixed Hermite used a grid from shear 0.09 at trial shear
  0.13. Against NumPy normal equations with independent penalty rows and
  differenced potential response, dense and operator single-step image
  errors were at most 1.79e-10 and potential errors at most 8.27e-11.
- For the operator PCG Hermite inversion with a separate source support
  mask, second-order metric node weighting and amplitude precision 1e5,
  operator GN/LM and both L-BFGS-B fits differed from dense GN/LM by
  at most 2.92e-9 in image and 7.73e-12 in potential. The historical
  uniform pixel second-order node prior and foreground-subtracted images
  were checked at sampled shears 0.08 and 0.15.
- These comparisons assess numerical agreement on small systems. They do
  not qualify GPU performance or perturbation recovery on observed lenses.

From the repository root, 7 new and 88 + 83 existing tests passed (178 total).
The separate slow residual-refinement controls were outside this run.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
cd tests
pytest -q -s --tb=short --disable-warnings test_potential_correction_adaptive.py
pytest -q -s --tb=short --disable-warnings test_potential_correction_{dense,operator,rendering,inference,precision,jax_compatibility}.py
pytest -q -s --tb=short --disable-warnings test_potential_correction_{iterative,iterative_operator,iterative_inference,lbfgs}.py
```
