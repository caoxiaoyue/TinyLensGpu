# 19: Constrain dense source coefficients

**What to build:** Allow fixed-node dense fits to enforce nonnegative amplitudes with NNLS and report the unconstrained-curvature evidence approximation.

**Blocked by:** [03 Recover local slopes with linear MLS](03-linear-mls.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 14, 27

- [x] Compare feasibility, optimality and objective with an independent small constrained solution. Show the difference between nonnegative nodes and rendered intensities at both MLS orders.
- [x] Check stable active-set derivatives and invalid gradient reporting when stability fails.

## Comments

Claimed on `t3/nnls-source-pixelization` from integration tip `6c1d3dd`.

Implementation `9bbf63ed24433ee0b01e59df8d68742498c85c5c` supports
`solver_type="nnls"` for source-only fixed scattered fits. The
[dense refinement](../../../TinyLensGpu/ObservationModel/LensImage/_dense_nnls.py)
uses the existing interior-point estimate to select free nodes and solves
their normal equations. It checks KKT residuals within 64 machine epsilons
of the problem scale in unit-column coordinates. Strict complementarity
requires margins above sqrt(epsilon) times that scale. A missed active set
that fails KKT invalidates the solve. An unstable set with valid KKT retains
the fit and score but reports `gradient_valid=False` and returns NaN scalar
likelihood gradients. Diagnostics label the evidence approximation
`unconstrained_curvature`. Both full determinants remain in the score.

[Independent tests](../../../tests/test_unstructured_nnls.py) generate
a 3×3 detector with spacing 0.4, nsub=1, delta PSF, noise 0.1, four nodes
of area 0.36, radius 1.8 and unit strength. For each MLS order, multiply
the NumPy response by [1, −0.25, −0.1, 0.15] and fit at zero shear.
SciPy NNLS augments the whitened response with 0.5 I. Before refinement
the existing solver returned coefficients down to −2.04e-9. After
refinement CPU FP64 maximum absolute coefficient and objective errors
against SciPy were below 2.23e-16 and 6.67e-16. The three binding nodes
were exactly zero in both fits. The minimum model pixel was 0.014727
at order zero and −0.164049 at order one. The tests check primal and dual
feasibility, complementarity, model images and the full determinant score.

For linear MLS, JIT reverse-mode node and likelihood derivatives for shear
and log strength agree with central differences at steps 1e-4 and 1e-5
within 1e-4 relative tolerance (1e-9 absolute for nodes). A separate
order-zero fixture constructs a nonzero optimum with zero dual margin
on a binding node to test invalid gradients independently of fit validity.

Verification from the prepared checkout without `workspace/`:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_nnls.py test_unstructured_mls.py test_unstructured_dense.py test_unstructured_result.py test_unstructured_dynamic.py test_pixelized_inversion.py::test_diagnostics_match_evaluate_and_report_unrequested_none test_pixelized_inversion.py::test_diagnostics_nonfinite_reconstruction_is_invalid test_pixelized_replay.py test_pixelized_inversion.py::test_dense_evaluate_keeps_nonfinite_solve_penalty
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_nnls.py test_unstructured_mls.py test_unstructured_dense.py test_unstructured_result.py test_unstructured_dynamic.py
```

Before the integration merge, both commands without the dynamic suite
passed at the implementation commit (79 CPU, 60 CUDA). Merged
`integration/unstructured-source-pixelization` at `883b810` in `bbeea64`,
keeping the moving-grid Cholesky restriction. In the activated tests
directory, importing `fit, ANCHORS` from `test_unstructured_dynamic` and
calling `fit(image_plane_anchors=ANCHORS, solver_type="nnls")` raised
the expected fixed-grid requirement on CPU.

At `bbeea64` all 92 CPU and 73 CUDA (RTX 3090) checks above passed.
The final `git merge integration/unstructured-source-pixelization`
reported already up to date at `883b810`.
