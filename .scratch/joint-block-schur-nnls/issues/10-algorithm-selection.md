# 10: Automatic selection and backwards compatibility

**What to build:** Give dense NNLS users safe automatic selection and independent control of algorithm and backend without changing the unconstrained default.

**Blocked by:** 08: High-precision MGE and mixed lens-light fits

**Status:** ready-for-agent
**State:** resolved

- [x] Expose auto, block_schur and standard algorithm choices alongside auto, cuda and jax backends. Preserve positional option compatibility, cholesky default, legacy jaxnnls and existing source-only, parametric and operator solver contracts.
- [x] Check JIT, device, build, dtype and model support before execution for scoring and reconstruction. Test 1–8192 source variables plus 1–64 lens-light columns independently, including the combined upper boundary and just-outside cases.
- [x] Auto selects the eligible joint path or a compatible existing route, including CPU, FP64 and unqualified layouts. Explicit incompatible choices fail clearly; honor forced backend constraints.
- [x] Permit explicit FP32 likelihood input selection without silent downcasting or global JAX changes. Keep renderer and projection eligibility independent; never redispatch on numerical failure.

## Comments

- Claimed on main after 2766479.
- `cd tests && pytest -q test_joint_selection.py test_fast_nnls.py`: 8 passed; `JAX_PLATFORMS=cpu pytest -q test_joint_selection.py`: 2 passed. Separate JAX_ENABLE_X64=true mixed proposal selected standard; RTX 5080 default 900+40 returned JointInfo. Dimension limits exercised as eligibility checks, not memory qualification. Explicit logdet_pivot_max retains the standard route.
