# 08: High-precision MGE and mixed lens-light fits

**What to build:** Fit Gaussian, Sérsic and mixed unit-amplitude lens-light bases jointly with a pixelized source using the same explicit solver.

**Blocked by:** 03: Robust corrections and explicit solve failures; 07: General high-precision Gaussian rendering

**Status:** ready-for-agent
**State:** resolved

- [x] Carry Gaussian low-order information through weighting and whitening; retain standard rendering for other components and original intensity ordering in mixed models.
- [x] Exercise single and multiple groups with distinct geometry, near-coincident and identical Gaussian columns, retaining every non-negative amplitude and original regularization.
- [x] Compare callable scores, full determinants, optimality and component images with FP64 references. Compare identifiable amplitudes directly without prescribing a unique active set for degenerate columns.

## Comments

- Claimed on main after 9bfc801.
- RTX 5080, tinylens_gpu: `cd tests && pytest -q test_joint_model.py` passed Gaussian, Sérsic and mixed public fits. `python benchmarks/joint/qualify.py` passed 13/13 same-design CPU reference comparisons including exact coincidence and 1e-7 half-separation, plus failure diagnostics. No amplitude identity gate on ill-conditioned columns.
