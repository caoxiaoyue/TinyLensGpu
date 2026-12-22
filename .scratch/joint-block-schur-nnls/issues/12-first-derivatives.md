# 12: First-order joint score and reconstruction derivatives

**What to build:** Let gradient users differentiate joint likelihoods and reconstructed images on smooth branches using JAX forward and reverse mode.

**Blocked by:** 08: High-precision MGE and mixed lens-light fits; 09: Ordered source projection for dense fits

**Status:** ready-for-agent
**State:** resolved

- [x] Cover locally free intensities, original energy and full determinant derivatives, including source-grid motion, regularization, projection and foreground geometry.
- [x] Compare JVPs and VJPs with independent directional differences and each other for Gaussian and mixed fits, including near-coincident profiles and nonzero active bounds.
- [x] Exercise exact coincidence and grid or active-set transitions separately. Document branch-local guarantees without asserting a unique derivative at a kink or applying Gaussian pair corrections to unrelated bases.

## Comments

- Claimed on main after ba47782.
- RTX 5080 tinylens_gpu: `cd tests && pytest -q test_joint_derivatives.py` passed two physical finite difference and transpose checks. `python benchmarks/joint/differentials.py` passed dynamic mass, prior, foreground, near and exact Gaussian pairs; `docs/validation/joint-derivatives.txt`. Cold FP64 differences use linearized columns and check unchanged free sets. Derivatives are local to the current grid bins and positive variables; a zero variable follows the binding branch. No unique tangent is claimed at a transition (including zero interpolation knots tested in test_joint_projection.py).
