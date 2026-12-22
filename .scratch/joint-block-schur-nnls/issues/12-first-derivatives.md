# 12: First-order joint score and reconstruction derivatives

**What to build:** Let gradient users differentiate joint likelihoods and reconstructed images on smooth branches using JAX forward and reverse mode.

**Blocked by:** 08: High-precision MGE and mixed lens-light fits; 09: Ordered source projection for dense fits

**Status:** ready-for-agent
**State:** open

- [ ] Cover locally free intensities, original energy and full determinant derivatives, including source-grid motion, regularization, projection and foreground geometry.
- [ ] Compare JVPs and VJPs with independent directional differences and each other for Gaussian and mixed fits, including near-coincident profiles and nonzero active bounds.
- [ ] Exercise exact coincidence and grid or active-set transitions separately. Document branch-local guarantees without asserting a unique derivative at a kink or applying Gaussian pair corrections to unrelated bases.
