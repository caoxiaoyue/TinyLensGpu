# 07: General high-precision Gaussian rendering

**What to build:** Render unit-amplitude Gaussian lens-light bases accurately for real observing geometries without requiring global JAX x64.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

- [x] Vary Gaussian counts, group sizes, centers, ellipticities and positive widths independently; do not require two equal groups or fixed parameter order.
- [x] Compare sampled and PSF-convolved columns against independently rendered FP64 images for multiple PSFs, subpixel factors, fitted masks and image margins, including boundaries.
- [x] Preserve physical normalization and sufficient low-order information to distinguish close profiles through subsequent whitening. Verify the high-precision representation against the reference and unchanged global precision settings.

## Comments

- Claimed on main after a7958de.
- `cd tests && pytest -q test_joint_gaussian.py` in tinylens_gpu on RTX 5080: 5 passed. Independent rotated-axis FP64 profiles, direct SciPy convolution, nsub 1–4, identity, signed and near-separable PSFs, full edges/interior, three unequal interleaved groups. Each split column relative L2 <1e-12 without changing x64.
