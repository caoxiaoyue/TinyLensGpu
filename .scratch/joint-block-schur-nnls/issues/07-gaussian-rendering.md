# 07: General high-precision Gaussian rendering

**What to build:** Render unit-amplitude Gaussian lens-light bases accurately for real observing geometries without requiring global JAX x64.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** open

- [ ] Vary Gaussian counts, group sizes, centers, ellipticities and positive widths independently; do not require two equal groups or fixed parameter order.
- [ ] Compare sampled and PSF-convolved columns against independently rendered FP64 images for multiple PSFs, subpixel factors, fitted masks and image margins, including boundaries.
- [ ] Preserve physical normalization and sufficient low-order information to distinguish close profiles through subsequent whitening. Verify the high-precision representation against the reference and unchanged global precision settings.
