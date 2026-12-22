# 09: Ordered source projection for dense fits

**What to build:** Enable faster fixed-order source projection by default where supported for source-only and joint fits, independently of NNLS algorithm selection.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** open

- [ ] Preserve arc-mask support, interpolation, source scaling and PSF boundary semantics when skipping all-zero PSF blocks. Ineligible inputs retain existing projection behavior.
- [ ] Check repeatability on identical inputs and compare projected images, likelihoods and first derivatives with the existing projection on fixed and dynamic grids, including edge pixels.
- [ ] Record warmed-up projection-only and full-call timings separately on matched inputs. Verify both pure-source and joint workflows without requiring the new solver.
