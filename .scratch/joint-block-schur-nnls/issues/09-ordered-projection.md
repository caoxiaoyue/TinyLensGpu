# 09: Ordered source projection for dense fits

**What to build:** Enable faster fixed-order source projection by default where supported for source-only and joint fits, independently of NNLS algorithm selection.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** resolved

- [x] Preserve arc-mask support, interpolation, source scaling and PSF boundary semantics when skipping all-zero PSF blocks. Ineligible inputs retain existing projection behavior.
- [x] Check repeatability on identical inputs and compare projected images, likelihoods and first derivatives with the existing projection on fixed and dynamic grids, including edge pixels.
- [x] Record warmed-up projection-only and full-call timings separately on matched inputs. Verify both pure-source and joint workflows without requiring the new solver.

## Comments

- Claimed on main after a122c2b.
- RTX 5080, tinylens_gpu: `cd tests && pytest -q test_joint_projection.py`: 3 passed (FP64 direct, JVP, VJP, repeated runs). `python benchmarks/joint/projection.py`: standard NNLS, fixed and dynamic, source-only and joint all passed. Max relative value/JVP <2e-7. Timings: `docs/validation/joint-projection.txt`.
