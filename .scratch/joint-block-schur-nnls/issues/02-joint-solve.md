# 02: First explicit block-Schur joint fit

**What to build:** Allow a modeler to explicitly select block_schur for a supported single FP32 CUDA proposal and obtain a coupled likelihood, diagnostics and reconstruction through the dense model.

**Blocked by:** 01: Independent FP64 reference and difficult cases

**Status:** ready-for-agent
**State:** resolved

- [x] Exercise small and representative well-conditioned joint fits through both public scoring and reconstruction, using original weighted columns before FP32 Gram assembly.
- [x] Use local FP64 lens-light whitening and small NNLS, one FP32 source elimination with active-set corrections, and full source–foreground coupling. Enforce bounds on original intensities, not whitened coordinates.
- [x] Compare objective, full-dimensional log determinant, score, source, foreground and total image with the independent reference. Preserve static unit-amplitude bases and positive lens-light regularization, default 1e-6.
- [x] Use the existing lazy CUDA build, cache and JAX FFI infrastructure. Keep the previous default behavior until automatic dispatch is qualified; reject unsupported forced use clearly.

## Comments

- Claimed on main by joint integration session after 6244e81.
- `python benchmarks/joint/qualify.py` in tinylens_gpu on RTX 5080: 5² and 30², six light columns, direct path. Both passed; max score error 6.51e-6, half-logdet error 4.78e-5, energy error 1.61e-8, image RMS 2.36e-6. Lazy compilation tested on an empty joint cache. The shared panel kernels ship together; initially using method 2 only.
