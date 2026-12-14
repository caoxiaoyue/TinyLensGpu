# 06: Fit bright knots without losing faint arcs

**What to build:** Offer brightness, excess-SNR and custom placement with a uniform mixing component. Measure and correct the relationship between CVT weights and achieved anchor density.

**Blocked by:** [05 Reconstruct with automatic magnification-based placement](05-magnification.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 4, 5, 6, 21

- [x] Compare equal weights, spatially varying noise, mixed and endpoint settings, and uniform fallback at zero total weight. Reject invalid weights or reference data.
- [x] Demonstrate independent seed reference and adapt-image fallback on separated knots and faint emission. Record placement reproducibility and density error.

## Comments

Claimed on `t3/brightness-pixelization` at integration tip `f6d6f23`.

Implementation `3f9646c` adds automatic brightness, excess-SNR and custom
placement. Merge `187c2f4` includes ticket 07 at `3f263cf`. Follow-up
`a3f0789` documents the controls and checks regional density and refinement
inside one eligible pixel. Supplied anchors and fixed grids bypass placement.

The [regressions](../../../tests/test_unstructured_brightness.py) use a
20×20 field at 0.1 per pixel, zero shear, unit noise unless varied, delta
PSF, linear MLS, bandwidth scale 12 and zero-order strength 2.5. Two 4×4
knots of brightness 5 flank a 2×20 strip of brightness 0.5. With seed 41,
power 2 and mixing fraction 0.8, repeated FP64 dense fits at 101 nodes
gave identical nodes and model images using adapt_image alone or a
separate source_seed_image with constant adapt_image. Custom squared
weights at nsub=1 matched brightness at nsub=2 exactly. Tripling noise on
the right at full weighting left brightness placement unchanged and
excluded the right knot for excess SNR at threshold 2.

The [density comparison](../experiments/brightness_density.py) holds the
initial sites, midpoint quadrature and 20-update limit fixed. In two
dimensions squared-distance CVT asymptotically allocates sites in
proportion to the square root of the objective density. We square the
mixed probability before dividing by the sample count in each pixel.
For knots, strip and background the target fractions are 0.80612346,
0.02987654 and 0.164. Error is half the sum of absolute differences
between achieved and target fractions over these three regions.

| Nodes | Raw counts | Raw error | Squared counts | Squared error |
| --- | --- | --- | --- | --- |
| 101 | 62, 7, 32 | 0.19226 | 83, 3, 15 | 0.01566 |
| 401 | 287, 18, 96 | 0.09041 | 325, 15, 61 | 0.01188 |
| 1601 | 1225, 54, 322 | 0.04098 | 1294, 56, 251 | 0.00722 |

These are regional placement errors for this seed and scene. Source
recovery under a varying mass model remains a separate qualification.

From the prepared checkout without `workspace/`, run separately.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu python ../.scratch/unstructured-source-pixelization/experiments/brightness_density.py
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_brightness.py
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_brightness.py test_unstructured_magnification.py test_unstructured_sparse.py test_unstructured_dense.py
```

All 15 CPU tests and 80 CUDA tests passed on the host with RTX 3090 GPU 0.
The final `git merge integration/unstructured-source-pixelization` reported
already up to date at `3f263cf`.
