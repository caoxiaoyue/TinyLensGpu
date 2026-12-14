# Fit a simulated Einstein ring on scattered source nodes

The graph prior is an explicit choice for this mock. Neither first-order
method qualified as a general default. See the [API and migration guide](../../docs/guides/unstructured-source.md)
and [release measurements](../../docs/validation/unstructured-release.md).

From the repository root with the project dependencies installed, run any
of the four commands below. Each builds its own mock in memory and writes a
new FITS file. Use a fresh output directory on repeat runs.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
out=$(mktemp -d)
echo "$out"
python -m examples.unstructured.run "$out/uniform.fits"
python -m examples.unstructured.run "$out/bright.fits" --placement brightness --optimize
python -m examples.unstructured.run "$out/joint.fits" --joint --optimize
python -m examples.unstructured.run "$out/pcg.fits" --joint --operator --optimize
```

[run.py](run.py) traces an offset Gaussian through a centered SIS with
Einstein radius 0.55 arcsec independently of the inversion. The 24×24
detector has 0.08 arcsec pixels, one ray per pixel, a normalized 3×3 PSF
and Gaussian noise of 0.03 Jy/arcsec² (NumPy seed 25).

- **Uniform** runs one dense Cholesky inversion at the true radius and
  strength 10. Uniform sampling in image area gives magnification-based
  placement after back-projection.
- **Bright** mixes equal parts uniform sampling and positive noisy image
  brightness (power 1). The image is a fixed placement reference only.
  No luminosity weighting or pilot fit is used. If combined with joint
  fitting this reference includes foreground light.
- **Joint** adds a centered Gaussian foreground with sigma 0.16 arcsec
  and total flux 0.20 Jy. Its unit-flux basis and the source are solved
  together at each proposal with foreground precision 1e−6.
- **PCG** repeats the joint fit with a block-Schur preconditioner,
  eight-node spatial blocks and fixed-probe stochastic Lanczos quadrature
  (SLQ). Compare the final score and fitted parameters with Joint.

The last three runs use JIT-compiled JAX value and reverse gradient of
log evidence. SciPy L-BFGS-B minimizes its negative, starting at radius
0.49 arcsec and ln(10), with radius bounds [0.45, 0.65] and uniform
log-strength bounds [ln(0.001), ln(100000)]. The program checks convergence,
score improvement and radius recovery within 0.02 arcsec. The analytic
mock has no true regularization strength. The example tests also check
foreground recovery within 0.03 Jy.

## Geometry and output

The fit excludes pixels beyond 0.9 arcsec. The default seed mask follows
the fit. PSF halo rays still render because there is no source support
mask. Seed 41 fixes 32 image-plane anchors while their back-projections
move with the mass model. Linear MLS uses bandwidth scale 5. The graph
first-order energy uses scale 4 and damping 0.001. Both solves allow
signed coefficients.

Inspect `SOURCE_NODES` for physical X, Y, intensity and area, and
`IMAGE_ANCHORS` for the corresponding detector coordinates. The 80×80
`SOURCE_IMAGE` spans ±1 arcsec per axis. Use `SOURCE_VALID` to distinguish
unsupported samples (NaN) from darkness. For native queries use
`TinyLensGpu.ObservationModel.read_source_fits` with JAX x64 enabled.

## Limits and failures

Before changing the scene, inspect `model.grid_diagnostics(theta)` across
the proposed mass range. Required rays without coverage invalidate a fit.
Check the seed region, node count and bandwidth. For candidate or active
overflow, increase the corresponding interpolation or regularization
capacity and recompile. Both widths here equal the node count.

The example uses FP64 and a complete probe block with full depth
(32 probes, 32 steps, seed 9) for this tiny problem. PCG uses a 400
iteration primary budget and relative tolerance 1e−9. Check
`model.evaluate_with_diagnostics(theta)` for primary or auxiliary Schur
solve failures and invalid determinants. A valid image alone cannot
establish valid evidence. The optimizer stops on penalized scores or
nonfinite gradients.

Fixed probes can still yield incorrect gradient directions at low budgets.
FP32 has shown residual and determinant failures with MLS energy and
gradient discrepancies with luminosity weighting. Recheck scores, changes
and gradients against Cholesky before changing precision or reducing SLQ
work. This example establishes no large-grid budget or general mass bias.
