# 25: Run simulated lens inference from a clean checkout

**What to build:** Deliver dense magnification and brightness examples and a simple operator workflow for mock generation, single-step inversion, L-BFGS-B, joint fitting and FITS export.

**Blocked by:** [06 Fit bright knots without losing faint arcs](06-brightness.md), [17 Optimize a lens with matrix-free evidence](17-slq.md), [21 Fit joint operator models with block-Schur coupling](21-operator-joint.md), [24 Export native FITS and inspect coverage](24-fits.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 30, 36, 37

- [x] Run documented commands using seeded, regenerable data. Confirm JIT value and gradient improve the objective and recover known parameters from a displaced start.
- [x] Exercise assembly and exported products in the separate example suite. Document reference choices, masks, solver limits and coverage failures.

## Comments

Claimed on `t3/verify-pixelization-examples` from integration `2ca3e6e`.

Implementation `0336243` adds the [workflow and commands](../../../examples/unstructured/README.md),
[analytic mock and inference](../../../examples/unstructured/run.py) and
[example regressions](../../../examples/tests/test_unstructured_demo.py).
Final merge of integration reported already up to date at `2ca3e6e`.
No library or ticket 22 changes.

Verified the indexed implementation in a clean copy without workspace/
on RTX 3090 GPU 0, FP64. The scene is a 24×24 SIS with Gaussian source,
0.55 arcsec Einstein radius, noise seed 25, placement seed 41 and 32
moving nodes. See the workflow for PSF, masks, reference, linear MLS,
graph prior, bounds and failure handling. Single-step uniform Cholesky
at strength 10 scored 634.046799. All three JIT value-and-gradient
L-BFGS-B runs converged from (0.49, ln 10). Columns below use radius in
arcsec and natural log strength. The analytic mock has no injected strength.

| Fit | Initial gradient | Initial score | Final score | Radius | Log strength | Foreground (0.20 Jy injected) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Brightness Cholesky | (78030.45, −4.581) | −2377.943608 | 582.822514 | 0.54746195 | 1.44413601 | absent |
| Uniform joint Cholesky | (57902.06, −54.552) | −1602.884099 | 640.731538 | 0.54902323 | 0.67369250 | 0.19749066 |
| Uniform joint PCG | (57902.06, −54.552) | −1602.884099 | 640.731538 | 0.54902323 | 0.67369250 | 0.19749066 |

Final PCG converged in 43 iterations. This comparison uses spatial
blocks of eight, probe seed 9, 32 probes and depth 32. The low-budget
direction errors and FP32 failures in [17](17-slq.md) and
[21](21-operator-joint.md), and the luminosity derivative discrepancies
in [18](18-operator-luminosity.md), remain outside this demonstration.
No luminosity weighting, positivity or large-grid qualification is implied.

Reproduce from the repository root with the committed implementation.
The four commands succeeded. Four example tests passed in their own
process. The focused brightness rerun passed after tightening the
strength bounds and checking placement metadata. Ruff passed.
Native FITS replay matched all validity flags and raster values to
1e−12 absolute tolerance with 2675, 1754, 2666 and 2666 valid cells.

```bash
copy=$(mktemp -d)
git checkout-index --all --prefix="$copy/"
cd "$copy"
test ! -e workspace
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
out=$(mktemp -d)
echo "$out"
python -m examples.unstructured.run "$out/uniform.fits"
python -m examples.unstructured.run "$out/bright.fits" --placement brightness --optimize
python -m examples.unstructured.run "$out/joint.fits" --joint --optimize
python -m examples.unstructured.run "$out/pcg.fits" --joint --operator --optimize
(cd examples/tests && pytest -qs test_unstructured_demo.py --tb=short)
(cd examples/tests && pytest -qs test_unstructured_demo.py --tb=short -k brightness)
ruff check examples/unstructured/run.py examples/tests/test_unstructured_demo.py
python - "$out" <<'PY'
import sys, jax, numpy as np
from pathlib import Path
from astropy.io import fits
from TinyLensGpu.ObservationModel import read_source_fits

with jax.experimental.enable_x64():
    for name in ("uniform", "bright", "joint", "pcg"):
        path = Path(sys.argv[1]) / (name + ".fits")
        result = read_source_fits(path)
        image, valid = result.rasterize_source((80, 80), extent=(-1, 1, -1, 1))
        with fits.open(path) as hdus:
            hdus.verify("exception")
            np.testing.assert_array_equal(valid, hdus["SOURCE_VALID"].data)
            np.testing.assert_allclose(image, hdus["SOURCE_IMAGE"].data, atol=1e-12, rtol=0)
            print(name, int(valid.sum()))
PY
```
