# 15: Run both first-order priors through PCG

**What to build:** Fit the two candidate physical priors through the same sparse source operator and compare against their dense solutions.

**Blocked by:** [12 Compare first-order priors on matched reconstructions](12-compare-priors.md), [14 Reconstruct large sources with implicit PCG](14-pcg.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 18, 19, 25

- [x] Validate source, image, prior energy, residual and gradients for both candidates on identical inputs.
- [x] Vary interpolation and prior radii and capacities independently. Demonstrate bounded storage and correct prior-neighborhood overflow diagnostics.

## Comments

Claimed on `t3/operator-priors` from integration `13307db`.

Implementation `e89a1d3` binds the same local gradient rows and graph
edges used by dense Cholesky to the source curvature operator. The Jacobi
diagonal adds the squared gradient entries or the degrees of both edge
endpoints, including the area-normalized damping in either case. Both
methods remain explicit choices. Operator evidence and luminosity weighting
remain with tickets 17 and 18.

The [PCG regressions](../../../tests/test_unstructured_pcg.py) generate
the ticket 14 ramp, mask, asymmetric PSF and varying noise with nsub=2.
The 56 nodes are frozen or traced through shear (0.1, 0.05). Use linear
MLS interpolation, strength 25, damping 0.001, both bandwidth scales 3,
widths 32 and chunks of 13. Compare the curvature action, diagonal, prior
energy and true residual with explicit normal equations using exhaustive
[plane fits](../../../tests/test_unstructured_mls_energy.py) or
[edge differences](../../../tests/test_unstructured_graph.py). Compare
the native source and fitted image with Cholesky on the same data.
The implicit derivatives of summed squared source and model pixels with
respect to shear and log strength are checked against centered differences
of dense fits at steps 1e−5 and 5e−6.

With supplied areas 0.09, changing interpolation scale to 2 or prior
scale to 6 changes only the corresponding neighbor count. Independently
increasing either width from 32 to 48 on moving grids preserves sources
and gradients. At prior scale 6, widths 1 and 14 isolate candidate and
active overflow. Check diagnostics at initialization and under JIT,
including invalid zero-data solves with estimated or supplied areas.
A fixed grid requiring KDE reports the capacity error at construction.
At scale 4 and width 14 a valid preflight becomes an active overflow
when the first shear component changes from 0.1 to 0.5.

Reproduce from the repository root without `workspace/` on RTX 3090 GPU 1.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -qs --tb=short test_unstructured_pcg.py -k 'cholesky or failed_pcg or zero_rhs or insufficient_capacity'
pytest -qs --tb=short test_unstructured_pcg.py -k 'implicit_shear or large_moving'
pytest -qs --tb=short test_unstructured_pcg.py -k 'prior_capacity or fixed_kde or independent'
pytest -qs --tb=short test_unstructured_pcg.py -k moving_prior
pytest -qs --tb=short test_unstructured_coverage.py test_unstructured_areas.py
```

| FP64 prior | Nodes | PCG iterations | True residual norm | Relative source error |
| --- | --- | ---: | ---: | ---: |
| MLS | moving | 40 | 1.563e−8 | 1.383e−10 |
| MLS | frozen | 40 | 1.765e−9 | 1.605e−11 |
| Graph | moving | 56 | 1.411e−13 | 8.780e−15 |
| Graph | frozen | 38 | 1.569e−8 | 5.759e−11 |

All four comparisons passed the 1e−5 relative prior energy and source
checks, image check with absolute tolerance 1e−7 and derivative checks
at 1e−4 relative tolerance. The moving-grid gradients (shear, log strength)
were (14.81079327, −8.86773548) for MLS and (323.54708249, −11.60703388)
for graph.

The 100×100 FP32 ramp has 10,000 moving lattice anchors, shear 0.01,
unit noise, delta PSF, nsub=1, strength 0.1 for both first-order priors,
widths 32 and chunks of 128. Graph converged in 8 iterations and MLS in
17. Both gradients were finite. Neither forward nor differentiated
lowering contained a 10,000×10,000 tensor. XLA temporary bytes for forward
and differentiated execution were 6,917,024 and 11,125,208 for graph,
9,240,992 and 13,721,440 for MLS. One dense FP32 matrix would require
400,000,000 bytes. These are compiled temporary sizes only. Peak GPU
usage and release-scale qualification remain with ticket 27.

The five CUDA runs passed 10, 9, 12, 1 and 14 cases respectively.
`git merge --no-edit integration/unstructured-source-pixelization` reported
already up to date at `13307db`.
