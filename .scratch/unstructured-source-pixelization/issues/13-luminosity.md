# 13: Control sampling and luminosity priors independently

**What to build:** Fit dense models with derivative or node weighting independently of placement. Retain reference projection controls, envelopes, explicit strength priors and rho.

**Blocked by:** [06 Fit bright knots without losing faint arcs](06-brightness.md), [12 Compare first-order priors on matched reconstructions](12-compare-priors.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 21, 22, 23

- [x] Exercise all four placement and prior combinations with shared and separate images. At zero rho recover uniform regularization.
- [x] Compare multi-node strength aggregation during support changes against the geometric-mean principle. Validate prior action, normalization and derivatives on both candidates.

## Comments

Claimed on `t3/luminosity-pixelization` from integration `13307db`.

Implementation `d55936a` adds dense luminosity weighting and keeps the
physical derivative weights on the sparse [graph](../../../TinyLensGpu/utils/inversion/graph_energy.py)
and [MLS](../../../TinyLensGpu/utils/inversion/mls_energy.py) rows.
Merge `256ba44` incorporates ticket 15 at `03f620b`. Unstructured PCG
rejects enabled luminosity weighting until ticket 18 connects it.

[Regressions and reproduction inputs](../../../tests/test_unstructured_luminosity.py)
use FP64, a 4×4 ramp from 0 to 1.5, noise 0.2, pixel scale 0.4,
delta PSF, nsub=1, nine nodes, CVT seed 41, linear MLS bandwidth 5,
regularization bandwidth 8, damping 0.001 and strength 2.5. At zero
shear compare uniform and brightness placement with the ramp as seed.
Use the ramp or its vertical reflection for regularization. Native
projection squares signed stencil weights and uses the Hermite coverage
offset 1e−4. An explicit projection size uses a uniform bilinear raster
spanning the nodes and fitted rays. A separate four-per-axis projection
onto nine fixed nodes checks pow1 against bilinear sampling of the ramp.

Log evidence with the asinh envelope, rounded to four decimals. Rho zero
reproduces the fit without luminosity weighting for either reference and
both weighting rules. The last four columns use rho 2. The same placement
retains identical nodes across these changes.

| Prior | Placement | Rho 0 | Node shared | Node separate | Derivative shared | Derivative separate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Zero | Uniform | −0.7829 | 0.4441 | −0.5879 | 0.4441 | −0.5879 |
| Zero | Brightness | −2.7411 | −1.8753 | −2.5825 | −1.8753 | −2.5825 |
| Graph | Uniform | −2.2811 | −0.6767 | −9.0017 | −4.0548 | −4.0661 |
| Graph | Brightness | −1.0587 | 1.2160 | −3.9733 | −2.3714 | −1.4863 |
| MLS | Uniform | −2.3296 | −0.7054 | −8.1013 | −3.9573 | −3.7409 |
| MLS | Brightness | −1.4425 | 0.8380 | −3.8107 | −2.3434 | −1.5111 |

The [explicit incidence](../../../tests/test_unstructured_graph.py) and
[full plane fit](../../../tests/test_unstructured_mls_energy.py) references
check the physical precision. Node weighting applies the amplitude factors
on both sides. Derivative weighting takes the geometric mean of local
strengths, with equal participation for a pair. MLS uses the squared
norm of each node's two slope coefficients as its participation, normalized
within the fit. This preserves rotation invariance and removes departing
nodes smoothly. Damping always uses each node's own strength. The tests
compare source coefficients at 1e−9 relative and absolute tolerance and
both log determinants at 1e−8 absolute after subtracting twice the sum of
log amplitude factors to express them in solve coordinates.

For five nodes with strengths (1, 4, 2, 3, 100), move the final node from
x=1−h to 1+h across the origin's unit support. Frobenius changes in
precision at h=1e−3, 1e−5 and 1e−7 were 0.20825, 0.0020825 and 0.000020825
for MLS and 0.23848, 0.0023848 and 0.000023848 for graph. Equal participation
of every in-support MLS node instead gave 4.931, 4.955 and 4.955. Check
local action and matrix to 1e−9, log determinant to 1e−8, and the derivative
of energy minus log determinant at the crossing against explicit centered
differences. CPU reverse mode initially disagreed exactly at the boundary.
Saving the fixed-width regularization indices during rematerialization
keeps the forward ordering in the backward pass.

The compiled public likelihood checks shear (0.13, 0.05) varying its first
component, log strength and rho with brightness placement. They retain a
user uniform log-strength prior [−3, 7] and separately check calibrated
bounds log(1e−3) to log(1e5). Centered steps 1e−5 and 5e−6 target 1e−4
relative error. These small controls do not establish recovery or select
release defaults.

Reproduce from the prepared checkout without `workspace/`. GPU runs used
RTX 3090 device 0. Run each command separately.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -q --tb=short test_unstructured_{dense,graph,mls_energy,brightness}.py test_dynamic_mixcdf.py::test_projection_preserves_mixcdf_imaging_and_zero_strength test_dynamic_mixcdf.py::test_mixcdf_projection_uses_unit_coordinates_and_tracks_shear test_pixelized_inversion.py::test_diagnostics_adaptive_regularization_scale
JAX_PLATFORMS=cpu pytest -qs --tb=short test_unstructured_luminosity.py
pytest -qs --tb=short test_unstructured_luminosity.py -k 'not native'
pytest -qs --tb=short test_unstructured_sparse.py::test_large_grid_and_rays_fit_local_storage_in_forward_and_reverse test_unstructured_pcg.py::test_large_moving_pcg_forward_and_gradient_fit_local_storage test_unstructured_pcg.py::test_pcg_matches_cholesky_and_reports_true_residual
JAX_PLATFORMS=cpu pytest -qs --tb=short test_unstructured_luminosity.py test_unstructured_pcg.py::test_pcg_matches_cholesky_and_reports_true_residual
pytest -qs --tb=short test_unstructured_luminosity.py -k changing
```

The first CUDA regression run passed 77 checks. It started before the
regularization index fix. With that fix and before merging ticket 15,
the full CPU suite for this ticket passed 16 checks and the focused
CUDA run passed 10. Maximum relative likelihood gradient errors were
below 2.83e−7 on CPU and 1.41e−7 on GPU. The four CUDA storage and
reconstruction tests at that revision passed. Compiled reverse-mode
temporary storage was 24,231,088 bytes for 10,000 nodes and 70,000
rays and 8,254,152 bytes for 10,000-node zero-order PCG.

After the merge, `7e7c8ba` checks weighted sparse diagonals against the
same explicit systems at every crossing step. The final two commands
passed all 22 CPU and both CUDA checks. The six unweighted PCG comparisons
include moving and frozen zero-order, graph and MLS priors and had relative
source error below 5.23e−9. Final `git merge --no-edit integration/unstructured-source-pixelization`
reported already up to date at `03f620b`.
