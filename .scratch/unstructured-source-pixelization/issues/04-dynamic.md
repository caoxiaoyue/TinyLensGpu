# 04: Fit a moving source grid from supplied anchors

**What to build:** Run dense inversion and differentiate the public likelihood while supplied image-plane anchors follow the trial lens. Freeze the projected coordinates for a controlled replay.

**Blocked by:** [02 Reconstruct a fixed scattered source with Cholesky](02-fixed-dense.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 9, 10, 11, 12, 29

- [x] Check SIS positions and mass derivatives against analytic or converged references. Frozen nodes stay fixed while rays move.
- [x] Coincident nodes keep their order and count. Reject conflicting geometry inputs. Parameter-only changes reuse the compiled likelihood.

## Comments

Claimed on `t3/dynamic-source-pixelization` at integration tip `f92b332`.

Implementation `3200bb238f037f58fc86a9de2fe6416596d51fab` adds
`image_plane_anchors` to the dense model and simulator config. Pass a
reference inversion's `result.source_grid` as `fixed_source_grid` to
freeze nodes and areas. Each new mass still traces the rendering rays.

[Regression tests](../../../tests/test_unstructured_dynamic.py) generate
a 4×4 ramp, noise 0.2, delta PSF, nsub=2 and five ordered anchors. They
use an origin-centered SIS, order-zero Wendland interpolation, the
provisional full-node KDE and zero-order metric prior with strength 2.5.
At Einstein radius 0.5 two anchors project to (0.25, 0) with opposite
derivatives. The tests check the ordered analytic positions and Jacobian,
input errors, static-mass design matrix replay and a compiled public
`jax.value_and_grad(model)` executable reused at radii 0.42 and 0.48.
The scalar sampler wrapper `make_likelihood` supplies the finite differences.

At 0.42 the order-zero FP64 CPU reference and frozen replay both yielded log evidence
−7.2716377701. The dynamic and frozen mass gradients were −80.5739124170
and −80.0240214214. Relative errors against centered differences at steps
1e−5 and 5e−6 were below 9e−10 for both fits. Reproduce with the
`test_frozen_replay_isolates_node_motion_in_compiled_evidence_gradient`
fixture at `mls_order=0` and its `value`, `gradient` and `fd` values.

From the checkout without `workspace/`:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd tests
JAX_PLATFORMS=cpu pytest -q --tb=short test_unstructured_dynamic.py
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_dynamic.py test_unstructured_dense.py test_unstructured_result.py test_unstructured_mls.py
JAX_PLATFORMS=cuda pytest -q --tb=short test_unstructured_dynamic.py test_unstructured_dense.py test_unstructured_result.py test_pixelized_replay.py test_dynamic_mixcdf.py
```

Merged integration `6c1d3dd` in `ca5e98b`. Follow-up `c70ec05` exercises
the same gradient and replay checks with linear MLS as well. At this
revision the first two commands passed all 13 CPU and 70 CUDA tests
respectively on the host with RTX 3090 GPU 1. The last command passed
all 94 CUDA cases in a run started before the design matrix replay fix
and ticket 03 merge. It covers square replay and dynamic and fixed MixCDF.
The final integration merge check reported already up to date.
