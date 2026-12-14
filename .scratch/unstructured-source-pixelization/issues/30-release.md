# 30: Select defaults and qualify the integrated release

**What to build:** Select defaults from convergence, scientific recovery and resource evidence. Publish the supported API, calibrated settings, limitations and migration guidance.

**Blocked by:** [26 Qualify end-to-end gradient accuracy](26-gradients.md), [27 Qualify GPU memory and runtime](27-gpu.md), [28 Measure source reconstruction quality](28-source-recovery.md), [29 Measure lens mass bias and optimizer reliability](29-mass-recovery.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 2, 23, 31, 37, 38, 39

- [x] Record decisions on placement, support, area, damping, prior, weighting, strength, preconditioning, probes and capacities. Expose only a qualified first-order default. Report unresolved failures if neither candidate qualifies.
- [x] Rerun the agreed numerical, scientific and GPU gates with shipped defaults. Verify old and new core, example and benchmark suites in separate processes in an isolated copy without disposable experiments.

## Comments

Claimed on `t3/release-source-pixelization` from integration `1ba12bb9`.

Resolved the qualification decision under the explicit no-winner fallback.
Neither first-order candidate qualifies. Keep both experimental and
require an explicit choice. No physical damping or prior bounds changed.
The parent specification remains for coordinator review.

Implementation `f3c64bd`, `65e1e71`, `e6b8b29`, `9292bad`, `3f70631`
and `8875b5c`. Documentation and evidence `487b06e` and `7999a58`.
Integration remained at `1ba12bb9` on the final merge check.

* [API and migration](../../../docs/guides/unstructured-source.md)
  and [decision record](../../../docs/validation/unstructured-release.md)
  include settings, resource limits and unresolved numerical failures.
* [Exact commands and data](../experiments/release/README.md) include
  fresh gradient, source and mass fits. The conditioned audit passed
  36/36. The full audit exited 1 with 21 stress failures. Neither FP32
  operator met the default-setting gradient target. Coverage, clipping
  and EPL bias prevent prior selection.
* `python benchmarks/unstructured_resources.py 2048 --defaults` passed
  on one 24 GiB RTX 3090 with memory fraction 0.92 and explicit graph.
  MLS failed at 400 iterations. The narrow 4096² stress test passed
  with fraction 0.94. Earlier allocation failures are retained.
* [Separate pytest suites and rechecks](../experiments/release/suites.md)
  include 281 passing unstructured core cases and four passing demo
  cases. The broader suites remain red on reproduced legacy failures
  and missing example dependencies. No assertion tolerances were relaxed.
  In a fresh clone without disposable experiments the guide example
  and `cd tests && pytest -q test_repository_boundaries.py` passed.
  All retained compressed records and report links were checked.

### Post-30 review

Implementation `e6ef8ec` on `t3/fix-unstructured-pixelization` started from
integration `d7d5b71`. The [review verification](../experiments/release/review.md)
records both review axes, independent suite runs, resource measurements
and gradient limitations. The prior qualification decision is unchanged.
