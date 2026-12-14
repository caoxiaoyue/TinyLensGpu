# Integrated regressions

[Commands](README.md) · [Core](core.txt) · [Examples](examples.txt) · [Benchmarks](benchmarks.txt)

The manifests record initial runs during development, before the fixes
and environment rechecks below. Core includes 94 modules. The operator
inference and SLQ partitions replace their interrupted file runs, with
64 and 153 items respectively. Names prefixed with 1 or 3 indicate the
device. All three suites used distinct processes in a local clone without
the disposable experiment directory. PYTHONPATH pointed to that clone.
Python 3.11.18, pytest 9.2.0, NumPy 1.26.4, JAX and jaxlib 0.7.1.
Shared CPU load affects compilation and small timing comparisons.

| Suite | Passed | Failed | Errors | Skipped | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Core | 2,252 | 42 | 0 | 21 | 0 |
| Examples | 323 | 108 | 40 | 0 | 9 |
| Benchmarks | 24 | 3 | 0 | 0 | 0 |

## Core

All 281 tests across the 20 unstructured modules passed. The following
rechecks distinguish the failures in the manifest.

* The four linked-rho fits raised while serializing a Caskade parameter.
  Snapshot its resolved value in context. Repeating the dependency and
  evidence-floor checks passed all nine. The square geometry rejection
  now tests the record and legacy bounding box independently. This
  recheck passed. Six GMG tests injected stencils through an obsolete
  import. Patching the current uniform stencil provider preserves the
  support-mask and dtype tests. All six passed. One zero-order test
  supplied a removed argument to the regularization helper and passed
  after correcting the call.
* Host callbacks need the CPU backend registered alongside CUDA. This
  fixed the remaining adapt-image evidence callback, both coarse-floor
  failures and three Schur callback failures. With x64 enabled, the
  cached GMG, multiband transformed coordinates and Gaussian prior
  kernel checks also passed. Two chromatic overlap cases were sensitive
  to the run. A source difference 5.3e-10 exceeded 1e-10 and a three-step
  primary solve failed during combined overflow. Both passed isolated
  CUDA rechecks. Do not assume deterministic pass rates for these cases.
* The following **18 failures reproduced on pre-feature commit 59f656f**
  under CUDA. Three joint PNPG FP32 batched scores failed across SLQ,
  block and overlap. Explicit FP32 overlap promoted to FP64. The Sérsic
  second-order Schur gradient and a masked KKT cancellation guard failed.
  Three potential-correction tests missed amplitude or true-residual
  targets. Six SLQ tests expected cyclic reduction without a QR fallback,
  two missed common precision-scale invariance and the 128² prior-dominated
  FP32 comparison differed by 0.06424 against tolerance 0.05.
  No thresholds or solvers were changed to suppress these failures.
* The SLQ vmap compilation and execution took 156.4 seconds under CPU
  contention. It passed the unchanged 90-second phase limit in isolation.
  After the memory change all 24 scattered SLQ and spatial-block cases
  and the four workflow cases passed again.
* The optional lenstronomy comparisons initially skipped. Installing
  1.14.3 into a temporary target and enabling x64 gave 28/32 passes
  including the 11 ordinary mass tests. The same four elliptical
  multipole comparisons failed on both trees.

## Examples and benchmarks

The dedicated out-of-scope workflow was excluded and nine shared cases
deselected. After a combined collection error the 40 selected modules
ran separately. The four scattered example workflows passed. The square
plotting fixture missed a required source builder in its extracted code.
Including it passed all 31 tests. The four subhalo checks passed in x64.
All 15 mask-tool checks passed with IPython 8.37 and Matplotlib 3.10.8
in temporary targets. Initially IPython was missing and Matplotlib 3.11.2
did not accept the old widget call.

The remaining 103 failures and 40 errors (39 setup and one collection)
depend on the absent examples/potential_correction tree, including
J0946 imports and filesystem assertions. That tree was removed in
653c894 and absent from 59f656f. The L-BFGS resource audit and
scientific64 fixed-image benchmark also failed importing it. Restoring
those workflows is outside this change. Component scaling initially
measured 47.34 ms for five and 46.36 ms for ten components. It passed
an isolated rerun. These rechecks are separate from the initial counts.
