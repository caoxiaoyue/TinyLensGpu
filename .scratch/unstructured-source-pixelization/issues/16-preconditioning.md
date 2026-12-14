# 16: Compare spatial block Jacobi with Jacobi

**What to build:** Allow a source-only solve to use spatial blocks and report convergence as node density and lens parameters vary.

**Blocked by:** [15 Run both first-order priors through PCG](15-operator-priors.md)

**Status:** ready-for-agent
**State:** resolved

[Specification](../spec.md) · User stories 25, 39

- [x] Show both preconditioners reach the same physical solution and gradients at matched tolerance, including across regrouping.
- [x] Measure iterations, memory and synchronized cost on paired configurations. Record limitations for ill-conditioned cases.

## Comments

Claimed on `t3/pixelization-preconditioning` from integration `03f620b`.

Implementation `752a020`, integration merge `3fa5956` through issue 13
(`00f7e9a`) and verification refinements `b772cb9`. Jacobi remains the
default. Use `preconditioner_type="block"` and a positive `block_size`
(nodes per block, default 10) for spatial block Jacobi. Each proposal
sorts current source coordinates in Morton order at a common scale,
preserving the native coefficient order outside the preconditioner.
The [block assembly](../../../TinyLensGpu/utils/inversion/spatial_blocks.py)
sums repeated PSF and subpixel contributions within each row. Graph
blocks keep the full degree and MLS blocks include both slope components.
The last group has independent identity padding. Only the numerical
factor gets an eight-machine-epsilon shift times the largest physical
diagonal in its group. The forward and adjoint equations retain the
physical curvature. Storage for factors scales as node count times
block size, so keep the size fixed as resolution increases.

Reproduce from the repository root without `workspace/` on GPU 2.

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda
cd tests
pytest -qs test_unstructured_preconditioning.py test_unstructured_pcg.py -k 'spatial_blocks or one_small_block or invalid_block_size or failed_pcg or zero_rhs' --tb=short
pytest -qs test_unstructured_preconditioning.py 'test_matrix_free_source.py::test_source_system[False-metric_energy-uniform-derivative-1]' --tb=short
cd ../benchmarks
for side in 24 40; do
    for method in jacobi block; do
        python unstructured_preconditioning.py "$side" "$method"
    done
done
```

The [FP64 reconstruction checks](../../../tests/test_unstructured_preconditioning.py)
use issue 15's 4×4 ramp, 56 anchors, asymmetric PSF, mask, varying noise,
nsub=2, strength 25 and PCG relative tolerance 1e−9. With nine nodes
per block, changing shear from (0.05109, 0.05) to (0.05111, 0.05)
changes group membership. Check both proposals against Jacobi for
zero order, graph and MLS. The physical objective is the squared
whitened residual plus prior energy, evaluated as sᵀAs + dᵀC⁻¹(d−2Fs)
with F the unwhitened response here. Differentiate the sum of squared
source and model pixels with respect to shear and log strength, as in
issue 15. A separate frozen-grid check fits the entire tiny reference
in one block to expose any missing off-diagonal terms.

The [paired benchmark](../../../benchmarks/unstructured_preconditioning.py)
uses a 32×32 unit-spaced FP32 ramp with unit noise, full fit and support,
delta PSF and nsub=1. Place 24² or 40² regular image anchors over the
same field and trace them with shear (γ₁, 0.05). Use linear interpolation,
graph prior, damping 0.001, both bandwidth scales 3, widths 48, chunks
of 128, PCG tolerance 1e−5, limit 400 and blocks of 16. Each density
and method runs in a fresh process. Reuse one compiled reconstruction
across proposals, warm each once and report the median of nine calls
synchronized on the complete result. Peak memory is the JAX allocator
high-water mark including setup and diagnostics for that process.

CUDA runs passed 13 and 11 checks respectively, with overlapping cases.
All six moving comparisons met source and gradient tolerances of 1e−5
relative with absolute allowances of 1e−7 and 1e−8. Physical objectives
agreed to better than 1e−10 relative. At γ₁=0.05111 the objectives were
20.45490853 (zero order), 21.83290418 (graph) and 28.82197574 (MLS).
Graph shear gradients were 291.17122646 and 291.17122644, and both log
strength derivatives rounded to −12.51926877. All three frozen references
met the true residual criterion in one iteration.

RTX 3090, JAX 0.7.1. All 12 benchmark configurations converged. Each
pair below gives Jacobi followed by spatial block Jacobi.

| Nodes | γ₁ | Strength | Iterations | Median ms | True residual norms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 576 | 0.01 | 0.1 | 11 / 10 | 5.89 / 6.04 | 1.76e−4 / 1.00e−4 |
| 576 | 0.22 | 0.1 | 11 / 11 | 5.82 / 5.97 | 1.61e−4 / 7.36e−5 |
| 576 | 0.22 | 1e−6 | 44 / 53 | 11.84 / 12.36 | 2.19e−4 / 1.20e−4 |
| 1600 | 0.01 | 0.1 | 8 / 7 | 9.36 / 9.07 | 1.13e−4 / 4.58e−5 |
| 1600 | 0.22 | 0.1 | 20 / 80 | 12.02 / 28.47 | 1.43e−4 / 1.03e−4 |
| 1600 | 0.22 | 1e−6 | 28 / 313 | 13.68 / 80.39 | 1.36e−4 / 6.93e−5 |

| Nodes | Compile s | XLA temporary bytes | Peak allocated bytes |
| ---: | ---: | ---: | ---: |
| 576 | 4.84 / 5.23 | 1816752 / 1225136 | 2082816 / 2082816 |
| 1600 | 4.99 / 5.91 | 2241200 / 2078384 | 4410112 / 2294272 |

Keep Jacobi as the starting choice. With 1600 coefficients for 1024
data points the data term has a null space. Weak regularization leaves
poorly constrained directions, and local blocks omit coupling across
groups. At the larger shear the weak-prior block solve consumed 313
of 400 iterations. A small residual alone cannot establish coefficient
or gradient accuracy in such ill-conditioned fits. Timing and memory
are specific to this small graph reconstruction and allocator history.
Release-scale evidence and gradient qualification remain separate.

Final integration merge check reported already up to date at `00f7e9a`.
