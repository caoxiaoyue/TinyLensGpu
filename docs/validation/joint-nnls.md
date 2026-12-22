# Joint NNLS qualification

[User guide and equations](../guides/joint-nnls.md) · [Locked oracle protocol](joint-reference.md)

Linux, GeForce RTX 5080, driver 615.71.09, Python 3.11.14, JAX/jaxlib 0.7.1,
NVRTC 12.8.93, CCCL 12.8.90, Caskade 1.0.0, SciPy 1.17.1, NumPy 2.4.6,
Nautilus 1.0.6. This existing `tinylens_gpu` environment has newer NumPy than
`setup.py` requests. These are not fresh dependency-resolution results.
From the repository root with the package installed:

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
# When CCCL isn't already discoverable, point CUDA_HOME at its include parent.
export JOINT_DATA=$(mktemp -d)
python examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light/sim_data.py --data-dir "$JOINT_DATA"
python benchmarks/joint/nine.py "$JOINT_DATA/nine"
python benchmarks/joint/qualify.py
python benchmarks/joint/grid_cases.py
python benchmarks/joint/stress.py "$JOINT_DATA/stress"
python benchmarks/joint/batch.py
python benchmarks/joint/differentials.py
# Run timing commands on an otherwise idle GPU.
python benchmarks/joint/active.py
python benchmarks/joint/projection.py
python benchmarks/joint/likelihood.py --case matched
```

## Numerical scope

The GPU seed-42 generator reproduced all six consumed FITS arrays exactly.
CPU generation can differ in the last bits. The [nine standard failures](joint-nine.txt)
are EPL + shear, a dynamic 30² MixCDF source and two 20-Gaussian groups.
[Same-design comparisons](joint-oracle.txt) cover two identifiable controls,
the nine problems, coincidence and near-coincidence. Across 13 tests, maximum
absolute compensated score error was 0.000236, half-logdet error 0.000213,
relative source error 7.72e-5 and identifiable amplitude error 5.00e-7
(rounded up). Maximum whitened arc, foreground and total RMS errors were
2.26e-5, 1.97e-5 and 1.20e-5. This isolates solving from ray-tracing error.
See also [directional checks](joint-derivatives.txt) and [grid checks](joint-grids.txt).
The latter pair 20²/30²/40²/50²/60² with 1/10/20/40/64 columns, not a full
Cartesian sweep. Separate public tests cover Gaussian, Sérsic and mixed light.

[Stress log](joint-stress.txt): seeds 981147, 937502, 34692 and 328462 plus
regime index; prior, strength sweep, near-pair, duplicate, weak/upper prior,
edge and near-median. The SHA256 column hashes FP32 proposal bytes in row
order. 49,152 small and 2,560 large proposals passed; 0–2082 source zeros,
maximum scaled KKT 1.991296e-6 and gap 0.00019939346. Routes: 50,774 direct,
902 face corrections, 36 free solves, zero wide solves. These are certificate
checks, not 51,712 independent CPU solves. Re-running after separating the
energy inputs reproduced every stored field bit for bit.

## Synchronized full likelihood

The gate uses [256 frozen FP32 proposals](../../benchmarks/joint/matched.csv)
from the matched double-MGE posterior (weighted draw without replacement,
NumPy seed 4294, historical `final_matched` sample). Only physical parameters
are reused, never solutions or timings. [Injection](../../benchmarks/joint/injection.py)
uses noise seed 40719. The source-only control subtracts known noiseless light
and shares the first nine parameters. All models use identical FP32 source
geometry, ordered projection, 4×4 subpixels, 21×21 PSF and 5024 fitted pixels.
Four warmups, device-resident proposals, random interleaving, synchronization
on every call; median of five per group, then mean across groups. Times are
ms/proposal, excluding compilation, transfer and sampler overhead.

| Batch | Source | Joint | Joint P95 | Joint/s | Joint/source |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.05617 | 2.90604 | 3.04539 | 344 | 1.4133 |
| 4 | 1.56060 | 2.28835 | 2.36260 | 437 | 1.4663 |
| 8 | 1.43232 | 2.10708 | 2.13000 | 475 | 1.4711 |
| 16 | 1.38668 | 2.01270 | 2.02217 | 497 | 1.4515 |

[First pass](joint-before-split.txt) missed 1.5 at batch 8. The [final run](joint-likelihood.txt)
avoids concatenating source and light for energy scoring. Source and block-Schur
were valid for every timing, with zero joint retries. Standard joint FP32 had
**zero valid evaluations** and its raw timings are not speedups. All four means
pass 1.5; none reaches 1.3. No guarantee for hard priors, other devices or tails.
[Projection only](joint-projection.txt) and [solver only](joint-fused.txt) use
separate controls; they must not be added to estimate full likelihood cost.

## Real Nautilus run on simulated SIE data

```bash
run=$(mktemp -d)
cp examples/pix_src_demo/simple/pix_src_lens_light_mge/{sim_data,fit_joint,check_fit}.py "$run/"
JAX_PLATFORMS=cpu python "$run/sim_data.py"
TINYLENS_NLIVE=80 TINYLENS_NEFF=200 python "$run/fit_joint.py"
python "$run/check_fit.py"
```

[Run record](joint-nautilus.txt): CPU seed 42, GPU sampler seed 40719,
40² source, 20 Gaussian columns, `nsub=2`, batches of 64 in chunks of eight.
8,832 calls; 1,283 direct, 6,874 face and 675 free corrections, no exhausted
solves or other invalid scores. Nautilus returned 8,827 rows (ESS 1298.08);
returned rows are not the evaluation counter. Maximum absolute discrepancy
on replaying the eight largest weights was 5.70e-5. The plotted point is the
componentwise posterior median despite the historical `fit_map_visualization.png`
filename. The eight panels show a visible upper-arc residual (overall RMS
1.094 noise units). This checks inference plumbing and component consistency,
not unbiased recovery or convergence across seeds. Sampling was not timed in
isolation. Do not infer throughput from its wall time.
