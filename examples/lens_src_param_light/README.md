# Lens + Source Examples with Parametric Light

These examples jointly fit lens mass, foreground lens light, and lensed
background-source light. They represent light with analytic profiles or basis
functions rather than fitting source-plane pixels. For pixelized source
reconstruction, see [`pix_src_demo/`](../pix_src_demo/) and
[`pix_src_demo_operator/`](../pix_src_demo_operator/).

| Example | Choose it to learn how to... | Fitting entry point |
| --- | --- | --- |
| [`sersic/`](sersic/) | Fit SIE plus external shear with Sersic profiles for both lens and source light. | `run_model.py` |
| [`sersic_magnitude/`](sersic_magnitude/) | Sample the magnitudes of the Sersic profiles directly instead of solving for intensities. | `run_model_nonlinear.py` |
| [`mge/`](mge/) | Fit both light distributions with multi-Gaussian expansions. | `run_model_cpu.py` or `run_model_gpu.py` |
| [`bspline/`](bspline/) | Fit both light distributions with B-spline basis functions. | `run_model.py` |
| [`multiband/`](multiband/) | Fit `g/r/i` bands jointly, with either shared light shapes or GALFITM-style wavelength evolution. | `run_model.py` or `run_model_galfitm.py` |

## Run an Example

With TinyLensGpu installed, enter the example subdirectory before running its
scripts. From the repository root, on a fresh checkout:

```bash
cd examples/lens_src_param_light/sersic
python sim_data.py
python run_model.py
```

Every subdirectory has its own `sim_data.py` and local `data/` and `output/`
paths. Skip `sim_data.py` if you want to keep existing FITS inputs.

- `sersic/` also provides `run_model_nonlinear.py`, which samples the light
  amplitudes directly and writes to the same `output/` as `run_model.py`.
  Its `run_model_nonlinear_auto_diff_scipy.py` optimizes instead of sampling
  and writes to `output_auto_diff_scipy/`.
- `mge/` provides CPU and GPU samplers as well as SciPy and Optax optimization
  variants. See the [MGE example README](mge/README.md) for details.

## Multi-Band Inputs

In `multiband/`, pair `sim_data.py` with `run_model.py`, and
`sim_data_galfitm.py` with `run_model_galfitm.py`. The GALFITM pair uses
`data/galfitm/` and `output/galfitm/`, separate from the standard run.
