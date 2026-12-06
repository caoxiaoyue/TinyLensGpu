# Lens-Light-Only Examples

These examples fit foreground galaxy light in the image plane, without fitting
lens mass or background-source light. The sky example also fits a constant
background level.

| Example | Choose it to learn how to... |
| --- | --- |
| [`sersic/`](sersic/) | Fit a single Sersic profile and compare solving the amplitude with NNLS, sampling it directly, or optimizing all free parameters with SciPy. |
| [`sersic_constrained/`](sersic_constrained/) | Constrain the axis ratio `q` and position angle of a Sersic profile. |
| [`sersic_with_sky/`](sersic_with_sky/) | Fit a Sersic profile alongside a constant sky background, with either linear or sampled amplitudes. |
| [`mge/`](mge/) | Fit a multi-Gaussian expansion with shared geometry and linearly solved amplitudes. |
| [`bspline/`](bspline/) | Fit lens light with a B-spline basis and linearly solved coefficients. |

## Run an Example

With TinyLensGpu installed, start from the repository root and enter the
subdirectory for the example you want. For the basic Sersic fit on a fresh checkout:

```bash
cd examples/lens_light_only/sersic
python sim_data.py
python run_model.py
```

All five examples have their own `sim_data.py` and `run_model.py`. Run them from
their example directory so they use its local `data/` and `output/`. Skip
`sim_data.py` if you want to keep existing FITS inputs.

The Sersic and Sersic-with-sky examples also have a `run_model_nonlinear.py`
that samples the amplitudes directly. It writes to the same `output/` as
`run_model.py`, so keep a copy of the first run's results if comparing the two.
The [Sersic SciPy example](sersic/run_model_nonlinear_auto_diff_scipy.py)
uses bounded maximum likelihood instead of posterior sampling, and writes to
`output_auto_diff_scipy/`.
