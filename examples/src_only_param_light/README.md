# Source-Only Image Fitting with Parametric Light

Both examples fit the same SIE plus shear lens mass and Sersic source light,
without lens light. They use the same data, priors, sampler, and model
construction. The second adds a position-likelihood constraint.

From this directory:

```bash
python sim_data.py             # Skip if you already have the FITS inputs
python run_model.py
python run_model_poslike.py
```

Both scripts read `data/image.fits`, `data/noise.fits`, and `data/psf.fits`
relative to this directory. Results are written separately to
`output/image_only/` and `output/poslike/`; rerunning a mode overwrites that
mode's existing results. The two image-plane positions are defined in
`source_config.py`, and the position-likelihood threshold is set in
`run_model.py`.

If the input files do not exist, `python sim_data.py` generates mock data.
Alternatively, `python sim_data_poslike.py` generates the same kind of mock
data and displays the two constrained positions. Both simulation commands
overwrite the FITS files in `data/`, and each run draws new random noise.
