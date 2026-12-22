"""Check a completed local CUDA MGE run, without re-running Nautilus."""
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits  # type: ignore[import-untyped]
from PIL import Image


def check(root: Path):
    data, out = root / 'data', root / 'output'
    assert (out / 'fit_results.pkl.gz').stat().st_size > 0
    with np.load(out / 'fit_scores.npz') as run:
        samples, weights = run['samples'], run['weights']
        names, log_z = run['names'].tolist(), float(run['log_z'])
    assert np.isfinite(log_z) and np.isfinite(samples).all()
    assert (weights >= 0).all() and np.isclose(weights.sum(), 1)
    np.testing.assert_allclose(np.loadtxt(out / 'fit_samples.csv', delimiter=','), samples)
    with (out / 'fit_summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [row['parameter'] for row in rows] == names
    for row in rows:
        assert float(row['lower']) <= float(row['median']) <= float(row['upper'])
    with np.load(out / 'fit_scores.npz') as run:
        assert run['routes'].sum() >= len(samples) > 0
        assert np.isfinite(run['scores'][weights > 0]).all()
        print('seed', run['seed'], 'routes', run['routes'], 'failures', run['failures'])
    active = ~np.asarray(fits.getdata(data / 'mask.fits'), dtype=bool)
    image = np.asarray(fits.getdata(data / 'image.fits'), dtype='f')
    noise = np.asarray(fits.getdata(data / 'noise.fits'), dtype='f')
    with np.load(out / 'fit_components.npz') as products:
        assert np.all(products['amplitudes'] >= 0)
        arc, lens, model, resid = (products[k][active] for k in
                                   ('source', 'foreground', 'total', 'residual'))
        assert np.isfinite(resid).all() and arc.max() > 0 and lens.max() > 0
        np.testing.assert_allclose(arc + lens, model, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose((image[active] - model) / noise[active],
                                   resid, rtol=2e-5, atol=2e-5)
        print('samples', len(samples), 'ESS', 1 / (weights @ weights), 'logZ', log_z,
              'residual RMS', np.sqrt(np.mean(resid**2)))
    assert (out / 'source_record.pkl').stat().st_size > 0
    with Image.open(out / 'fit_map_visualization.png') as panel:
        print('plot', panel.size)
        panel.verify()


if __name__ == '__main__':
    check(Path(__file__).resolve().parent)
