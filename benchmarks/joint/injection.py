"""Controlled double-MGE injection on the maintained ideal EPL arc."""
from pathlib import Path
import os
import numpy as np
from scipy.optimize import nnls  # type: ignore[import-untyped]
import epl_mock as model
from epl_mock import jax, fits, EX

GEOM = dict(
    e1_g1=0.025, e2_g1=0.055, e1_g2=0.18, e2_g2=-0.045, cx_lens=0.0, cy_lens=0.0
)


def injected_amplitudes():
    # Fit a *radial template* (not the observation) once to set a realistic
    # total brightness and radial range, then split into two elliptical groups.
    widths = np.geomspace(0.01, 3.0, 20)
    r = np.geomspace(0.0125, 3.0, 400)
    rr = np.exp(-7.669 * (r**0.25 - 1.0))
    g = np.exp(-0.5 * (r[:, None] / widths) ** 2) / (2.0 * np.pi * widths**2)
    a = nnls(g / rr[:, None], np.ones_like(r))[0]
    f = 0.18 + 0.64 / (1 + (widths / 0.45) ** 1.5)
    return np.r_[f * a, (1.0 - f) * a]


def mock(seed=40719):
    m = model.build()
    a = np.asarray(jax.jit(m.matrices)(m.point(**GEOM))[0])[:, 900:]
    folder = Path(os.environ.get('JOINT_DATA', EX / 'data'))
    im, noise, _, mask = model.u.read_data(folder)
    arc = np.asarray(fits.getdata(folder / "arc_ideal.fits"), float)
    x = injected_amplitudes()
    lens = np.zeros_like(im, dtype=float)
    lens[~mask] = a.astype(float) @ x
    return redraw(dict(arc=arc, lens=lens, amplitudes=x, mask=mask, noise=noise), seed)


def redraw(base, seed):
    """Keep every noiseless pixel and every noise scale fixed across draws."""
    mask = base["mask"]
    rng = np.random.default_rng(seed)
    image = base["arc"] + base["lens"]
    image[~mask] += rng.normal(size=(~mask).sum()) * np.asarray(
        base["noise"][~mask], float
    )
    return dict(base, image=image.astype("f"), seed=seed)


