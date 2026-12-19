"""Reproduce the original mask-only prior for experiments 02–04, not the demo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import euclid_slam_pipe as pipe
import numpy as np


class ArcPositionPrior:
    """Select a row by width, then a valid column and continuous pixel offsets."""

    def __init__(self, arc_mask, fit_mask, dpix):
        allowed = ~(np.asarray(arc_mask, bool) | np.asarray(fit_mask, bool))
        if not allowed.any():
            raise ValueError('Empty perturber search area')
        self.shape = allowed.shape
        self.dpix = dpix
        self.columns = np.nonzero(allowed)[1]
        self.counts = allowed.sum(axis=1)
        self.ends = np.cumsum(self.counts)
        self.area = float(len(self.columns) * dpix**2)
        hy, hx = np.asarray(self.shape) * dpix / 2
        self.x_bounds = (-hx, hx)
        self.y_bounds = (-hy, hy)
        self.metadata = dict(kind='uniform_arc_area_v1', mask=pipe.array_fingerprint(allowed),
                             area_arcsec2=self.area)

    def coordinates(self, u, v):
        ny, nx = self.shape
        total = float(len(self.columns))
        y = np.minimum(np.asarray(v, float) * total, np.nextafter(total, 0.0))
        row = np.searchsorted(self.ends, y, side='right')
        width = self.counts[row]
        start = self.ends[row] - width
        x = np.minimum(np.asarray(u, float) * width, np.nextafter(width.astype(float), 0.0))
        index = x.astype(int)
        col = self.columns[start + index]
        return ((col + (x - index) - nx / 2) * self.dpix,
                (row + (y - start) / width - ny / 2) * self.dpix)

    def prior_wrapper(self, prior, names):
        ix, iy = (names.index(name) for name in pipe.POSITION_NAMES)

        def transform(u):
            theta = np.array(prior(u), dtype=float, copy=True)
            theta[..., ix], theta[..., iy] = self.coordinates(u[..., ix], u[..., iy])
            return theta

        return transform

    def draw(self, ax):
        """The existing cyan contour already outlines the full search support."""


if __name__ == '__main__':
    pipe.main(position_factory=ArcPositionPrior)
