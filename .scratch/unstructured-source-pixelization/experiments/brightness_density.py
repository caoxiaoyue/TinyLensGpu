"""Compare Lloyd objectives on the same points and initial sites, in pixel units."""

import numpy as np

from TinyLensGpu.ForwardSimulation.LensImage._anchor_placement import (
    _quadrature,
    _relax,
)


def compare(count):
    image = np.zeros((20, 20))
    image[4:8, 2:6] = image[12:16, 14:18] = 5
    image[9:11, :] = 0.5
    target = 0.2 / image.size + 0.8 * image**2 / np.sum(image**2)
    mask = np.zeros_like(image, dtype=bool)
    points, centers, corrected = _quadrature(
        np.argwhere(~mask), target.ravel(), count, seed=41
    )
    pixels = tuple(points.astype(int).T)
    samples = np.zeros_like(image)
    np.add.at(samples, pixels, 1)
    raw = target[pixels] / samples[pixels]
    expected = np.array([target[image == level].sum() for level in (5, 0.5, 0)])
    print(count, "target fractions (knots, arc, background)", expected)
    for name, mass in (("raw", raw), ("squared", corrected)):
        xy = _relax(points, centers, mass, mask, dpix=1)
        values = image[tuple(np.floor(xy[:, ::-1] + 10).astype(int).T)]
        counts = np.array([np.sum(values == level) for level in (5, 0.5, 0)])
        print(name, counts, "total variation", abs(counts / count - expected).sum() / 2)


if __name__ == "__main__":
    for budget in (101, 401, 1601):
        compare(budget)
