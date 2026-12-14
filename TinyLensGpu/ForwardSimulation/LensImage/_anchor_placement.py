"""One-time CPU placement on the native image-plane seed region."""

import numpy as np
from scipy.spatial import cKDTree


def uniform_anchors(seed_mask, dpix, count, seed):
    """Approximate a uniform centroidal Voronoi tessellation in pixel units."""
    mask = np.asarray(seed_mask)
    pixels = np.argwhere(~mask)
    if not len(pixels):
        raise ValueError("Automatic placement requires an unmasked source_seed_mask pixel")

    # Equal-area midpoint quadrature, with at least 64 samples per anchor
    # on average even when the budget exceeds the native pixel count.
    side = int(np.ceil(np.sqrt(64 * count / len(pixels))))
    axis = (np.arange(side) + 0.5) / side
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    points = (pixels[:, None, :] + offsets).reshape(-1, 2)

    # Draw once per equal-mass stratum without replacement.
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, len(points), count + 1, dtype=int)
    centers = points[rng.integers(edges[:-1], edges[1:])]
    for _ in range(20):
        labels = cKDTree(centers).query(points)[1]
        sizes = np.bincount(labels, minlength=count)
        moments = np.column_stack(
            [np.bincount(labels, axis, minlength=count) for axis in points.T]
        )
        updated = np.divide(
            moments, sizes[:, None], out=centers.copy(), where=sizes[:, None] > 0
        )
        # A centroid can fall in a hole or between disconnected regions.
        # Project it to the nearest quadrature point in its own cell so
        # two cells cannot select the same replacement.
        excluded = mask[tuple(updated.astype(int).T)]
        if excluded.any():
            members = np.flatnonzero(excluded[labels])
            cells = labels[members]
            distance = np.sum((points[members] - updated[cells]) ** 2, axis=1)
            nearest = np.full(count, np.inf)
            np.minimum.at(nearest, cells, distance)
            ties = members[distance == nearest[cells]]
            chosen = np.full(count, len(points))
            np.minimum.at(chosen, labels[ties], ties)
            updated[excluded] = points[chosen[excluded]]
        if np.array_equal(updated, centers):
            break
        centers = updated

    # Convert native (row, column) to centered physical (x, y).
    return (centers[:, ::-1] - mask.shape[0] / 2) * dpix
