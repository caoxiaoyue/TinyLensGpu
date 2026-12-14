"""One-time CPU placement on the native image-plane seed region."""

import numpy as np
from scipy.spatial import cKDTree


def _values(data, mask, name):
    if data is None:
        raise ValueError(f"Placement requires {name}")
    array = np.asarray(data)
    if array.shape != mask.shape or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and match the native image shape")
    values = array[~mask].astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite on eligible pixels")
    return values


def _target(sim, config, mask):
    n = np.count_nonzero(~mask)
    uniform = np.full(n, 1 / n)
    if config.placement == "uniform":
        return uniform
    if config.placement == "custom":
        weights = _values(sim.source_seed_weights, mask, "source_seed_weights")
        if np.any(weights < 0):
            raise ValueError("source_seed_weights must be nonnegative")
    else:
        image = sim.source_seed_image
        if image is None:
            image = sim.adapt_image
        signal = _values(image, mask, "source_seed_image or adapt_image")
        with np.errstate(over="ignore"):
            if config.placement == "snr":
                noise = _values(sim.noise_map, mask, "noise_map")
                if np.any(noise <= 0):
                    raise ValueError("noise_map must be positive")
                signal = signal / noise - config.snr_threshold
            weights = np.maximum(signal, 0) ** config.power
        if not np.isfinite(weights).all():
            raise ValueError("Placement weights must be finite")
    if config.mixing_fraction == 0 or np.ptp(weights) == 0:
        return uniform
    weights /= weights.max()
    alpha = config.mixing_fraction
    return (1 - alpha) * uniform + alpha * weights / weights.sum()


def automatic_anchors(sim, count, config):
    """Approximate the requested anchor density in native pixel units."""
    mask = np.asarray(sim.source_seed_mask)
    if mask.all():
        raise ValueError("Automatic placement requires an unmasked source_seed_mask pixel")
    target = _target(sim, config, mask)
    # Exclude zero-density pixels even when a centroid straddles a gap.
    mask = mask.copy()
    mask[~mask] = target == 0
    target = target[target > 0]
    points, centers, mass = _quadrature(np.argwhere(~mask), target, count, config.seed)
    return _relax(points, centers, mass, mask, sim.dpix)


def _quadrature(pixels, target, count, seed):

    rng = np.random.default_rng(seed)
    if np.ptp(target) == 0:
        # Keep the original uniform quadrature and seeded ordering.
        side = int(np.ceil(np.sqrt(64 * count / len(pixels))))
        axis = (np.arange(side) + 0.5) / side
        offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        points = (pixels[:, None, :] + offsets).reshape(-1, 2)
        edges = np.linspace(0, len(points), count + 1, dtype=int)
        centers = points[rng.integers(edges[:-1], edges[1:])]
        return points, centers, np.ones(len(points))

    # Refine each pixel in proportion to expected occupancy so a single
    # bright pixel can host the entire budget without duplicate samples.
    sides = np.ceil(np.sqrt(64 * count * target)).astype(int)
    sizes = sides**2
    starts = np.cumsum(sizes) - sizes
    index = np.repeat(np.arange(len(pixels)), sizes)
    local = np.arange(len(index)) - starts[index]
    side = sides[index]
    offsets = np.column_stack((local // side, local % side))
    points = pixels[index] + (offsets + 0.5) / side[:, None]

    # Jitter within each stratum, leaving a gap wider than one sample
    # (at most 1/64 of a stratum) to keep initial sites distinct.
    cdf = np.cumsum((target / sizes)[index])
    draws = (np.arange(count) + rng.uniform(0.05, 0.95, count)) * (cdf[-1] / count)
    centers = points[np.searchsorted(cdf, draws)]
    # In 2D squared-distance CVT the limiting site density scales
    # as sqrt(objective density). Divide by samples per unit area.
    mass = (target**2 / sizes)[index]
    return points, centers, mass


def _relax(points, centers, mass, mask, dpix):
    count = len(centers)
    for _ in range(20):
        labels = cKDTree(centers).query(points)[1]
        sizes = np.bincount(labels, mass, minlength=count)
        moments = np.column_stack(
            [np.bincount(labels, mass * axis, minlength=count) for axis in points.T]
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
