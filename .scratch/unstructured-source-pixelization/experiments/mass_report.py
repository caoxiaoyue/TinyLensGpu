"""Audit issue 29 coverage and reduce raw starts to paired, seed-level results."""

from collections import defaultdict
import numpy as np


def select(rows):
    return max(
        (r for r in rows if r["state"] in ("miss", "recovered")),
        key=lambda r: r["score"],
        default=None,
    )


def estimate(pairs):
    seeds = defaultdict(list)
    for seed, delta in pairs:
        seeds[seed].append(delta)
    means = [np.mean(values) for values in seeds.values()]
    return np.mean(means), np.std(means, ddof=1) / np.sqrt(len(means))
