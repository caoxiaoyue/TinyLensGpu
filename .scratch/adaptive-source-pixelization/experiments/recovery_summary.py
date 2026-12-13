"""Reduce paired qualification rows without pooling dependent noise fields."""

import csv
from pathlib import Path

import numpy as np


def check_pairs():
    # Two draws at one truth. Pair by identifier even if resolutions are shuffled.
    rows = [
        dict(seed=seed, truth=2.0, n=n, gamma=g, peak=1.0, flux=1.0, dark=0.0, rms=1.0)
        for seed, n, g in [(1, 8, 1.9), (2, 12, 2.3), (2, 8, 2.2), (1, 12, 1.9)]
    ]
    m = summarize(rows)
    np.testing.assert_allclose(
        [m["bias"], m["rmse"], m["drift"], m["drift_se"]],
        [0.1, np.sqrt(0.05), 0.05, 0.05],
    )


def summarize(rows):
    pairs = {}
    for row in rows:
        key = row["seed"], row["truth"]
        pair = pairs.setdefault(key, {})
        assert row["n"] not in pair
        pair[row["n"]] = row
    assert all(set(p) == {8, 12} for p in pairs.values())
    fine = [p[12] for p in pairs.values()]
    err = np.array([r["gamma"] - r["truth"] for r in fine])
    drift = np.array([p[12]["gamma"] - p[8]["gamma"] for p in pairs.values()])
    seeds = np.array([s for s, _ in pairs])

    def se(x):
        means = [x[seeds == s].mean() for s in np.unique(seeds)]
        return np.std(means, ddof=1) / np.sqrt(len(means)) if len(means) > 1 else ""

    return dict(
        bias=err.mean(),
        bias_se=se(err),
        rmse=np.sqrt(np.mean(err**2)),
        drift=drift.mean(),
        drift_se=se(drift),
        abs_drift=np.abs(drift).mean(),
        **{k: np.mean([r[k] for r in fine]) for k in ("peak", "flux", "dark", "rms")}
    )


if __name__ == "__main__":
    check_pairs()
    path = Path(__file__).with_name("qualification.csv")
    with path.open() as stream:
        rows = [
            {k: v if k in ("variant", "group") else float(v) for k, v in r.items()}
            for r in csv.DictReader(stream)
        ]
    groups = {}
    for row in rows:
        for truth in (row["truth"], "all"):
            groups.setdefault((row["variant"], row["group"], truth), []).append(row)
    import sys

    writer = csv.writer(sys.stdout, lineterminator="\n")
    for index, ((variant, group, truth), data) in enumerate(groups.items()):
        m = summarize(data)
        if index == 0:
            writer.writerow(["variant", "group", "truth", *m])
        writer.writerow(
            [
                variant,
                group,
                truth,
                *[round(x, 5) if x != "" else "" for x in m.values()],
            ]
        )
