"""Audit issue 29 coverage and reduce raw starts to paired, seed-level results."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mass_study import LIMITS, RADIUS, SLOPE, Case, aggregation_control, design, outcome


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


def summary(rows, best):
    counts = Counter(r["state"] for r in rows)
    stats = {"starts": len(rows)}
    for key in (
        "recovered",
        "miss",
        "stationary",
        "optimizer",
        "coverage",
        "gradient",
        "solver",
        "evidence",
    ):
        stats[key] = counts.pop(key, 0)
    if counts:
        raise ValueError(f"Unclassified failures: {counts}")
    stats["selected"] = len(best)
    stats["success"] = sum(r["state"] == "recovered" for r in best)
    for label, bound in zip(("low", "high"), LIMITS):
        stats[label] = sum(abs(r["strength"] - bound) < 1e-6 for r in best)
        stats[label + "_starts"] = sum(
            abs(r["strength"] - bound) < 1e-6 for r in rows if "strength" in r
        )
    for key, truth, suffix in (("radius", RADIUS, "R"), ("slope", SLOPE, "slope")):
        vals = [r[key] - truth for r in best if r[key] is not None]
        stats["bias_" + suffix] = np.mean(vals) if vals else None
        stats["sd_" + suffix] = np.std(vals, ddof=1) if len(vals) > 1 else None
        stats["mae_" + suffix] = np.mean(np.abs(vals)) if vals else None
    return stats


def contrast(left, right, resolution=False):
    changes = defaultdict(list)
    for key, a in left.items():
        family, scene, side, sigma, seed = key
        if resolution and side != 8:
            continue
        b = right.get((family, scene, 6, sigma, seed) if resolution else key)
        if b is None:
            continue
        for metric in ("score", "truth", "radius", "slope"):
            if a[metric] is None:
                continue
            changes[metric].append((seed, a[metric] - b[metric]))
            if metric in ("radius", "slope"):
                target = RADIUS if metric == "radius" else SLOPE
                delta = abs(a[metric] - target) - abs(b[metric] - target)
                changes["mae_" + metric].append((seed, delta))
    result = {"pairs": len(changes["score"]), "slope_pairs": len(changes["slope"])}
    for metric, pairs in changes.items():
        if pairs:
            result[metric], result[metric + "_se"] = estimate(pairs)
            result[metric + "_abs"] = np.mean([abs(diff) for _, diff in pairs])
    return result


def verify(rows, cases):
    actual = [Case(*(row[key] for key in Case._fields)) for row in rows]
    if Counter(actual) != Counter(cases):
        raise ValueError("Missing, duplicate or unexpected starts")
    for case, row in zip(actual, rows):
        if row["state"] == "coverage":
            assert row["uncovered"] > 0
            continue
        if row["state"] in ("gradient", "solver", "evidence"):
            assert "failed_theta" in row
            continue
        epl = case.family == "EPL"
        start = np.array([RADIUS, SLOPE, 0.0] if epl else [RADIUS, 0.0])
        start += case.sign * np.array([0.05, 0.15, 2.0] if epl else [0.05, 2.0])
        end = np.array(
            [row["radius"]] + ([row["slope"]] if epl else []) + [row["strength"]]
        )
        assert np.isfinite([*end, row["initial"], row["score"], row["truth"]]).all()
        assert LIMITS[0] - 1e-10 <= end[-1] <= LIMITS[1] + 1e-10
        assert row["state"] == outcome(
            start, end, row["score"] - row["initial"], row["status"] == 0
        )


def write_csv(path, records):
    fields = dict.fromkeys(k for row in records for k in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()}
            )


def tables(rows, directory):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = row["method"]
        if name in ("graph", "mls"):
            mode = row["weighting"] if row["rho"] else "off"
            if row.get("control"):
                mode = "fourth"
            name += "-" + row["placement"] + "-" + mode
        key = tuple(row[k] for k in Case._fields[:5])
        groups[name][key].append(row)
    summaries, pairs = [], []
    selected = {}
    for name, group in sorted(groups.items()):
        best = {k: select(v) for k, v in group.items()}
        selected[name] = {k: v for k, v in best.items() if v}
        for axis in ("all", "family", "scene", "side", "sigma"):
            strata = defaultdict(list)
            for key in group:
                strata[
                    key[Case._fields.index(axis)] if axis != "all" else "all"
                ].append(key)
            for value, keys in strata.items():
                starts = [r for k in keys for r in group[k]]
                fits = [best[k] for k in keys if best[k]]
                summaries.append(
                    dict(model=name, axis=axis, value=value, **summary(starts, fits))
                )
    for name, left in selected.items():
        refs = {"resolution": name, "uniform": "uniform", "mix": "mixture_cdf"}
        if "-" in name:
            method, placement, mode = name.split("-")
            if method == "mls":
                refs["prior"] = name.replace("mls", "graph")
            if placement == "brightness":
                refs["placement"] = name.replace("brightness", "uniform")
            if mode != "off":
                refs["luminosity"] = f"{method}-{placement}-off"
            if mode in ("fourth", "node"):
                refs["aggregation"] = f"{method}-{placement}-derivative"
        for label, ref in refs.items():
            if ref not in selected or (ref == name and label != "resolution"):
                continue
            pairs.append(
                dict(
                    model=name,
                    comparison=label,
                    reference=ref,
                    **contrast(left, selected[ref], label == "resolution"),
                )
            )
    write_csv(directory / "summary.csv", summaries)
    write_csv(directory / "pairs.csv", pairs)


def report(directory, source=None):
    directory.mkdir(exist_ok=True)
    archive = directory / "starts.jsonl.gz"
    rows = []
    if source:
        for name in ("SIS", "SIE", "EPL", "control"):
            for line in (source / f"mass29-{name}.jsonl").read_text().splitlines():
                rows.append(json.loads(line) | {"control": name == "control"})
    else:
        with gzip.open(archive, "rt") as stream:
            rows = [json.loads(line) for line in stream]
    for family in ("SIS", "SIE", "EPL"):
        verify(
            [r for r in rows if r["family"] == family and not r["control"]],
            design(family),
        )
    verify([r for r in rows if r["control"]], aggregation_control())
    assert len(rows) == 5184
    tables(rows, directory)
    if source:
        data = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
        archive.write_bytes(gzip.compress(data.encode(), mtime=0))
    for control in (False, True):
        print(
            "control" if control else "main",
            Counter(r["state"] for r in rows if r["control"] == control),
        )


if __name__ == "__main__":
    import sys

    report(Path("mass_results"), Path(sys.argv[1]) if len(sys.argv) > 1 else None)
