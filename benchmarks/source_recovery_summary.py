"""Validate retained runs and print the issue 28 comparisons."""

import csv
import sys
from collections import Counter
from itertools import product

import numpy as np

from source_recovery import LENSES, METHODS, SCENES, VARIANTS


def replay(args, row):
    """Check selected strength against a fresh, unbatched public evaluation."""
    import jax
    import jax.numpy as jnp

    from source_recovery import MASK, SX, SY, build, mock, truth

    scene, lens, sigma, seed, side, method = args
    signal, light = mock(scene, lens)
    ref = signal + np.random.default_rng(seed).normal(size=signal.shape) * sigma
    image = ref + light
    model = build(image, sigma, ref, lens, side, method)
    theta = jnp.asarray([0.56, np.log(10) * row["log10_strength"]])
    result = jax.jit(model.evaluate)(theta)
    z, valid = result.evaluate_source(SX, SY)
    assert valid.all()
    target = truth(scene, SX, SY)
    measured = [
        result.log_evidence,
        result.lens_amplitudes[0],
        np.linalg.norm(z - target) / np.linalg.norm(target),
        np.sqrt(
            np.mean(((np.asarray(result.model_image) - image)[~MASK] / sigma) ** 2)
        ),
    ]
    expected = [row[k] for k in ("evidence", "lens_flux", "nrmse", "residual")]
    np.testing.assert_allclose(measured, expected, atol=1e-7, rtol=1e-8)


def read(path):
    rows = {}
    with open(path) as stream:
        for row in csv.DictReader(stream):
            key = tuple(
                row.pop(k)
                for k in ("variant", "scene", "lens", "sigma", "seed", "side", "method")
            )
            assert key not in rows, key
            status = row.pop("status")
            data = {k: float(v) for k, v in row.items() if v}
            assert np.isfinite(list(data.values())).all(), key
            if status == "ok":
                assert data["ms"] > 0 and data["nrmse"] >= 0
                assert (key[1] == "pair") == ("bridge_bias" in data)
                assert -3 <= data["log10_strength"] <= 5
            else:
                assert status in ("coverage", "grid", "evidence", "query")
            rows[key] = {"status": status, **data}
    return rows


def report(label, rows):
    valid = [r for r in rows if r["status"] == "ok"]
    fail = Counter(r["status"] for r in rows if r["status"] != "ok")
    print(label, len(valid), dict(fail), end=" ")
    if not valid:
        print()
        return
    for metric in (
        "nrmse",
        "residual",
        "flux_bias",
        "local_bias",
        "peak_bias",
        "offset",
        "bridge_bias",
        "ms",
    ):
        x = [r[metric] for r in valid if metric in r]
        if x:
            print(f"{np.median(x):.4f}", end=" ")
        else:
            print("-", end=" ")
    print("clip", sum(r["log10_strength"] in (-3, 5) for r in valid))


def paired(label, pairs):
    """Retain scene, lens, noise level and seed pairing for every contrast."""
    if not pairs:
        print(label, "no matches")
        return

    def changes(metric):
        return np.array([a[metric] - b[metric] for _, a, b in pairs])

    delta = changes("nrmse")
    seed_medians = [
        np.median([a["nrmse"] - b["nrmse"] for s, a, b in pairs if s == seed])
        for seed in sorted({s for s, _, _ in pairs})
    ]
    print(
        label,
        len(pairs),
        np.round(np.percentile(delta, [16, 50, 84]), 4),
        "seed",
        np.round(seed_medians, 4),
        "time ratio",
        round(float(np.median([a["ms"] / b["ms"] for _, a, b in pairs])), 3),
        "dlogZ",
        round(float(np.median(changes("evidence"))), 2),
    )


def summarize(rows):
    scenes = list(product(SCENES, LENSES, ("0.015", "0.04"), ("41", "42", "43")))
    base = {
        ("base", *case, n, m) for case, n, m in product(scenes, ("12", "18"), METHODS)
    }
    controls = {
        (v, s, "epl", "0.015", seed, "12", m)
        for v, s, seed, m in product(
            list(VARIANTS)[1:], SCENES, ("41", "42", "43"), METHODS[4:]
        )
    }
    assert rows.keys() == base | controls
    print("valid failures NRMSE residual flux local peak offset bridge ms clipping")
    for n, m in product(("12", "18"), METHODS):
        report((n, m), [rows[("base", *case, n, m)] for case in scenes])
    print("Paired noise fields: mean and standard error of field means")
    for n, m in product(("12", "18"), METHODS):
        print(n, m, end=" ")
        for metric in ("nrmse", "flux_bias", "local_bias", "peak_bias", "bridge_bias"):
            means = []
            for seed in ("41", "42", "43"):
                values = [
                    abs(r[metric])
                    for k, r in rows.items()
                    if k in base and k[4] == seed and k[-2:] == (n, m) and metric in r
                ]
                if values:
                    means.append(np.mean(values))
            if len(means) == 3:
                print(
                    f"{metric} {np.mean(means):.4f}±{np.std(means, ddof=1) / np.sqrt(3):.4f}",
                    end=" ",
                )
        print()
    for axis in (1, 2, 3):
        for value, m in product(sorted({k[axis] for k in base}), METHODS):
            report(
                (value, m),
                [
                    r
                    for k, r in rows.items()
                    if k in base and k[axis] == value and k[-1] == m
                ],
            )
    for v, m in product(VARIANTS, METHODS[4:]):
        report(
            (v, m),
            [
                r
                for k, r in rows.items()
                if k[0] == v and k[2:4] == ("epl", "0.015") and k[-2:] == ("12", m)
            ],
        )
    print("paired differences A minus B, p16 p50 p84")

    def compare(a, b, metric=None, tolerance=None):
        matches = []
        for case in scenes:
            x, y = (rows[("base", *case, *pair)] for pair in (a, b))
            if x["status"] != "ok" or y["status"] != "ok":
                continue
            if metric and max(x[metric], y[metric]) > tolerance * min(
                x[metric], y[metric]
            ):
                continue
            matches.append((case[-1], x, y))
        paired((a, b, metric), matches)

    for m in METHODS:
        compare(("18", m), ("12", m))
    for n in ("12", "18"):
        for m in METHODS[2:]:
            for ref in METHODS[:2]:
                compare((n, m), (n, ref))
                compare((n, m), (n, ref), "nrmse", 1.1)
        for p in ("uniform", "brightness"):
            compare((n, p + "_mls"), (n, p + "_graph"), "ms", 1.2)
    for v, m in product(list(VARIANTS)[1:], METHODS[4:]):
        pairs = []
        for key in sorted(controls):
            if key[0] == v and key[-1] == m:
                a, b = rows[key], rows[("base", *key[1:])]
                if a["status"] == b["status"] == "ok":
                    pairs.append((key[4], a, b))
        paired((v, m, "vs base"), pairs)


def runtime_matches(rows, extra):
    cases = list(product(SCENES, ("epl",), ("0.015",), ("41", "42", "43")))
    assert extra.keys() == {
        ("runtime", *case, n, m)
        for case, n, m in product(cases, ("24", "30"), METHODS[:2])
    }
    for side, larger in (("12", "24"), ("18", "30")):
        for ref in METHODS[:2]:
            report(
                (larger, ref),
                [extra[("runtime", *case, larger, ref)] for case in cases],
            )
            for method in METHODS[2:]:
                pairs = []
                for case in cases:
                    a = rows[("base", *case, side, method)]
                    b = extra[("runtime", *case, larger, ref)]
                    if a["status"] == b["status"] == "ok" and max(
                        a["ms"], b["ms"]
                    ) <= 1.25 * min(a["ms"], b["ms"]):
                        pairs.append((case[-1], a, b))
                paired((side, method, larger, ref), pairs)


if __name__ == "__main__":
    rows = read(sys.argv[1])
    summarize(rows)
    runtime_matches(rows, read(sys.argv[2]))
    if "--replay" in sys.argv:
        import jax

        with jax.experimental.enable_x64():
            for m in METHODS:
                key = ("base", "pair", "epl", "0.04", "43", "12", m)
                replay(("pair", "epl", 0.04, 43, 12, m), rows[key])
                print("replayed", m)
