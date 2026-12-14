"""Issue 26. Print the run list, or audit its JSON lines on stdin."""

import json
import sys

import numpy as np


def jobs():
    for case in [
        "boundary",
        "stationary",
        "positive",
        "rho",
        "rhoweak",
        "rhostable",
        "eplgraph",
        "eplmls",
        "eplgraphweak",
        "eplmlsweak",
    ] + [
        kind + method + suffix
        for kind in ("source", "joint", "positive")
        for method in ("graph", "mls")
        for suffix in ("", "wide")
    ]:
        yield case, "dense"
        yield case, "full"
        if case in ("sourcegraph", "jointgraph", "sourcemls", "jointmls"):
            yield case, "default"
        if case in ("sourcemls", "jointmls"):
            yield case, "low"
        if case == "positivemls":
            yield case, "short"
            yield case, "repeat"


def relative(a, b):
    return np.abs(a - b) / np.abs(b)


def metrics(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b), np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def report(ref, trial, dense):
    g = np.array(ref["ad"], float)
    p = np.array(trial["ad"], float)
    exact = np.array(dense["ad"], float)
    np.testing.assert_allclose(ref["theta"], trial["theta"], rtol=1e-7)
    np.testing.assert_array_equal(ref["theta"], dense["theta"])
    if not np.isfinite(g).all() or ref["score"] <= -1e10:
        return "INVALID64", "INVALID32" if not np.isfinite(p).all() else "UNPAIRED"
    informative = np.abs(g) > 1e-7
    if ref["case"] == "stationary":
        assert not informative[0]
    else:
        assert informative.all()
    assert ref["score"] + ref["delta"] > -1e10
    assert len(ref["fd"]) == (
        7 if ref["case"] == "positivemls" and ref["backend"] == "full" else 4
    )
    fd = np.array(ref["fd"])
    # Select a common adjacent step pair by the differences alone, before
    # comparing either estimate to AD. Keep every stencil in the raw file.
    drift = np.max(relative(fd[1:, informative], fd[:-1, informative]), axis=1)
    i = np.argmin(drift)
    pair = fd[i : i + 2]
    err = relative(g[informative], pair[:, informative]).max(axis=0)
    norm = max(metrics(f, g)[0] for f in pair)
    near = np.abs(pair[:, ~informative] - g[~informative]).max(initial=0)
    ok = (
        max(drift[i], max(err), norm) < 1e-4
        and near < 1e-7
        and not ref.get("invalid_stencils")
        and ref["active"] == dense["active"]
    )
    bias = metrics(g, exact)
    print("  FD", i, "drift", drift[i], "relative", err, "norm", norm, "near_abs", near)
    print(
        "  vs dense64",
        ref["score"] - dense["score"],
        ref["delta"] - dense["delta"],
        g - exact,
        *bias,
    )
    a = "PASS" if ok else "FAIL"
    if not np.isfinite(p).all() or trial["score"] <= -1e10:
        return a, "INVALID32"
    if trial["active"] != ref["active"]:
        return a, "ACTIVE_CHANGE"
    if trial["score"] + trial["delta"] <= -1e10:
        print("  invalid shifted FP32 score")
    diff = relative(p[informative], g[informative])
    norm, cos = metrics(p[informative], g[informative])
    print(
        "  FP32 relative",
        diff,
        "near_abs",
        abs(p[~informative] - g[~informative]),
        "median",
        np.median(diff),
        "norm",
        norm,
        "cos",
        cos,
    )
    return a, "PASS" if np.median(diff) < 0.01 and cos > 0.999 else "FAIL"


def audit():
    groups = {}
    for line in sys.stdin:
        r = json.loads(line)
        k = r["case"], r["backend"], r["bits"]
        groups.setdefault(k, []).append(r)
    assert set(groups) == {(c, b, t) for c, b in jobs() for t in (64, 32)}
    failed = []
    # Report every stress run even when checking the conditioned suite.
    conditioned = {
        "positive",
        "stationary",
        "boundary",
        "rhostable",
        "eplgraph",
        "eplmls",
    }
    counts = {"conditioned": 0, "stress": 0}
    for c, b in jobs():
        refs = groups[c, b, 64]
        tests = groups[c, b, 32]
        assert len(refs) == len(tests) == (7 if c == "boundary" else 1)
        for ref, trial, dense in zip(refs, tests, groups[c, "dense", 64], strict=True):
            print(c, b, ref["theta"][0])
            status = report(ref, trial, dense)
            suite = (
                "conditioned" if c in conditioned or c.endswith("wide") else "stress"
            )
            counts[suite] += 1
            print("RESULT", c, b, *status, suite)
            if status != ("PASS", "PASS"):
                failed.append((c, b, status, suite))
    print("Counts", counts, "Unqualified", failed)
    if sys.argv[1:] == ["--conditioned"]:
        return any(item[-1] == "conditioned" for item in failed)
    return bool(failed)


if __name__ == "__main__":
    np.set_printoptions(precision=6, linewidth=180)
    if sys.argv[1:] == ["--jobs"]:
        for item in jobs():
            print(*item)
    else:
        sys.exit(audit())
