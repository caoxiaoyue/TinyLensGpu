"""Issue 29 reproduction checks, separate from maintained library tests."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp
import mass_study as study


@pytest.mark.parametrize("method", ["uniform", "mixture_cdf", "graph", "mls"])
def test_reused_likelihood_matches_fresh_epl_fit(method):
    with jax.experimental.enable_x64():
        first = study.build("EPL", "extended", 6, 0.02, 29, method, "uniform")
        placement = "brightness" if method in ("graph", "mls") else "uniform"
        other = study.build("EPL", "pair", 6, 0.05, 30, method, placement)
        theta = jnp.array([0.53, 2.03, 0.7, 1.5])
        expected = jax.jit(jax.value_and_grad(other))(theta)
        actual = study.compile_fit(first)(theta, *study.inputs(other))
        assert expected[0] > -1e10
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-7)


def test_stationary_and_displaced_wrong_optima_are_not_recoveries():
    start = np.array([0.5, 1.9, 0.0])
    assert study.outcome(start, start, 0.0, True) == "stationary"
    assert study.outcome(start, np.array([0.55, 1.9, 2.0]), 10.0, True) == "miss"
    assert study.outcome(start, np.array([0.55, 2.08, 2.0]), 10.0, False) == "optimizer"
    assert study.outcome(start, np.array([0.55, 2.08, 2.0]), 10.0, True) == "recovered"


def test_bounded_mass_fit_records_reference_and_improvement():
    with jax.experimental.enable_x64():
        model = study.build("SIS", "extended", 6, 0.02, 29, "uniform", "uniform")
        row = study.fit(model, study.compile_fit(model), "SIS", 0.0, -1)
        assert row["state"] in ("miss", "recovered")
        assert row["score"] > row["initial"]
        assert np.isfinite(row["truth"])
        assert study.LIMITS[0] <= row["strength"] <= study.LIMITS[1]


def test_full_design_has_matched_observations():
    rows = list(study.design("EPL"))
    assert len(rows) == 6 * 2 * 2 * 3 * 2 * (6 + 4 + 4)
    assert len(set(rows)) == len(rows)


def test_aggregation_control_only_changes_mls_derivative_participation():
    baseline = [
        c
        for c in study.design("EPL")
        if c.method == "mls" and c.weighting == "derivative" and c.rho > 0
    ]
    assert list(study.aggregation_control()) == baseline


def test_paired_errors_use_best_score_not_nearest_truth_and_cluster_by_seed():
    import mass_report as report

    best = report.select(
        [
            dict(state="stationary", score=20, radius=0.54),
            dict(state="recovered", score=10, radius=0.55),
            dict(state="miss", score=15, radius=0.59),
        ]
    )
    assert best["radius"] == 0.59
    # Two independent seeds, means 1 and 3. Repeats don't shrink the SE.
    assert report.estimate([(29, 0.0), (29, 2.0), (30, 3.0), (30, 3.0)]) == (2.0, 1.0)


def test_brightness_pilot_covers_sis_at_injected_radius():
    with jax.experimental.enable_x64():
        model = study.build("SIS", "extended", 6, 0.02, 30, "graph", "brightness")
        assert (
            jax.jit(model.grid_diagnostics)(jnp.array([0.55, 0.0, 1.5]))[
                "uncovered_rays"
            ]
            == 0
        )
