"""Small end-to-end controls for the paired source benchmark."""

import jax
import pytest

from source_recovery import recover


@pytest.mark.parametrize("method", ["uniform", "mixture_cdf", "brightness_graph"])
def test_resolves_the_extended_source(method):
    with jax.experimental.enable_x64():
        row = recover("extended", "sis", 0.015, 41, 12, method)
    assert row["status"] == "ok"
    assert row["nrmse"] < 0.4
    assert abs(row["flux_bias"]) < 0.2
    assert 0.75 < row["residual"] < 2


def test_bridge_and_inadequate_support():
    args = ("pair", "epl", 0.015, 41, 12, "brightness_graph")
    with jax.experimental.enable_x64():
        row = recover(*args)
        failed = recover(*args, bandwidth_scale=0.1)
    assert row["status"] == "ok"
    assert row["bridge_truth"] > 0
    assert row["bridge_flux"] > 0
    assert failed["status"] == "coverage" and failed["missing"] > 0
