"""Smoke checks for the adaptive source qualification record."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def measure(*args):
    output = subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).with_name("adaptive_source_resources.py")),
            "--platform",
            "cpu",
            "--repeats",
            "2",
            *args,
        ],
        text=True,
        stderr=subprocess.PIPE,
        env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
        timeout=240,
    )
    return json.loads(output)


@pytest.mark.performance
def test_batched_dynamic_evidence_matches_dense_with_full_probing():
    row = measure("--grid", "4", "--batch", "2", "--precision", "float64")
    assert row["platform"] == "cpu"
    assert row["converged"] == [True, True]
    assert max(row["iterations"]) > 0
    assert max(row["source_relative_error"]) < 1e-7
    assert max(map(abs, row["score_error"])) < 1e-7
    for stage in ("evaluate", "dense"):
        timing = row[stage]
        assert timing["compile_s"] > 0
        assert len(timing["samples_s"]) == 2
        assert timing["trials_per_s"] > 0
        assert timing["executable_bytes"] > 0


@pytest.mark.performance
def test_failed_trials_are_visible_and_excluded_from_accuracy():
    row = measure("--iterations", "0", "--estimator", "block")
    assert row["converged"] == [False]
    assert row["max_iterations"] == 0
    assert row["score_error"] == row["source_relative_error"] == [None]
    assert row["valid_trials_per_s"] == 0
    for stage in ("mapping", "projection_only", "reconstruct"):
        assert row[stage]["trials_per_s"] > 0
    assert "peak_device_bytes_in_use" in row


@pytest.mark.performance
def test_large_grid_fits_below_one_dense_source_matrix():
    row = measure("--grid", "64", "--estimator", "block")
    assert "dense" not in row
    assert row["evaluate"]["executable_bytes"] < 4 * 64**4
    assert row["valid"] == [True]


@pytest.mark.performance
def test_high_strength_has_double_precision_reference():
    row = measure("--strength", "3700", "--stride", "8", "--steps", "32")
    assert row["valid"] == [True]
    assert abs(row["score_error_vs_f64"][0]) < 0.01
    assert row["source_relative_error_vs_f64"][0] < 0.001


@pytest.mark.performance
def test_gpu_request_rejects_cpu_backend():
    with pytest.raises(subprocess.CalledProcessError) as caught:
        measure("--platform", "gpu")
    assert caught.value.output == ""
    assert "Requested gpu, got" in caught.value.stderr
