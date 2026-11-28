"""Example-support stage-cache re-plotting tests for SLQ producer settings."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, SIE
from TinyLensGpu.example_support.pixelized_stage_cache import (
    plot_cached_pixelized_stage,
)


def _make_slq_model_factory():
    npix, dpix = 16, 0.1
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r2 = cx**2 + cy**2
    py, px = np.indices((5, 5)) - 2.0
    psf = np.exp(-0.5 * (px**2 + py**2))
    psf = (psf / psf.sum()).astype(np.float32)
    image = np.exp(-0.5 * ((np.sqrt(r2) - 0.5) / 0.12) ** 2).astype(np.float32)
    noise = np.full((npix, npix), 0.05, dtype=np.float32)
    mask = np.sqrt(r2) > 0.75

    sie = SIE(theta_E=ParamU("theta_E", 0.5), e1=0.05, e2=-0.02, center_x=0.0, center_y=0.0)
    sie.theta_E.to_dynamic()
    src = PixelizedSourceModel(n=8, log_lambda_reg=-2.0)
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    bbox = (-0.5, 0.5, -0.5, 0.5)

    def make_model(evidence_logdet="slq", evidence_block_size=10, **kwargs):
        return PixelizedImageProbModelOperator(
            image,
            noise,
            psf,
            dpix,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            evidence_logdet=evidence_logdet,
            evidence_block_size=evidence_block_size,
            **kwargs,
        )

    return make_model


@pytest.mark.unit
def test_plot_cached_pixelized_stage_rebuilds_with_saved_slq_config(tmp_path, capsys):
    """Missing stage plot rebuilds with saved SLQ settings and rejects silent drops."""
    make_model = _make_slq_model_factory()
    current = make_model(slq_probing_stride=4, slq_lanczos_steps=12, slq_seed=42)
    package = {
        "reference_provenance": {
            "producer_evidence_logdet": "slq",
            "producer_evidence_block_size": 10,
            "producer_evidence_slq": {
                "probing_stride": 3,
                "lanczos_steps": 8,
                "seed": 7,
            },
        }
    }
    plotted = []

    def fake_plot(tag, lkl, medians, names, path):
        plotted.append(
            (lkl.evidence_logdet, lkl.slq_probing_stride, lkl.slq_lanczos_steps, lkl.slq_seed)
        )
        with open(path, "wb") as f:
            f.write(b"png")

    plot_cached_pixelized_stage(
        fake_plot,
        tmp_path,
        "m1",
        current,
        {"theta_E": 0.5},
        ["theta_E"],
        producer=(package, make_model),
    )
    assert (tmp_path / "stage_m1_model.png").exists()
    assert plotted == [("slq", 3, 8, 7)]

    # A legacy builder that cannot accept saved SLQ kwargs must report failure
    # rather than silently plotting with mismatched SLQ settings.
    plotted.clear()
    (tmp_path / "stage_m1_model.png").unlink()

    def legacy_build(*, evidence_logdet="overlap", evidence_block_size=10):
        return make_model(
            evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
        )

    plot_cached_pixelized_stage(
        fake_plot,
        tmp_path,
        "m1",
        current,
        {"theta_E": 0.5},
        ["theta_E"],
        producer=(package, legacy_build),
    )
    assert not (tmp_path / "stage_m1_model.png").exists()
    assert plotted == []
    assert "re-plotting failed" in capsys.readouterr().out

    # A builder that accepts **kwargs but ignores them must also be rejected.
    def ignoring_build(*, evidence_logdet="overlap", evidence_block_size=10, **_ignored):
        return make_model(
            evidence_logdet=evidence_logdet, evidence_block_size=evidence_block_size,
        )

    plot_cached_pixelized_stage(
        fake_plot,
        tmp_path,
        "m1",
        current,
        {"theta_E": 0.5},
        ["theta_E"],
        producer=(package, ignoring_build),
    )
    assert not (tmp_path / "stage_m1_model.png").exists()
    assert plotted == []
    assert "did not preserve saved SLQ settings" in capsys.readouterr().out

    # A builder that ignores evidence_logdet and returns an overlap model (which
    # still carries default slq_* attributes = (4, 12, 42)) must be rejected.
    default_slq_package = {
        "reference_provenance": {
            "producer_evidence_logdet": "slq",
            "producer_evidence_block_size": 10,
            "producer_evidence_slq": {
                "probing_stride": 4,
                "lanczos_steps": 12,
                "seed": 42,
            },
        }
    }
    current_overlap = make_model(evidence_logdet="overlap", evidence_block_size=10)

    def wrong_method_build(**_ignored):
        return make_model(evidence_logdet="overlap", evidence_block_size=10)

    plot_cached_pixelized_stage(
        fake_plot,
        tmp_path,
        "m1",
        current_overlap,
        {"theta_E": 0.5},
        ["theta_E"],
        producer=(default_slq_package, wrong_method_build),
    )
    assert not (tmp_path / "stage_m1_model.png").exists()
    assert plotted == []
    assert "did not preserve saved evidence method" in capsys.readouterr().out

    # An overlap producer whose builder ignores evidence_block_size must also fail.
    overlap_package = {
        "reference_provenance": {
            "producer_evidence_logdet": "overlap",
            "producer_evidence_block_size": 6,
            "producer_evidence_slq": None,
        }
    }

    def wrong_tile_build(**_ignored):
        return make_model(evidence_logdet="overlap", evidence_block_size=10)

    plot_cached_pixelized_stage(
        fake_plot,
        tmp_path,
        "m1",
        current,
        {"theta_E": 0.5},
        ["theta_E"],
        producer=(overlap_package, wrong_tile_build),
    )
    assert not (tmp_path / "stage_m1_model.png").exists()
    assert plotted == []
    assert "did not preserve saved overlap block size" in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="incomplete-missing"),
        pytest.param({"producer_evidence_slq": 42}, id="incomplete-non-dict"),
        pytest.param(
            {"producer_evidence_slq": {"probing_stride": 3}}, id="incomplete-partial",
        ),
        pytest.param(
            {"producer_evidence_slq": {"probing_stride": 3, "lanczos_steps": 8, "seed": None}},
            id="incomplete-none-field",
        ),
        pytest.param(
            {"producer_evidence_slq": {"probing_stride": 3, "lanczos_steps": 8, "seed": True}},
            id="incomplete-bool-field",
        ),
    ],
)
def test_plot_cached_stage_incomplete_slq_settings_rejected(tmp_path, capsys, fields):
    """Missing/invalid saved SLQ settings must abort re-plotting, never fall back to defaults."""
    provenance = {
        "producer_evidence_logdet": "slq",
        "producer_evidence_block_size": 10,
        **fields,
    }
    package = {"reference_provenance": provenance}

    likelihood = SimpleNamespace(
        evidence_logdet="slq",
        evidence_block_size=10,
        slq_probing_stride=4,
        slq_lanczos_steps=12,
        slq_seed=42,
    )
    calls = {"build": 0, "plot": 0}

    def recording_build(**kwargs):
        calls["build"] += 1
        return likelihood

    def recording_plot(tag, lkl, medians, names, path):
        calls["plot"] += 1
        with open(path, "wb") as f:
            f.write(b"png")

    plot_cached_pixelized_stage(
        recording_plot,
        tmp_path,
        "m1",
        likelihood,
        {"theta_E": 0.5},
        ["theta_E"],
        producer=(package, recording_build),
    )
    assert calls == {"build": 0, "plot": 0}
    assert not (tmp_path / "stage_m1_model.png").exists()
    assert "saved SLQ settings" in capsys.readouterr().out
