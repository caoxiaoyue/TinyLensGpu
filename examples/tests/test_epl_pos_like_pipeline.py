"""Regression coverage for the two-stage EPL mock pipeline."""

import gzip
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

from TinyLensGpu.Inference import StagePosterior
from TinyLensGpu.Inference.build_prior import extract_prior_specs


@pytest.fixture(scope="module")
def pipeline(examples_dir):
    path = (
        examples_dir / "pix_src_demo_operator" / "simple" / "pix_src_epl_sh"
        / "fit_lens_src_pos_like_pipe.py"
    )
    spec = importlib.util.spec_from_file_location("epl_pos_like_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stage_a():
    names = [
        "theta_E", "e1_mass", "e2_mass", "center_x_mass", "center_y_mass",
        "gamma1", "gamma2", "center_x_src", "center_y_src",
    ]
    center = np.array([1.1, 0.12, -0.08, 0.03, -0.04, 0.07, -0.05, 0.16, 0.11])
    offsets = np.array([0.01, 0.06, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    samples = np.stack((center - offsets, center, center + offsets))
    return StagePosterior(samples, np.array([0.2, 0.6, 0.2]), names)


@pytest.fixture
def image_data():
    image = np.zeros((16, 16), dtype=np.float32)
    noise = np.ones_like(image)
    psf = np.ones((1, 1), dtype=np.float32)
    mask = np.zeros_like(image, dtype=bool)
    return image, noise, psf, mask


def test_stage_a_is_sie_plus_linear_mge_with_broad_priors(pipeline, image_data):
    from TinyLensGpu.PhysicalModel import SIE, Shear

    model = pipeline.build_stage_a(*image_data)
    assert isinstance(model.phys_model.lens_mass[0], SIE)
    assert isinstance(model.phys_model.lens_mass[1], Shear)
    assert len(model.phys_model.source_light) == 12
    assert not model.phys_model.lens_light
    assert model.use_linear
    assert model.sim_obj.solver_type == "nnls"
    specs = {spec.name: spec for spec in extract_prior_specs(model)}
    assert len(specs) == 11
    assert all(spec.prior_type == "uniform" for spec in specs.values())
    assert specs["theta_E"].settings == (0.3, 3.0)
    assert specs["center_x_src"].settings == (-1.0, 1.0)
    for component in model.phys_model.source_light:
        assert float(component.flux.value) == 1.0
        assert not component.flux.dynamic


def test_stage_b_transfers_broadened_gaussians_and_keeps_slope_broad(
    pipeline, stage_a, image_data, monkeypatch,
):
    monkeypatch.setenv("TINYLENS_SOURCE_INTERPOLATION", "cubic_hermite")
    positions = np.array([[-0.9, -0.4], [0.8, 0.7]])
    model, source, pos_like = pipeline.build_stage_b(stage_a, *image_data, positions)
    specs = {spec.name: spec for spec in extract_prior_specs(model)}
    assert specs["gamma"].prior_type == "uniform"
    assert specs["gamma"].settings == (1.2, 2.8)
    for old_name, new_name, kind, attr in (
        ("theta_E", "theta_E", "EPL", "theta_E"),
        ("e1_mass", "e1", "EPL", "e1"),
        ("e2_mass", "e2", "EPL", "e2"),
        ("center_x_mass", "center_x", "EPL", "center_x"),
        ("center_y_mass", "center_y", "EPL", "center_y"),
        ("gamma1", "gamma1", "Shear", "gamma1"),
        ("gamma2", "gamma2", "Shear", "gamma2"),
    ):
        spec = specs[new_name]
        assert spec.prior_type == "gaussian"
        np.testing.assert_allclose(spec.settings, stage_a.conservative_sigma(old_name, kind, attr))
    assert source.interpolation == "cubic_hermite"
    np.testing.assert_allclose(pos_like["positions"], positions)
    assert pos_like["threshold_arcsec"] == 0.3


def test_positions_are_predicted_from_stage_a_not_mock_truth(pipeline, stage_a, monkeypatch):
    seen = {}

    class FakeSolver:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def solve_image_positions(self):
            return np.array([[-0.8, -0.5], [0.9, 0.7]]), None

    monkeypatch.setattr(pipeline, "PointSourceProbModel", FakeSolver)
    positions = pipeline.positions_from_stage_a(stage_a)
    med = stage_a.medians()
    mass, shear = seen["phys_model"].lens_mass
    assert float(mass.theta_E.value) == pytest.approx(med["theta_E"])
    assert float(mass.e1.value) == pytest.approx(med["e1_mass"])
    assert float(shear.gamma2.value) == pytest.approx(med["gamma2"])
    assert seen["source_x"] == pytest.approx(med["center_x_src"])
    assert seen["source_y"] == pytest.approx(med["center_y_src"])
    assert positions.shape == (2, 2)

    monkeypatch.setattr(FakeSolver, "solve_image_positions", lambda self: (np.zeros((1, 2)), None))
    with pytest.raises(RuntimeError, match="at least two"):
        pipeline.positions_from_stage_a(stage_a)


def test_stage_checkpoint_preserves_weighted_posterior(pipeline, stage_a, tmp_path):
    path = tmp_path / "stage_a.pkl.gz"
    pipeline.save_stage(stage_a, path)
    with gzip.open(path, "rb") as stream:
        payload = pickle.load(stream)
    np.testing.assert_allclose(payload["samples"], stage_a.samples)
    np.testing.assert_allclose(payload["weights"], stage_a.weights)
    assert payload["param_names"] == stage_a.param_names
    assert (tmp_path / "stage_a.csv").is_file()
