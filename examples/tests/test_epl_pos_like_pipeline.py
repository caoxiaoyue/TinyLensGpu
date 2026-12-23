"""Regression coverage for the two-stage EPL mock pipeline."""

# pyright: reportGeneralTypeIssues=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false, reportIndexIssue=false, reportAttributeAccessIssue=false, reportAssignmentType=false, reportReturnType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# mypy: ignore-errors

import gzip
import importlib
import importlib.util
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from TinyLensGpu.Inference import StagePosterior
from TinyLensGpu.Inference.build_prior import extract_prior_specs


@pytest.fixture(scope="module")
def modules(examples_dir):
    folder = examples_dir / "pix_src_demo_operator" / "simple" / "pix_src_epl_sh"
    sys.path.insert(0, str(folder))
    try:
        utils = importlib.import_module("epl_sh_utils")
        spec = importlib.util.spec_from_file_location(
            "epl_pos_like_pipeline", folder / "fit_lens_src_pos_like_pipe.py",
        )
        assert spec is not None and spec.loader is not None
        pipeline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pipeline)
        yield utils, pipeline
    finally:
        sys.path.remove(str(folder))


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


def test_snr_seed_is_an_annulus_inside_data_mask_and_ignores_islands(modules):
    utils, _ = modules
    coords = (np.arange(41) - 20) * 0.1
    x, y = np.meshgrid(coords, coords)
    radius = np.hypot(x, y)
    data_mask = radius > 1.8
    signal = np.where((radius > 0.7) & (radius < 1.0), 5.0, 0.0)
    signal[20, 37] = 20.0
    arc_mask, bounds = utils.annular_source_seed(signal, np.ones_like(signal), data_mask, dpix=0.1)
    assert arc_mask[20, 20]
    assert not arc_mask[20, 28]
    assert arc_mask[20, 37]
    assert np.all(arc_mask[data_mask])
    assert 0.4 < bounds[0] < 0.7
    assert 1.0 < bounds[1] < 1.4
    with pytest.raises(ValueError, match="No arc seed"):
        utils.annular_source_seed(np.zeros_like(signal), np.ones_like(signal), data_mask, dpix=0.1)


def test_stage_a_builds_a_joint_nnls_model(modules, image_data):
    from TinyLensGpu.PhysicalModel import SIE, Shear

    utils, _ = modules
    model = utils.build_stage_a(*image_data)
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
    modules, stage_a, image_data, monkeypatch,
):
    utils, _ = modules
    monkeypatch.setenv("TINYLENS_SOURCE_INTERPOLATION", "cubic_hermite")
    image, noise, psf, mask = image_data
    positions = np.array([[-0.9, -0.4], [0.8, 0.7]])
    model, source, pos_like = utils.build_joint(
        image, noise, psf, mask, mask, positions, stage=stage_a,
    )
    specs = {spec.name: spec for spec in extract_prior_specs(model)}
    assert model.solver_type == "pcg"
    assert model.preconditioner_type == "gmg"
    assert model.evidence_logdet == "block"
    assert model.block_size == 10
    assert source.n == 40
    assert source.source_grid_type == "uniform"
    assert not model.phys_model.lens_light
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


def test_positions_are_predicted_from_stage_a_not_mock_truth(modules, stage_a, monkeypatch):
    utils, _ = modules
    seen = {}

    class FakeSolver:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def solve_image_positions(self):
            return np.array([[-0.8, -0.5], [0.9, 0.7]]), None

    monkeypatch.setattr(utils, "PointSourceProbModel", FakeSolver)
    positions = utils.stage_a_positions(stage_a)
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
        utils.stage_a_positions(stage_a)


def test_stage_checkpoint_preserves_weighted_posterior(modules, stage_a, tmp_path):
    utils, _ = modules
    path = tmp_path / "stage_a.pkl.gz"
    utils.save_stage(stage_a, path)
    with gzip.open(path, "rb") as stream:
        payload = pickle.load(stream)  # pi-lens-ignore: python-insecure-deserialization

    np.testing.assert_allclose(payload["samples"], stage_a.samples)
    np.testing.assert_allclose(payload["weights"], stage_a.weights)
    assert payload["param_names"] == stage_a.param_names
    assert (tmp_path / "stage_a.csv").is_file()


def test_two_stage_seed_uses_stage_a_residual_without_lens_light(
    modules, stage_a, image_data, tmp_path, monkeypatch,
):
    _, pipeline = modules
    image, noise, psf, data_mask = image_data
    image = np.full_like(image, 5.0)
    lens = np.zeros_like(image)
    source_a = np.full_like(image, 1.0)
    arc_mask = np.zeros_like(data_mask)
    arc_mask[:3, :] = True
    stage_b = StagePosterior(np.array([[2.1], [2.3], [2.5]]), np.array([0.2, 0.6, 0.2]), ["gamma"])
    monkeypatch.setattr(pipeline, "read_data", lambda path: (image, noise, psf, data_mask))
    monkeypatch.setattr(pipeline, "new_output_dir", lambda name: tmp_path)
    monkeypatch.setattr(pipeline, "build_stage_a", lambda *args: object())
    monkeypatch.setattr(pipeline, "stage_a_components", lambda *args: (source_a, lens, np.array([1.0])))
    monkeypatch.setattr(pipeline, "save_stage_a_mask_preview", lambda *args: None)
    monkeypatch.setattr(pipeline, "stage_a_positions", lambda stage: np.array([[-1.0, 0.0], [1.0, 0.0]]))
    monkeypatch.setattr(pipeline, "plot_joint", lambda *args: {"chi2_per_data": 1.0})
    monkeypatch.setattr(pipeline, "plot_model_results", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no plot")))

    def make_seed(residual, actual_noise, actual_mask):
        np.testing.assert_allclose(residual, image - lens)
        np.testing.assert_array_equal(actual_mask, data_mask)
        return arc_mask, (0.4, 1.7)

    def make_joint(actual_image, actual_noise, actual_psf, actual_mask, actual_seed, positions, *, stage):
        np.testing.assert_array_equal(actual_image, image)
        np.testing.assert_array_equal(actual_seed, arc_mask)
        assert stage is stage_a
        return object(), SimpleNamespace(n=40, interpolation="bilinear"), {"positions": positions.tolist()}

    def run_sampler(model, config, *, tag, sampler_factory):
        return stage_a if tag == "stage-A" else stage_b

    monkeypatch.setattr(pipeline, "annular_source_seed", make_seed)
    monkeypatch.setattr(pipeline, "build_joint", make_joint)
    monkeypatch.setattr(pipeline, "run_sampling", run_sampler)
    pipeline.main(data_dir=tmp_path)
    assert not (tmp_path / "stage_a_lens_light.fits").exists()
    with gzip.open(tmp_path / "stage_b.pkl.gz", "rb") as stream:
        payload = pickle.load(stream)  # pi-lens-ignore: python-insecure-deserialization

    assert payload["extra"]["position_origin"] == "stage_a_posterior_medians"
    assert payload["extra"]["source_seed_origin"] == "stage_a_lens_light_residual_snr"


@pytest.mark.parametrize("solver", [None, "cholesky", "nnls"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_mixcdf_dense_adaptive_reg(modules, image_data, tmp_path, monkeypatch, adaptive, solver):
    from astropy.io import fits

    utils, _ = modules
    path = utils.ROOT / "fit_lens_src_pos_like_mixcdf_dense.py"
    spec = importlib.util.spec_from_file_location("epl_sh_mixcdf_dense", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    arc = np.zeros_like(image_data[0])
    arc[6:10, 6:10] = 5
    fits.writeto(tmp_path / "arc_ideal.fits", arc)
    (tmp_path / "truth.json").write_text(
        '{"mass":{"theta_E":1,"e1":0,"e2":0,"center_x":0,"center_y":0},'
        '"shear":{"gamma1":0,"gamma2":0}}'
    )
    monkeypatch.setattr(script, "read_data", lambda path: image_data)
    monkeypatch.setattr(script, "truth_positions", lambda truth: [[-1, 0], [1, 0]])
    monkeypatch.setattr(script, "new_output_dir", lambda name: tmp_path)

    class SamplingReached(Exception):
        pass

    def check_model(model, *args, **kwargs):
        assert model.solver_type == (solver or "cholesky")
        assert model.source_model.source_grid_type == "mixture_cdf"
        specs = {spec.name: spec for spec in extract_prior_specs(model)}
        if adaptive:
            rho = specs["adaptive_reg_rho"]
            assert rho.prior_type == "uniform"
            np.testing.assert_allclose(rho.settings, [0.0, 20.0])
        else:
            assert "adaptive_reg_rho" not in specs
            assert model.source_model.adaptive_reg_rho == 0
        raise SamplingReached

    monkeypatch.setattr(script, "run_sampling", check_model)
    args = ["--data-dir", str(tmp_path)]
    if adaptive:
        args.append("--adaptive-reg")
    if solver:
        args.extend(["--solver", solver])
    with pytest.raises(SamplingReached):
        script.cli(args)
