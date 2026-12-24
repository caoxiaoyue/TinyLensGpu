"""Example-level checks for the joint EPL/Sersic mock and pipeline."""

import gzip
import importlib
import importlib.util
import json
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from TinyLensGpu.Inference import StagePosterior
from TinyLensGpu.Inference.build_prior import extract_prior_specs
from TinyLensGpu.utils.fast_nnls.joint import JointInfo


@pytest.fixture(scope="module")
def modules(examples_dir):
    folder = examples_dir / "pix_src_demo_operator" / "simple" / "pix_src_epl_sh_lens_light"
    sys.path.insert(0, str(folder))
    try:
        utils = importlib.import_module("epl_lens_light_utils")
        spec = importlib.util.spec_from_file_location("epl_sersic_pipeline", folder / "fit_lens_src_pos_like_pipe.py")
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
        "R_sersic_lens", "n_sersic_lens", "e1_lens", "e2_lens",
        "center_x_lens", "center_y_lens",
    ]
    center = np.array([1.1, 0.12, -0.08, 0.03, -0.04, 0.07, -0.05, 0.16, 0.11,
                       1.3, 3.4, 0.18, -0.12, 0.05, -0.03])
    delta = np.array([0.01, 0.06, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
                      0.03, 0.08, 0.03, 0.03, 0.01, 0.01])
    return StagePosterior(
        np.stack([center - delta, center, center + delta]), np.array([0.2, 0.6, 0.2]), names,
    )


@pytest.fixture
def data():
    image = np.zeros((16, 16), dtype=np.float32)
    return image, np.ones_like(image), np.ones((1, 1), dtype=np.float32), np.zeros_like(image, dtype=bool)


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


def test_stage_a_builds_a_joint_nnls_model(modules, data):
    from TinyLensGpu.PhysicalModel import SIE, SersicEllipse, Shear

    utils, _ = modules
    model = utils.build_stage_a(*data)
    assert isinstance(model.phys_model.lens_mass[0], SIE)
    assert isinstance(model.phys_model.lens_mass[1], Shear)
    assert len(model.phys_model.source_light) == 12
    assert isinstance(model.phys_model.lens_light[0], SersicEllipse)
    assert model.sim_obj.solver_type == "nnls"
    assert model.use_linear
    assert float(model.phys_model.lens_light[0].Ie.value) == 1.0
    assert not model.phys_model.lens_light[0].Ie.dynamic
    assert all(not component.flux.dynamic for component in model.phys_model.source_light)
    specs = {spec.name: spec for spec in extract_prior_specs(model)}
    assert len(specs) == 17
    assert all(spec.prior_type == "uniform" for spec in specs.values())


def test_stage_b_transfers_sersic_and_mass_but_not_linear_amplitudes(modules, stage_a, data):
    utils, _ = modules
    image, noise, psf, mask = data
    positions = [[-0.9, -0.4], [0.8, 0.7]]
    model, source, position_like = utils.build_joint(
        image, noise, psf, mask, mask, positions, stage=stage_a,
    )
    specs = {spec.name: spec for spec in extract_prior_specs(model)}
    assert model.solver_type == "pcg"
    assert model.preconditioner_type == "gmg"
    assert model.evidence_logdet == "block"
    assert model.block_size == 10
    assert source.n == 40
    assert source.source_grid_type == "uniform"
    assert specs["gamma"].prior_type == "uniform"
    assert specs["gamma"].settings == (1.2, 2.8)
    for name, attr, low, high in utils.SERSIC_PARAMS:
        spec = specs[name]
        assert spec.prior_type == "truncated_gaussian"
        assert spec.limits == (low, high)
        np.testing.assert_allclose(spec.settings, stage_a.conservative_sigma(name, "Sersic", attr))
    assert specs["theta_E"].prior_type == "gaussian"
    np.testing.assert_allclose(specs["theta_E"].settings, stage_a.conservative_sigma("theta_E", "EPL", "theta_E"))
    assert "Ie" not in specs
    assert float(model.phys_model.lens_light[0].Ie.value) == 1.0
    assert position_like["positions"] == positions
    assert model.sim_obj.sim_config.source_bbox_padding == 0.0
    np.testing.assert_array_equal(np.asarray(model.sim_obj.arc_mask), mask)


def test_two_stage_seed_uses_only_fitted_lens_light_residual(modules, stage_a, data, tmp_path, monkeypatch):
    _, pipeline = modules
    image, noise, psf, data_mask = data
    image = np.full_like(image, 5.0)
    lens = np.full_like(image, 2.0)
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
    with gzip.open(tmp_path / "stage_b.pkl.gz", "rb") as stream:
        payload = pickle.load(stream)
    assert payload["extra"]["position_origin"] == "stage_a_posterior_medians"
    assert payload["extra"]["source_seed_origin"] == "stage_a_lens_light_residual_snr"


@pytest.mark.parametrize("info, converged, iterations", [
    (JointInfo(converged=np.bool_(True), kkt=0, gap=0, steps=np.int32(7), retry=0, correction=0), True, 7),
    (SimpleNamespace(converged=False, n_iter=np.int32(12)), False, 12),
    (None, None, None),
])
def test_solver_diagnostics_json(modules, info, converged, iterations):
    utils, _ = modules
    assert json.loads(json.dumps(utils._solver_diagnostics(info))) == {
        "solver_converged": converged,
        "solver_iterations": iterations,
    }


def test_mixcdf_uses_ideal_arc_only_for_grid_weights(modules, data, tmp_path, monkeypatch):
    from astropy.io import fits

    utils, _ = modules
    script = importlib.import_module("fit_lens_src_pos_like_mixcdf")
    image, noise, _, mask = data
    arc = np.zeros_like(image)
    arc[6:10, 6:10] = 5
    fits.writeto(tmp_path / "arc_ideal.fits", arc)
    (tmp_path / "truth.json").write_text(
        '{"mass":{"theta_E":1,"e1":0,"e2":0,"center_x":0,"center_y":0},'
        '"shear":{"gamma1":0,"gamma2":0}}'
    )
    monkeypatch.setattr(script, "read_data", lambda path: data)
    monkeypatch.setattr(script, "truth_positions", lambda truth: [[-1, 0], [1, 0]])
    monkeypatch.setattr(script, "new_output_dir", lambda name: tmp_path)

    class SamplingReached(Exception):
        pass

    def check_model(model, *args, **kwargs):
        source = model.source_model
        assert source.n == 30
        assert source.source_grid_type == "mixture_cdf"
        assert source.regularization_geometry == "metric_energy"
        assert source.regularization_type == "first-order"
        assert source.adaptive_reg_rho == 0
        assert source.mixture_cdf_config.weighting == "brightness"
        arc_mask, _ = utils.annular_source_seed(arc, noise, mask)
        expected = source.mixture_cdf_config.seed_weights(arc, noise, arc_mask, utils.NSUB)
        np.testing.assert_allclose(model.sim_obj.grid_builder.weights, expected)
        raise SamplingReached

    monkeypatch.setattr(script, "run_sampling", check_model)
    with pytest.raises(SamplingReached):
        script.main(tmp_path)


@pytest.mark.parametrize("solver", [None, "cholesky", "nnls"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_mixcdf_dense_solver_and_ideal_arc_weights(modules, data, tmp_path, monkeypatch, adaptive, solver):
    from astropy.io import fits
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel

    utils, _ = modules
    script = importlib.import_module("fit_lens_src_pos_like_mixcdf_dense")
    image, noise, _, mask = data
    arc = np.zeros_like(image)
    arc[6:10, 6:10] = 5
    fits.writeto(tmp_path / "arc_ideal.fits", arc)
    (tmp_path / "truth.json").write_text(
        '{"mass":{"theta_E":1,"e1":0,"e2":0,"center_x":0,"center_y":0},'
        '"shear":{"gamma1":0,"gamma2":0}}'
    )
    monkeypatch.setattr(script, "read_data", lambda path: data)
    monkeypatch.setattr(script, "truth_positions", lambda truth: [[-1, 0], [1, 0]])

    def check_output_dir(name):
        assert name == "output_single_mixcdf_dense"
        return tmp_path

    monkeypatch.setattr(script, "new_output_dir", check_output_dir)

    class SamplingReached(Exception):
        pass

    def check_model(model, config, *args, **kwargs):
        assert isinstance(model, PixelizedImageProbModel)
        assert model.solver_type == (solver or "cholesky")
        source = model.source_model
        assert source.n == 30
        assert source.source_grid_type == "mixture_cdf"
        assert source.regularization_geometry == "metric_energy"
        assert source.regularization_type == "first-order"
        specs = {spec.name: spec for spec in extract_prior_specs(model)}
        if adaptive:
            rho = specs["adaptive_reg_rho"]
            assert rho.prior_type == "uniform"
            np.testing.assert_allclose(rho.settings, [0.0, 20.0])
        else:
            assert "adaptive_reg_rho" not in specs
            assert source.adaptive_reg_rho == 0
        assert source.mixture_cdf_config.weighting == "brightness"
        arc_mask, _ = utils.annular_source_seed(arc, noise, mask)
        expected = source.mixture_cdf_config.seed_weights(arc, noise, arc_mask, utils.NSUB)
        np.testing.assert_allclose(model.sim_obj.grid_builder.weights, expected)
        assert config.vectorized is True
        assert config.n_batch == 100
        assert config.vectorized_chunk_size == 4
        raise SamplingReached

    monkeypatch.setattr(script, "run_sampling", check_model)
    args = ["--data-dir", str(tmp_path)]
    if adaptive:
        args.append("--adaptive-reg")
    if solver:
        args.extend(["--solver", solver])
    with pytest.raises(SamplingReached):
        script.cli(args)


@pytest.mark.parametrize("noiseless", [False, True])
def test_double_mge_keeps_the_single_stage_source_and_weights(
    modules, data, tmp_path, monkeypatch, noiseless,
):
    from astropy.io import fits

    utils, _ = modules
    script = importlib.import_module("fit_lens_src_pos_like_mixcdf_dense_mge")
    image, noise, psf, mask = data
    arc = np.zeros_like(image)
    arc[6:10, 6:10] = 5.0
    foreground = np.full_like(image, 2.0)
    fits.writeto(tmp_path / "arc_ideal.fits", arc)
    if noiseless:
        fits.writeto(tmp_path / "lens_light_ideal.fits", foreground)
    truth = {
        "mass": {"theta_E": 1.0, "e1": 0.1, "e2": 0.0, "center_x": 0.0, "center_y": 0.0},
        "shear": {"gamma1": 0.05, "gamma2": 0.05},
    }
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    monkeypatch.setattr(script, "read_data", lambda path: data)
    positions = [[-1, 0], [1, 0]]
    monkeypatch.setattr(script, "truth_positions", lambda truth: positions)
    arc_mask, _ = utils.annular_source_seed(arc, noise, mask)
    expected_data = arc + foreground if noiseless else image

    class SamplingReached(Exception):
        pass

    def check_model(model, config, **kwargs):
        ref, source, _ = utils.build_joint(
            expected_data, noise, psf, mask, arc_mask, positions, truth=truth,
            source_n=30, source_grid_type="mixture_cdf", adapt_image=arc,
            adaptive_reg_rho=utils.uniform_param("adaptive_reg_rho", 0.0, 20.0),
            backend="dense", dense_solver="nnls",
        )
        assert model.solver_type == "nnls" and model.evidence_mode == "source_only"
        assert model.source_model.n == source.n == 30
        np.testing.assert_array_equal(model.data_1d, expected_data[~mask])
        np.testing.assert_array_equal(model.noise_1d, noise[~mask])
        np.testing.assert_allclose(model.sim_obj.grid_builder.weights, ref.sim_obj.grid_builder.weights)
        specs = extract_prior_specs(model)
        assert len(specs) == 18
        assert specs[:10] == extract_prior_specs(ref)[:10]
        lenses = model.phys_model.lens_light
        assert len(lenses) == 40
        for group in (lenses[:20], lenses[20:]):
            np.testing.assert_allclose(
                [float(g.sigma.value) for g in group], np.geomspace(0.02, 2.0, 20), rtol=1e-6,
            )
            assert all(not g.sigma.dynamic and not g.flux.dynamic for g in group)
            assert all(float(g.flux.value) == 1.0 for g in group)
            for attr in ("center_x", "center_y", "e1", "e2"):
                assert all(getattr(g, attr) is getattr(group[0], attr) for g in group)
                assert getattr(lenses[0], attr) is not getattr(lenses[20], attr)
        raise SamplingReached

    monkeypatch.setattr(script, "run_sampling", check_model)
    args = ["--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "result")]
    if noiseless:
        args.append("--noiseless")
    with pytest.raises(SamplingReached):
        script.cli(args)
