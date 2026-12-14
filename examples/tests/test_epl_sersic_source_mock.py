"""Regression checks for the single-Sersic-source mock."""

import importlib.util
import json
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from TinyLensGpu.Inference import StagePosterior
from TinyLensGpu.PhysicalModel import SersicEllipse
from TinyLensGpu.utils.lensing import MixtureCDFConfig, UniformSourceGrid


@pytest.fixture
def modules(examples_dir, monkeypatch):
    folder = (
        examples_dir / "pix_src_demo_operator" / "simple"
        / "pix_src_epl_sh_lens_light_compact"
    )

    def load(name, filename):
        spec = importlib.util.spec_from_file_location(name, folder / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    utils = load("compact_epl_utils", "epl_lens_light_utils.py")
    monkeypatch.setitem(sys.modules, "epl_lens_light_utils", utils)
    return utils, load("compact_epl_sim_data", "sim_data.py")


def test_mock_generates_one_sersic_source(modules, tmp_path, monkeypatch):
    _, sim = modules
    models = []
    simulator = sim.LensSimulator

    def record_model(model, config):
        models.append(model)
        return simulator(model, config)

    monkeypatch.setattr(sim, "LensSimulator", record_model)
    sim.main(data_dir=tmp_path)

    assert len(models[0].source_light) == 1
    assert isinstance(models[0].source_light[0], SersicEllipse)
    with (tmp_path / "truth.json").open() as stream:
        truth = json.load(stream)
    assert "compact_source" not in truth
    assert truth["source"]["R_sersic"] == 0.2
    assert truth["source"]["n_sersic"] == 3.0
    arc = fits.getdata(tmp_path / "arc_ideal.fits")
    assert arc.shape == (sim.NPIX, sim.NPIX)
    assert np.all(np.isfinite(arc))
    assert np.max(arc) > 0


@pytest.mark.parametrize("legacy", [False, True])
def test_aperture_fluxes_follow_recorded_source(modules, legacy):
    utils, sim = modules
    truth = dict(sim.TRUTH)
    if legacy:
        truth["compact_source"] = dict(truth["source"], R_sersic=0.1, n_sersic=3.5)
        truth["source"] = dict(
            flux=1.0, sigma=0.15, e1=0.0, e2=0.0, center_x=0.1, center_y=0.1,
        )
    source = SimpleNamespace(n=8, interpolation="bilinear")
    result = SimpleNamespace(
        source_grid=UniformSourceGrid.from_bbox(8, (-0.5, 0.5, -0.5, 0.5)),
        source_pixels=jnp.zeros(64),
    )

    inner, outer = utils._core_aperture_fluxes(source, result, truth)
    radius = 0.1 if legacy else 0.2
    assert inner["radius_arcsec"] == pytest.approx(radius / 2)
    assert outer["radius_arcsec"] == pytest.approx(radius)
    assert outer["sersic_truth_flux"] == pytest.approx(0.5, abs=0.03)
    if legacy:
        gaussian_flux = 1 - np.exp(-(radius**2) / (2 * 0.15**2))
        assert outer["truth_flux"] - outer["sersic_truth_flux"] == pytest.approx(
            gaussian_flux, abs=0.01,
        )
    else:
        assert outer["truth_flux"] == pytest.approx(outer["sersic_truth_flux"])


def test_apertures_use_mixcdf_map(modules):
    utils, sim = modules
    grid = MixtureCDFConfig().grid(
        8, (-0.5, 0.5, -0.5, 0.5),
        jnp.array([-0.2]), jnp.array([0.1]), jnp.ones(1),
    )
    # Linear in computational x, so bilinear interpolation recovers the CDF.
    result = SimpleNamespace(
        source_grid=grid, source_pixels=jnp.tile(jnp.linspace(0, 1, 8), 8),
    )
    source = SimpleNamespace(n=8, interpolation="bilinear")
    inner, _ = utils._core_aperture_fluxes(source, result, sim.TRUTH)
    step = 0.4 / 128
    dy, dx = np.mgrid[:128, :128] * step - 63.5 * step
    inside = np.hypot(dx, dy) <= 0.1
    expected = float(grid.x_map.forward(dx[inside] + 0.1).sum()) * step**2
    assert inner["fitted_flux"] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("grid", ["mixture_cdf", "uniform"])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("mode", ["single", "pipeline"])
def test_source_grid_and_support(modules, adaptive, mode, grid):
    utils, sim = modules
    names = [
        "theta_E", "e1_mass", "e2_mass", "center_x_mass", "center_y_mass",
        "gamma1", "gamma2", "center_x_src", "center_y_src",
        "R_sersic_lens", "n_sersic_lens", "e1_lens", "e2_lens",
        "center_x_lens", "center_y_lens",
    ]
    center = np.array([
        1.0, 0.1, 0.0, 0.0, 0.0, 0.05, 0.05, 0.1, 0.1,
        1.0, 4.0, 0.1, 0.0, 0.0, 0.0,
    ])
    stage = StagePosterior(
        np.stack([center - 0.01, center, center + 0.01]),
        np.array([0.2, 0.6, 0.2]), names,
    )
    image = np.zeros((16, 16), dtype=np.float32)
    data_mask = np.zeros_like(image, dtype=bool)
    seed_mask = np.ones_like(data_mask)
    seed_mask[4:12, 4:12] = False
    rho = utils.uniform_param("adaptive_reg_rho", 0.0, 20.0) if adaptive else 0.0
    adapt_image = 5 * np.ones_like(image) if adaptive or grid == "mixture_cdf" else None
    model_kwargs = {"truth": sim.TRUTH} if mode == "single" else {"stage": stage}
    if grid == "uniform":
        model_kwargs["source_grid_type"] = grid

    model, source, _ = utils.build_joint(
        image, np.ones_like(image), np.ones((1, 1), dtype=np.float32),
        data_mask, seed_mask, [[-0.9, -0.4], [0.8, 0.7]],
        adaptive_reg_rho=rho, adapt_image=adapt_image, **model_kwargs,
    )

    assert source.n == 100
    assert source.source_grid_type == grid
    np.testing.assert_array_equal(np.asarray(model.sim_obj.source_seed_mask), seed_mask)
    np.testing.assert_array_equal(np.asarray(model.sim_obj.source_support_mask), seed_mask)
    np.testing.assert_array_equal(np.asarray(model.sim_obj.active_mask), ~data_mask)
