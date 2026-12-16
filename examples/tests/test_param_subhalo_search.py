"""Observation input and matched-evidence regressions for the Euclid-like search."""

import importlib.util
import sys

import numpy as np
import pytest
from astropy.io import fits


@pytest.fixture
def pipeline(examples_dir, monkeypatch):
    folder = examples_dir / "pix_src_demo_operator" / "pipe" / "param_suhbalo_search"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location("param_subhalo_search_pipeline", folder / "pipeline.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
@pytest.mark.parametrize("names", [("data", "noise_map"), ("image", "noise")])
def test_fits_entry_uses_observation_not_simulator_masks(pipeline, tmp_path, names):
    image = np.arange(36, dtype=np.float32).reshape((6, 6))
    noise = np.full_like(image, 0.2)
    fits.writeto(tmp_path / f"{names[0]}.fits", image)
    fits.writeto(tmp_path / f"{names[1]}.fits", noise)
    fits.writeto(tmp_path / "psf.fits", np.array([[-1.0, 1.0, 2.0]]))
    for name in ("truth.json", "arc_ideal.fits", "source_seed_mask.fits", "mask.fits"):
        (tmp_path / name).write_text("not an observation")

    contamination = np.zeros(image.shape, dtype=np.uint8)
    contamination[1, 2] = 1
    fits.writeto(tmp_path / "contamination_mask.fits", contamination)
    actual_image, actual_noise, psf, mask = pipeline.load_dataset_inputs(tmp_path, 0.1)
    np.testing.assert_array_equal(actual_image, image)
    np.testing.assert_array_equal(actual_noise, noise)
    np.testing.assert_allclose(psf, [[0.0, 1.0 / 3.0, 2.0 / 3.0]])
    np.testing.assert_array_equal(mask, contamination.astype(bool))


@pytest.mark.unit
def test_core_noise_is_rescaled_only_for_an_anomalous_core(pipeline):
    shape = (21, 21)
    _, _, r = pipeline.coordinate_grids(shape, 0.1)
    lens = 20 * np.exp(-0.5 * (r / 0.2) ** 2)
    source = 2 * np.exp(-0.5 * ((r - 0.7) / 0.12) ** 2)
    noise = np.full(shape, 0.1)
    core = r < 0.3
    exclude = np.zeros(shape, dtype=bool)
    exclude[10, 10] = True

    def rescale(image):
        return pipeline.build_core_rescaled_noise_map(
            image, noise, lens, source, center_xy=(0.0, 0.0), dpix=0.1, r_core=0.3,
            exclude_mask=exclude,
        )

    clean, clean_info = rescale(lens + source)
    assert not clean_info["triggered"]
    np.testing.assert_array_equal(clean, noise)
    changed, changed_info = rescale(lens + source + np.where(core, 0.1 * lens, 0.0))
    assert changed_info["triggered"] and changed_info["chi2_core_after"] < changed_info["chi2_core_before"]
    assert np.any(changed[core & ~exclude] > noise[core & ~exclude])
    np.testing.assert_array_equal(changed[~core | exclude], noise[~core | exclude])


@pytest.mark.integration
def test_comparison_nested_limit_and_shared_objective(pipeline):
    from TinyLensGpu.Inference.build_likelihood import make_likelihood

    cfg = pipeline.PipeConfig(nsrc=12, nsub_pix=2, pixel_preconditioner_type="block")
    comparison = pipeline.ComparisonConfig()
    coord = (np.arange(20) - 9.5) * cfg.dpix
    radius = np.hypot(coord[:, None], coord[None, :])
    image = 0.5 + np.exp(-((radius - 0.60) / 0.16) ** 2)
    noise = np.full_like(image, 0.2)
    psf = np.array([[0.0, 0.1, 0.0], [0.1, 0.6, 0.1], [0.0, 0.1, 0.0]])
    mask = radius > 0.9
    seed_mask = mask | (radius < 0.35) | (radius > 0.85)
    medians_d = dict(
        center_x_lens=0.0, center_y_lens=0.0,
        R_sersic_1=0.8, e1_lens_1=0.10, e2_lens_1=0.05,
        R_sersic_2=0.4, e1_lens_2=0.07, e2_lens_2=0.02,
    )
    medians_f = dict(
        theta_E=0.62, gamma=2.1, center_x_mass=0.01, center_y_mass=0.02,
        e1_mass=0.07, e2_mass=0.01, gamma1=0.02, gamma2=0.03, log_lambda_reg=0.2,
    )
    summary = dict(
        medians=medians_f, source_bbox=(-0.35, 0.35, -0.35, 0.35),
        position_likelihood=dict(positions=[[-0.60, 0.0], [0.60, 0.0]],
                                 threshold_arcsec=0.25, min_log_like=-1e10),
    )

    def build(with_subhalo, noise_map=noise):
        return pipeline.build_comparison_likelihood(
            image, noise_map, psf, mask, seed_mask, medians_d, summary, cfg, comparison,
            with_subhalo=with_subhalo,
        )

    def objective(model):
        return pipeline._pixelized_objective(model, comparison.n_live, comparison.n_eff, cfg)

    with pytest.raises(ValueError, match="source settings"):
        build(False)
    summary["source_settings"] = pipeline.PixelizedSourceModel(cfg.nsrc).source_settings
    assert summary["source_settings"]["regularization_geometry"] == "metric_energy"
    assert summary["source_settings"]["adaptive_reg_weighting_scheme"] == "derivative"
    g, h = build(False), build(True)
    record_g, record_h = objective(g), objective(h)
    pipeline._require_matched_comparison(record_g, record_h)
    with pytest.raises(ValueError, match="observation"):
        pipeline._require_matched_comparison(record_g, objective(build(True, noise * 1.1)))

    new_values = dict(center_x_subhalo=0.6, center_y_subhalo=0.15, b_sub=0.0)
    theta_g = np.array([medians_f[p["name"]] for p in record_g["priors"]])
    theta_h = np.array([(medians_f | new_values)[p["name"]] for p in record_h["priors"]])
    score_g = float(make_likelihood(g)(theta_g))
    score_h_zero = float(make_likelihood(h)(theta_h))
    assert np.isfinite(score_g) and score_g > -1e8
    assert score_h_zero == pytest.approx(score_g, abs=1e-4)
    assert h.phys_model.lens_mass[-1].theta_E_host is h.phys_model.lens_mass[0].theta_E

    idx = next(i for i, p in enumerate(record_h["priors"]) if p["name"] == "b_sub")
    theta_h[idx] = 0.08
    score_h = float(make_likelihood(h)(theta_h))
    assert np.isfinite(score_h)
    assert score_h != pytest.approx(score_g, abs=1e-4)
