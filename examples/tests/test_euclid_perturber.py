"""Matched comparison stages; no saved example products or full sampling required."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def pipe():
    path = (Path(__file__).resolve().parents[1] / "pix_src_demo_operator/pipe"
            / "euclid_examples/slam_with_perturber/euclid_slam_pipe.py")
    spec = importlib.util.spec_from_file_location("euclid_perturber_pipe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_bounding_box(pipe):
    mask = np.ones((5, 8), dtype=bool)
    mask[0, 0] = mask[1, 2] = mask[3, 6] = False
    fit = np.zeros_like(mask)
    fit[0, 0] = True
    box = pipe.ArcBoundingBox(mask, fit, .1)
    assert box.x_bounds == pytest.approx((-.2, .3))
    assert box.y_bounds == pytest.approx((-.15, .15))
    assert box.metadata['area_arcsec2'] == pytest.approx(.15)
    with pytest.raises(ValueError, match='Empty'):
        pipe.ArcBoundingBox(mask, ~mask, .1)


@pytest.fixture
def legacy(pipe, monkeypatch):
    import runpy
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setitem(sys.modules, 'euclid_slam_pipe', pipe)
    return runpy.run_path(str(pipe.ROOT / 'experiments/arc_cdf_pipeline.py'))['ArcPositionPrior']


def test_area_transform(legacy):
    mask = np.array([[1, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 1]], bool)
    fit = np.zeros_like(mask)
    fit[2, 1] = True
    fit[0, 3] = True
    prior = legacy(mask, fit, 0.1)
    assert prior.area == pytest.approx(0.03)
    rng = np.random.default_rng(42)
    u = rng.random((60000, 3))
    t = prior.prior_wrapper(lambda a: a * 2, ["center_y_subhalo", "other", "center_x_subhalo"])(u)
    np.testing.assert_equal(t[:, 1], 2 * u[:, 1])
    counts, *_ = np.histogram2d(t[:, 0] / .1, t[:, 2] / .1, bins=mask.shape,
                                range=[(-1.5, 1.5), (-2, 2)])
    np.testing.assert_allclose(counts, (~(mask | fit)) * 20000, rtol=.025)
    assert np.unique(t[:, 0]).size > 59000
    with pytest.raises(ValueError, match="Empty"):
        legacy(mask, ~mask, 0.1)


@pytest.fixture
def inputs(pipe):
    _, _, radius = pipe.coordinate_grids((24, 24), .1)
    image = np.exp(-((radius - .8) / .2)**2) + np.exp(-radius)
    return dict(image_data=image, noise_map=np.full_like(image, .1),
                psf_kernel=np.array([[0, .1, 0], [.1, .6, .1], [0, .1, 0]]),
                fit_mask=radius > 1.15, arc_mask=(radius > 1.1) | (radius < .5),
                adapt_image=image, refined=dict(theta_E=.8, gamma=2.2, e1_mass=.1,
                    e2_mass=0., center_x_mass=0., center_y_mass=0., gamma1=.03, gamma2=.04),
                pix2=dict(log_lambda_reg=0., adaptive_reg_rho=1.),
                lens=dict(center_x_lens=0., center_y_lens=0., R_sersic_1=1., R_sersic_2=.2,
                          e1_lens_1=.1, e2_lens_1=0., e1_lens_2=.1, e2_lens_2=0.))


@pytest.mark.parametrize("backend", ["dense", "operator"])
def test_matched_hypotheses_and_replay(pipe, inputs, backend):
    from TinyLensGpu.Inference.build_prior import make_prior_transformation
    cfg = pipe.PipeConfig(nsrc=8, nsub_pix=2, backend=backend, evidence_block_size=4, pixel_block_size=4)
    control, none = pipe.build_comparison_likelihood(cfg, **inputs, with_subhalo=False)
    search, pos = pipe.build_comparison_likelihood(cfg, **inputs, with_subhalo=True)
    assert none is None and pos is not None
    assert search.phys_model.lens_mass[-1].theta_E_host is search.phys_model.lens_mass[0].theta_E
    prior, specs = make_prior_transformation(search)
    smooth_prior, smooth_specs = make_prior_transformation(control)
    names = [s.name for s in specs]
    assert len(names) == 12 and len(smooth_specs) == 9
    assert set(names) - {s.name for s in smooth_specs} == {*pipe.POSITION_NAMES, 'b_sub'}
    for spec in smooth_specs:
        assert spec.settings == specs[names.index(spec.name)].settings
        assert spec.prior_type == 'uniform'
    assert specs[names.index('gamma')].settings == (1.3, 2.8)
    assert specs[names.index('b_sub')].settings == (0., .3)
    assert pos.prior_wrapper is None
    cube = pipe.jnp.full(12, .5)
    point = np.array(prior(cube))
    for name, bounds in zip(pipe.POSITION_NAMES, (pos.x_bounds, pos.y_bounds)):
        i = names.index(name)
        assert specs[i].settings == pytest.approx(bounds)
        assert point[i] == pytest.approx(0., abs=1e-6)  # hole in the arc mask
        grad = pipe.jax.grad(lambda u: prior(u)[i])(cube)
        np.testing.assert_allclose(grad, np.eye(12)[i] * (bounds[1] - bounds[0]), atol=1e-6)
    ib = names.index('b_sub')
    point[ib] = 0.
    smooth_point = smooth_prior(pipe.jnp.full(9, .5))
    r0, d0 = control.evaluate_with_diagnostics(smooth_point, include_components=True)
    r1, d1 = search.evaluate_with_diagnostics(pipe.jnp.asarray(point), include_components=True)
    assert d0.position is None and d1.position is None
    np.testing.assert_allclose(r0.model_image, r1.model_image, atol=1e-4)
    np.testing.assert_allclose(r0.log_evidence, r1.log_evidence, atol=.01)
    point[ib] = .05
    result, diag = search.evaluate_with_diagnostics(pipe.jnp.asarray(point), include_components=True)
    delta = pipe.recovered_perturbation(search, result, dict(zip(names, point)), names)
    # Independent counterfactual: use the control mass but the Search grid and source.
    sim = pipe.PixelizedLensSimulator(control.phys_model, control.sim_obj.sim_config)
    with pipe.ck.ActiveContext(control):
        control.fill_params(smooth_point)
        arc = sim.simulate(result.source_pixels, source_bbox=pipe.MixtureCDFBounds(result.source_grid))
    assert np.max(np.abs(delta)) > .001
    np.testing.assert_allclose(delta, diag.source_image - arc, atol=2e-5)


@pytest.mark.parametrize('with_subhalo', [False, True])
def test_refined_gamma_prior(pipe, inputs, with_subhalo):
    from TinyLensGpu.Inference.build_prior import make_prior_transformation

    cfg = pipe.PipeConfig(nsrc=8, nsub_pix=2, comparison_gamma_prior='refined')
    inputs['refined']['gamma'] = 2.7
    model, _ = pipe.build_comparison_likelihood(cfg, **inputs, with_subhalo=with_subhalo)
    _, specs = make_prior_transformation(model)
    gamma = next(spec for spec in specs if spec.name == 'gamma')
    assert gamma.settings == pytest.approx((2.5, 2.8))


def test_search_checkpoint_and_products(pipe, inputs, tmp_path, monkeypatch, legacy):
    from TinyLensGpu.Inference.build_prior import make_prior_transformation
    cfg = pipe.PipeConfig(nsrc=8, nsub_pix=2)
    calls = []

    budgets = []

    def sample(likelihood, n_live, n_eff, tag, config, *, prior_wrapper):
        budgets.append((tag, n_live, n_eff))
        prior, specs = make_prior_transformation(likelihood)
        names = [s.name for s in specs]
        if prior_wrapper is not None:
            prior = prior_wrapper(prior, names)
        calls.append(len(names))
        cube = np.random.default_rng(12).uniform(.4, .6, (20, len(names)))
        points = np.asarray(prior(pipe.jnp.asarray(cube)))
        stage = pipe.StagePosterior.from_likelihood(likelihood, points, np.full(20, .05), log_z=1.)
        return stage, dict(zip(names, map(float, points[0])))

    monkeypatch.setattr(pipe, '_run_sampler', sample)
    control = pipe.run_comparison_stage('mass_control', cfg, tmp_path, inputs, skip_done=True)
    old = pipe.run_comparison_stage('perturber_search', cfg, tmp_path,
                                    dict(inputs, position_factory=legacy), skip_done=True)
    assert old[0]['joint_position_prior']['kind'] == 'uniform_arc_area_v1'
    pipe.run_comparison_stage('perturber_search', cfg, tmp_path, inputs, skip_done=True)
    search = pipe.run_comparison_stage('perturber_search', cfg, tmp_path, inputs, skip_done=True)
    assert calls == [9, 12, 12]
    assert search[0]['joint_position_prior']['kind'] == 'uniform_arc_bbox_v1'
    pipe.save_comparison(tmp_path, inputs, cfg, control, search)
    with (tmp_path / 'perturber_comparison.json').open() as stream:
        assert json.load(stream)['delta_log_z'] == 0
    assert (tmp_path / 'perturber_comparison.png').is_file()
    (tmp_path / 'truth.json').write_text(json.dumps(dict(subhalo=dict(b_sub=.05, center_x=.7, center_y=0))))
    pipe.fits.writeto(tmp_path / 'perturbation_ideal.fits', np.zeros_like(inputs['image_data']))
    pipe.plot_mock_recovery(tmp_path, tmp_path, inputs, cfg, search)
    assert (tmp_path / 'perturber_recovery.png').is_file()
    assert (tmp_path / 'perturber_posterior.png').is_file()
    delta = pipe.fits.getdata(tmp_path / 'recovered_perturbation.fits')
    snr = pipe.fits.getdata(tmp_path / 'recovered_perturbation_snr.fits')
    np.testing.assert_allclose(snr, delta / inputs['noise_map'], atol=1e-5)
    assert np.array_equal(np.isnan(delta), inputs['fit_mask'])

    refined = pipe.PipeConfig(nsrc=8, nsub_pix=2, comparison_gamma_prior='refined')
    for tag in ('mass_control', 'perturber_search'):
        pipe.run_comparison_stage(tag, refined, tmp_path, inputs, skip_done=True)
    assert calls == [9, 12, 12, 9, 12]
    assert budgets[-2:] == [('mass_control', 500, 1500), ('perturber_search', 1000, 1500)]

    from dataclasses import replace
    for tag, field, value in [('perturber_search', 'n_live', 2000),
                              ('mass_control', 'n_eff', 1800),
                              ('mass_control', 'n_live', 600),
                              ('perturber_search', 'n_eff', 1600)]:
        refined = replace(refined, **{f'{field}_{tag}': value})
        budgets.clear()
        for stage in ('mass_control', 'perturber_search'):
            pipe.run_comparison_stage(stage, refined, tmp_path, inputs, skip_done=True)
        assert budgets == [(tag, getattr(refined, f'n_live_{tag}'), getattr(refined, f'n_eff_{tag}'))]


@pytest.mark.parametrize('flag', ['--comparison-n-live', '--comparison-n-eff'])
def test_removed_shared_flags(pipe, monkeypatch, flag):
    monkeypatch.setattr(sys, 'argv', ['pipe', flag, '500'])
    with pytest.raises(SystemExit) as exc:
        pipe.parse_args()
    assert exc.value.code == 2
