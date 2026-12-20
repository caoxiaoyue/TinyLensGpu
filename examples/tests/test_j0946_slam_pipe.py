"""J0946 SLaM pipe regressions: position priors, data loading, comparison assembly, stage flow."""
import importlib.util
import json
import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def pipe(examples_dir):
    path = examples_dir / "pix_src_demo_operator/pipe/subhalo_0946/slam_pipe.py"
    spec = importlib.util.spec_from_file_location("j0946_slam_pipe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def test_position_priors(pipe):
    mask = np.array([[0, 1, 1, 0], [1, 1, 1, 1], [0, 1, 0, 1]], bool)
    fit = np.zeros_like(mask)
    fit[0, 3] = True
    box = pipe.ArcBoundingBox(mask, fit, .1)
    assert box.x_bounds == pytest.approx((-.2, .1))
    assert box.y_bounds == pytest.approx((-.15, .15))
    area = pipe.ArcPositionPrior(mask, fit, .1)
    assert area.area == pytest.approx(.03)
    y, x = np.mgrid[0:6, 0:4]
    cube = np.column_stack(((y.ravel() + .5) / 6, np.full(y.size, .25), (x.ravel() + .5) / 4))
    points = area.prior_wrapper(lambda a: 2 * a, ['center_y_subhalo', 'other', 'center_x_subhalo'])(cube)
    counts, *_ = np.histogram2d(points[:, 0], points[:, 2], bins=mask.shape, range=[(-.15, .15), (-.2, .2)])
    np.testing.assert_array_equal(counts, 8 * ~(mask | fit))
    np.testing.assert_allclose(points[:, 1], .5)


@pytest.fixture
def images(pipe, tmp_path):
    _, _, radius = pipe.coordinate_grids((25, 25), .1)
    image = (np.exp(-((radius - .8) / .2) ** 2) + np.exp(-radius)).astype(np.float32)
    noise = np.full_like(image, .1)
    psf = np.array([[0, .1, 0], [.1, .6, .1], [0, .1, 0]], dtype=np.float32) * 2
    contaminant = np.zeros(image.shape, dtype=np.uint8)
    contaminant[12, 20] = 1
    for name, arr in [("image", image), ("noise", noise), ("psf", psf), ("contaminant_mask", contaminant)]:
        pipe.fits.writeto(tmp_path / f"{name}.fits", arr)
    return dict(image=image, noise=noise, psf=psf, contaminant=contaminant.astype(bool),
                radius=radius, directory=tmp_path)


def test_load_lens_data(pipe, images):
    image, noise, psf, mask = pipe.load_lens_data(images["directory"], .1)
    assert image.shape == noise.shape == mask.shape == (25, 25)
    assert np.isclose(psf.sum(), 1)
    assert mask.sum() == 1 and mask[12, 20]
    (images["directory"] / "contaminant_mask.fits").unlink()
    with pytest.raises(FileNotFoundError, match="contaminant mask"):
        pipe.load_lens_data(images["directory"], .1)


@pytest.fixture
def inputs(pipe, images):
    radius = images["radius"]
    fit = (radius > 1.15) | images["contaminant"]
    arc = fit | (radius < .5) | (radius > 1.1)
    return dict(image_data=images["image"], noise_map=images["noise"], psf_kernel=images["psf"],
                fit_mask=fit, arc_mask=arc, adapt_image=images["image"],
                refined=dict(theta_E=.8, gamma=2.2, e1_mass=.1, e2_mass=0., center_x_mass=0.,
                             center_y_mass=0., gamma1=.03, gamma2=.04),
                pix2=dict(log_lambda_reg=0., adaptive_reg_rho=1.),
                lens=dict(center_x_lens=0., center_y_lens=0., R_sersic_1=1., R_sersic_2=.2,
                          e1_lens_1=.1, e2_lens_1=0., e1_lens_2=.1, e2_lens_2=0.))


@pytest.mark.parametrize("backend", ["dense", "operator"])
def test_comparison_assembly(pipe, inputs, backend):
    from TinyLensGpu.Inference.build_prior import make_prior_transformation
    cfg = pipe.PipeConfig(dpix=.1, nsrc=8, nsub_pix=1, backend=backend,
                          pixel_block_size=4, evidence_block_size=4)
    control, none = pipe.build_comparison_likelihood(cfg, **inputs, with_subhalo=False)
    search, pos = pipe.build_comparison_likelihood(cfg, **inputs, with_subhalo=True)
    expected_solver = "cholesky" if backend == "dense" else "pcg"
    assert control.solver_type == expected_solver
    assert search.solver_type == expected_solver
    assert none is None and pos is not None
    assert search.phys_model.lens_mass[-1].theta_E_host is search.phys_model.lens_mass[0].theta_E
    _, specs = make_prior_transformation(search)
    _, smooth_specs = make_prior_transformation(control)
    names = [s.name for s in specs]
    smooth_names = [s.name for s in smooth_specs]
    new = set(names) - set(smooth_names)
    assert new == {"b_sub", *pipe.POSITION_NAMES} and len(new) == 3
    for spec in smooth_specs:
        matched = specs[names.index(spec.name)]
        assert spec.settings == matched.settings
        assert spec.prior_type == matched.prior_type


def test_pipeline_stage_flow(pipe, images, tmp_path, monkeypatch):
    from TinyLensGpu.Inference.build_prior import make_prior_transformation

    radius = images["radius"]
    calls = []

    def sample(likelihood, n_live, n_eff, tag, cfg, *, prior_wrapper=None, **kwargs):
        calls.append(tag)
        prior, specs = make_prior_transformation(likelihood)
        names = [s.name for s in specs]
        if prior_wrapper is not None:
            prior = prior_wrapper(prior, names)
        cube = np.random.default_rng(12).uniform(.45, .55, (20, len(names)))
        if tag == "stage-init-mass":
            cube[:, names.index("theta_E")] = np.linspace(.14, .17, 20)
        points = np.asarray(prior(pipe.jnp.asarray(cube)))
        stage = pipe.StagePosterior.from_likelihood(
            likelihood, points, np.full(20, .05),
            log_z=3. if tag == "perturber_search" else 1.)
        return stage, dict(zip(names, map(float, points[0])))

    def evaluate(tag, likelihood, theta_dict, param_names, *args, **kwargs):
        return likelihood.evaluate_with_diagnostics(
            pipe.jnp.asarray([theta_dict[n] for n in param_names]), include_components=True)

    monkeypatch.setattr(pipe, "_run_sampler", sample)
    monkeypatch.setattr(pipe, "_plot_pixelized_diagnostics", evaluate)
    monkeypatch.setattr(pipe, "build_lensed_arc_mask",
                        lambda **kw: (kw["fit_mask"] | (radius < .5) | (radius > 1.1),
                                      {"diagnostics": {"mode": "test"}, "runtime_ms": 0.}))
    monkeypatch.setattr(pipe, "_solve_position_likelihood",
                        lambda *a, threshold_arcsec, **kw: dict(
                            positions=[[-.8, 0.], [.8, 0.]], threshold_arcsec=threshold_arcsec,
                            min_log_like=-1e10))
    monkeypatch.setattr(pipe, "plot_model_results", lambda *a, **kw: None)
    monkeypatch.setattr(pipe, "overlay_critical_and_caustics", lambda **kw: None)

    out_dir = tmp_path / "out"

    def run(*extra):
        argv = ["slam_pipe.py", "--data-dir", str(tmp_path), "--out-dir", str(out_dir),
                "--dpix", "0.1", "--r-out", "1.15", "--nsub", "1", "--nsrc", "8",
                "--skip-done", *extra]
        monkeypatch.setattr(sys, "argv", argv)
        pipe.main()

    run("--stop-after", "arc-mask")
    assert calls == ["stage-init-mass"]
    fit = pipe.make_circular_mask((25, 25), .1, 1.15) | images["contaminant"]
    arc = np.asarray(pipe.fits.getdata(out_dir / "stage_arc_mask.fits"), dtype=bool)
    assert arc[12, 20]  # the contaminant pixel stays excluded from the arc
    assert np.array_equal(arc, fit | (radius < .5) | (radius > 1.1))

    run()
    assert calls == ["stage-init-mass", "stage-pix-src-1", "stage-pix-src-2",
                     "stage-lens-light", "stage-refine-mass", "mass_control", "perturber_search"]
    report = json.loads((out_dir / "perturber_comparison.json").read_text())
    assert report["delta_log_z"] == 2
    assert report["perturber_search"]["joint_position_prior"]["kind"] == "uniform_arc_bbox_v1"
    delta = pipe.fits.getdata(out_dir / "recovered_perturbation.fits")
    assert np.array_equal(np.isnan(delta), fit)

    run("--position-prior", "arc-area")
    assert calls[-1] == "perturber_search"
    assert len(calls) == 8  # only the search re-sampled; everything else cached
    report = json.loads((out_dir / "perturber_comparison.json").read_text())
    assert report["perturber_search"]["joint_position_prior"]["kind"] == "uniform_arc_area_v1"

    run("--position-prior", "arc-area")
    assert len(calls) == 8  # repeat run reuses every checkpoint
