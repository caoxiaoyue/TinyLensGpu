"""DR1 VIS input conventions and position constraints, without nested sampling."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.Inference.build_prior import make_prior_transformation

ROOT = Path(__file__).resolve().parents[2]
LENS = 'EUCL-DR1-L015334'


@pytest.fixture(scope='module')
def pipe():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT))
        yield importlib.import_module('examples.pix_src_demo_operator.pipe.euclid_examples.dr1_example.euclid_slam_pipe')


@pytest.mark.parametrize('auto', [True, False])
def test_dr1_defaults(pipe, monkeypatch, auto):
    args = ['pipe', '--lens', LENS] + (['--no-dr1-positions'] if auto else [])
    monkeypatch.setattr(sys, 'argv', args)
    cli = pipe.parse_args()
    assert cli.stop_after == 'refine-mass'
    assert cli.r_out == 3.5
    assert pipe.PipeConfig(backend=cli.backend, pixel_solver_type=cli.pixel_solver).solver == 'nnls'
    assert pipe.PipeConfig(pixel_solver_type='cholesky').solver == 'cholesky'
    mode = 'auto' if auto else 'dr1'
    assert cli.arc_mask == 'annular'
    assert cli.annular_settings['radial_padding'] == 0.1
    assert cli.out_dir == pipe.ROOT / 'output' / LENS / f'dense_{mode}_positions_annular'
    monkeypatch.setattr(sys, 'argv', args + ['--arc-mask', 'physics'])
    legacy = pipe.parse_args()
    assert legacy.annular_settings is None
    assert legacy.out_dir.name == f'dense_{mode}_positions'


def test_dr1_positions(pipe, tmp_path):
    folder = pipe.ROOT / 'data' / LENS
    pos = pipe.load_positions(folder)
    image, rms, psf, mask = pipe.load_lens_data(folder, 0.1)
    assert pos['threshold_arcsec'] == 0.3 and pos['min_log_like'] == -1e10
    np.testing.assert_allclose(np.asarray(pos['positions']) * 10 + 49.5,
                               [[47, 40], [58, 59], [40, 52], [58, 42]])
    assert image[40, 47] / rms[40, 47] == pytest.approx(20.928, abs=0.001)
    assert mask.sum() == 491 and mask.dtype == bool
    assert np.isclose(psf.sum(), 1) and psf.min() >= 0
    cfg = pipe.PipeConfig(dr1_positions=pos)
    params = dict(theta_E=1.2, e1_mass=.1, e2_mass=.1, center_x_mass=.01,
                  center_y_mass=.01, gamma1=.02, gamma2=.01, gamma=2.1)
    for tag in ('init_mass', 'refine_mass'):
        pipe.position_diagnostic(tmp_path, tag, image, cfg, params, pos)
        assert (tmp_path / f'stage_{tag}_positions.png').is_file()


@pytest.mark.parametrize('auto', [True, False])
def test_annular_positions_and_resume(pipe, monkeypatch, tmp_path, auto):
    args = ['pipe', '--lens', LENS]
    monkeypatch.setattr(sys, 'argv', args + (['--no-dr1-positions'] if auto else []))
    cli = pipe.parse_args()
    assert cli.out_dir.name.endswith('_positions_annular')
    positions = dict(positions=[[.4, 0], [-.4, 0]], threshold_arcsec=.3, min_log_like=-1e10)
    calls = []

    def solve(*args, **kwargs):
        calls.append(kwargs['threshold_arcsec'])
        return positions

    monkeypatch.setattr(pipe, '_solve_position_likelihood', solve)
    image = np.zeros((21, 21))
    image[10, 14:16] = image[10, 6] = 6
    stage = SimpleNamespace(samples=[[1.]], weights=[1.], param_names=['theta_E'])
    medians = dict(theta_E=.45, center_x_lens=0., center_y_lens=0., center_x_src=0., center_y_src=0.)
    for padding, expected in [(cli.arc_padding, [.3, .6]), (0., [.4, .5])]:
        cfg = pipe.PipeConfig(dr1_positions=None if auto else positions,
                              annular_settings={**cli.annular_settings, 'radial_padding': padding})
        meta = pipe.run_arc_mask(image, np.ones_like(image), np.ones((1, 1)), np.zeros_like(image),
                                 stage, medians, image, np.zeros_like(image, dtype=bool),
                                 tmp_path, cfg, skip_done=True)
        diag = meta['arc_mask_info']['diagnostics']
        np.testing.assert_allclose([diag['r_in'], diag['r_out']], expected)
        assert diag['n_matched_components'] == 2
        assert meta['position_likelihood_pix1'] == positions
    assert calls == ([.25, .25] if auto else [])


@pytest.mark.slow
def test_init_mass_penalty(pipe):
    folder = pipe.ROOT / 'data' / LENS
    image, rms, psf, mask = pipe.load_lens_data(folder, 0.1)
    mask |= pipe.make_circular_mask(image.shape, 0.1, 3.5)
    values = []
    for constraint in (None, pipe.load_positions(folder)):
        cfg = pipe.PipeConfig(dr1_positions=constraint)
        model = pipe.build_init_mass_likelihood(image, rms, psf, mask, cfg)
        prior, specs = make_prior_transformation(model)
        q = prior(pipe.jnp.full(len(specs), 0.51))
        loglike = make_likelihood(model, vectorized=True, vectorized_chunk_size=1)
        values.append(float(np.asarray(loglike(np.asarray([q]))).item()))
    assert np.isfinite(values).all()
    assert values[1] < values[0] - 1e6


def test_source_zoom_cli_and_validation(pipe, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['pipe', '--lens', LENS])
    cli = pipe.parse_args()
    assert cli.source_zoom == 'auto'
    assert cli.source_zoom_box is None
    assert cli.source_zoom_quantile == 0.995
    assert cli.source_zoom_min_span == 0.3

    monkeypatch.setattr(sys, 'argv', ['pipe', '--lens', LENS, '--source-zoom', 'full'])
    assert pipe.parse_args().source_zoom == 'full'

    monkeypatch.setattr(sys, 'argv', ['pipe', '--lens', LENS, '--source-zoom-box',
                                      '-0.5', '0.5', '-0.4', '0.4'])
    cli = pipe.parse_args()
    assert cli.source_zoom_box == (-0.5, 0.5, -0.4, 0.4)

    for bad in (
        ['--source-zoom', 'full', '--source-zoom-box', '-0.5', '0.5', '-0.4', '0.4'],
        ['--source-zoom-box', '0.5', '-0.5', '-0.4', '0.4'],
        ['--source-zoom-box', '-0.5', '0.5', '0.4', '-0.4'],
        ['--source-zoom-quantile', '0'],
        ['--source-zoom-quantile', '1'],
        ['--source-zoom-min-span', '0'],
    ):
        monkeypatch.setattr(sys, 'argv', ['pipe', '--lens', LENS] + bad)
        with pytest.raises(SystemExit):
            pipe.parse_args()

    with pytest.raises(ValueError):
        pipe.PipeConfig(source_zoom='bogus')
    with pytest.raises(ValueError):
        pipe.PipeConfig(source_zoom_box=(0, -1, 0, 1))


def test_zoom_rejects_diffuse_outer_noise_but_keeps_two_knots(pipe):
    axis = np.r_[-2., -1., np.linspace(-.3, .3, 31), 1., 2.]
    plane = np.where(np.indices((35, 35)).sum(axis=0) % 2, -.02, .02)
    plane[17, 12], plane[17, 22] = 1., .1
    original = plane.copy()
    xlim, ylim = pipe._source_zoom_limits(axis, axis, plane)
    assert -.4 < xlim[0] < -.1 < .1 < xlim[1] < .4
    assert -.4 < ylim[0] < 0 < ylim[1] < .4
    np.testing.assert_array_equal(plane, original)


def test_replot_cache_only(pipe, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['pipe', '--lens', LENS, '--replot', '--out-dir', str(tmp_path)])
    assert pipe.parse_args().skip_done
    monkeypatch.setattr(pipe, '_run_sampler', lambda *a, **kw: pytest.fail('unexpected sampling'))
    with pytest.raises(SystemExit, match='init_mass'):
        pipe.main()
    assert not list(tmp_path.iterdir())

    stage = SimpleNamespace(param_names=['a'])
    payload = {'extra': {'medians': {'a': 1.}}}
    calls = []
    monkeypatch.setattr(pipe, 'stage_from_payload', lambda data: stage)
    monkeypatch.setattr(pipe, '_plot_pixelized_diagnostics', lambda *a, **kw: calls.append((a, kw)))
    for replot in (False, True):
        cfg = pipe.PipeConfig(replot=replot, source_zoom='full')
        assert pipe._cached_stage(payload, 'pix_src_2', None, tmp_path, cfg) is stage
        assert len(calls) == int(replot)
    args, kwargs = calls[0]
    assert args[2] == {'a': 1.} and args[5] == tmp_path / 'stage_pix_src_2_model.png'
    assert kwargs['source_zoom']['mode'] == 'full'


def test_square_zoom_and_adaptive_inset(pipe):
    axis = np.linspace(-1., 1., 41)
    plane = np.zeros((41, 41))
    plane[20, 20:41] = 1.
    xlim, ylim = pipe._source_zoom_limits(axis, axis, plane)
    assert xlim[1] == pytest.approx(1.)
    assert xlim[1] - xlim[0] == pytest.approx(ylim[1] - ylim[0])
    plane[:10, :10] = 10.
    bounds = pipe._inset_bounds(axis, axis, plane, (-1., 1.), (-1., 1.))
    assert bounds[0] > .5 or bounds[1] > .5


def test_source_zoom_limits(pipe):
    # Uniform grid with a compact source near the center.
    x = np.linspace(-2.0, 2.0, 41)
    y = np.linspace(-2.0, 2.0, 41)
    xx, yy = np.meshgrid(x, y)
    plane = np.exp(-0.5 * ((xx - 0.1) ** 2 + (yy + 0.2) ** 2) / 0.05 ** 2)
    xlim, ylim = pipe._source_zoom_limits(x, y, plane, quantile=0.995, min_span=0.3)
    assert -0.6 < xlim[0] < 0.1 < xlim[1] < 0.8
    assert -0.9 < ylim[0] < -0.2 < ylim[1] < 0.5
    assert xlim[1] - xlim[0] >= 0.3 - 1e-9

    # Single-pixel spike obeys min_span.
    spike = np.zeros_like(plane)
    spike[20, 20] = 1.0
    xlim, ylim = pipe._source_zoom_limits(x, y, spike, quantile=0.995, min_span=0.3)
    assert xlim[1] - xlim[0] == pytest.approx(0.7, abs=1e-9)
    assert ylim[1] - ylim[0] == pytest.approx(0.7, abs=1e-9)

    # Non-uniform (mixture_cdf-like) grid.
    xn = np.concatenate([np.linspace(-2, -0.2, 6), np.linspace(-0.15, 0.15, 5),
                         np.linspace(0.2, 2, 6)])
    yn = np.concatenate([np.linspace(-2, -0.2, 6), np.linspace(-0.15, 0.15, 5),
                         np.linspace(0.2, 2, 6)])
    xxn, yyn = np.meshgrid(xn, yn)
    plane_n = np.exp(-0.5 * ((xxn + 0.05) ** 2 + (yyn - 0.1) ** 2) / 0.05 ** 2)
    xlim, ylim = pipe._source_zoom_limits(xn, yn, plane_n, quantile=0.995, min_span=0.3)
    assert xlim[0] < -0.05 < xlim[1] and ylim[0] < 0.1 < ylim[1]

    # Negative-noise plane falls back to the full grid.
    neg = -np.ones_like(plane)
    xlim, ylim = pipe._source_zoom_limits(x, y, neg)
    np.testing.assert_allclose(xlim, (x[0], x[-1]))
    np.testing.assert_allclose(ylim, (y[0], y[-1]))

    # vmax is computed from the zoom window only.
    plane_flat = np.ones_like(plane)
    plane_flat[0, 0] = 1000.0
    assert pipe._source_zoom_vmax(x, y, plane_flat, xlim, ylim) < 1000.0
    assert pipe._source_zoom_vmax(x, y, plane_flat, (x[0], x[0]), (y[0], y[0])) > 999.0


@pytest.mark.parametrize('mode,box', [('auto', None), ('full', None),
                                      ('auto', (-0.4, 0.4, -0.5, 0.5))])
def test_source_zoom_plot_smoke(pipe, monkeypatch, tmp_path, mode, box):
    import contextlib
    from types import SimpleNamespace

    x_axis = np.linspace(-2.0, 2.0, 21)
    y_axis = np.linspace(-2.0, 2.0, 21)
    xx, yy = np.meshgrid(x_axis, y_axis)
    source_pixels = np.exp(-0.5 * (xx ** 2 + yy ** 2) / 0.05 ** 2).ravel()
    image = np.zeros((21, 21))
    result = SimpleNamespace(
        model_image=image, source_pixels=source_pixels,
        source_grid=SimpleNamespace(x_axis=x_axis, y_axis=y_axis),
    )
    diag = SimpleNamespace(
        valid=True, normalized_residuals=np.zeros_like(image), chi2=0.0,
        lambda_reg=1.0, adaptive_reg_rho=0.0,
    )
    likelihood = SimpleNamespace(
        image_data=image, unmask=np.zeros_like(image, dtype=bool),
        source_model=SimpleNamespace(n=21, source_grid_type='mixture_cdf'),
        has_lens_light=False, phys_model=None,
        evaluate_with_diagnostics=lambda theta, include_components=False: (result, diag),
    )
    monkeypatch.setattr(pipe.ck, 'ActiveContext', lambda *a, **k: contextlib.nullcontext())
    panels = []

    def overlay(source_ax, **kwargs):
        panels.append(source_ax)
        source_ax.plot([-.1, .1], [.1, -.1], '--')

    monkeypatch.setattr(pipe, 'overlay_critical_and_caustics', overlay)
    out = tmp_path / 'plot.png'
    pipe._plot_pixelized_diagnostics(
        'smoke', likelihood, {}, [], 0.1, out,
        source_zoom=dict(mode=mode, box=box, quantile=0.995, min_span=0.3),
    )
    assert out.is_file() and out.stat().st_size > 0
    ax, = panels  # One caustic calculation, including when an inset is present.
    if mode == 'full':
        assert not ax.child_axes
    else:
        inset, = ax.child_axes
        assert inset.collections[0].norm is ax.collections[0].norm
        assert inset.get_xlim()[0] <= -2 and inset.get_xlim()[1] >= 2
        np.testing.assert_allclose(inset.lines[0].get_data(), ax.lines[0].get_data())
        if box:
            np.testing.assert_allclose((*ax.get_xlim(), *ax.get_ylim()), box)
