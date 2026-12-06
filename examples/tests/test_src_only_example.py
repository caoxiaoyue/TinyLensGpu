"""Regression coverage for the shared source-only examples."""

import gzip
import pickle
import runpy
import sys
import types
from pathlib import Path

import numpy as np


def test_position_mode_preserves_prior_and_adds_position_penalty():
    from examples.src_only_param_light.run_model import build_problem
    from TinyLensGpu.Inference.build_likelihood import make_likelihood
    from TinyLensGpu.Inference.build_prior import make_prior_transformation

    image = np.zeros((12, 12), dtype=np.float32)
    noise = np.ones_like(image)
    psf = np.ones((3, 3), dtype=np.float32) / 9
    image_only = build_problem(image, noise, psf)
    with_positions = build_problem(image, noise, psf, with_positions=True)
    prior, specs = make_prior_transformation(image_only)
    _, position_specs = make_prior_transformation(with_positions)

    assert specs == position_specs
    assert len(specs) == 11
    assert not image_only._has_pos_penalty
    assert with_positions._has_pos_penalty

    theta = np.array(prior(np.full(len(specs), 0.5)))
    theta[0] = 0.1
    loglike = make_likelihood(image_only)(theta)
    position_loglike = make_likelihood(with_positions)(theta)
    assert np.isfinite(loglike)
    assert position_loglike < loglike - 1e6


def test_both_modes_share_input_and_keep_outputs_separate(tmp_path, monkeypatch):
    from examples.src_only_param_light import run_model

    calls = []
    monkeypatch.setattr(run_model, "SCRIPT_DIR", tmp_path)
    monkeypatch.setattr(
        run_model,
        "load_lens_data",
        lambda **paths: calls.append(paths) or (None, None, None, None),
    )

    class FakeProblem:
        def get_linear_solved_params(self, _params):
            return {}

    def build_problem(*_args, with_positions=False):
        calls.append(with_positions)
        return FakeProblem()

    class FakeSampler:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self, **_kwargs):
            pass

    monkeypatch.setattr(run_model, "build_problem", build_problem)
    monkeypatch.setattr(
        run_model,
        "make_prior_transformation",
        lambda _model: (None, [types.SimpleNamespace(name="theta", describe=lambda: "prior")]),
    )
    monkeypatch.setattr(run_model, "make_likelihood", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run_model, "Sampler", FakeSampler)
    monkeypatch.setattr(
        run_model,
        "nautilus_posterior_summary",
        lambda *_args: (
            np.array([[1.0]]),
            np.array([1.0]),
            {"theta": np.array([0.5, 1.0, 1.5])},
            -2.0,
        ),
    )
    monkeypatch.setattr(
        run_model,
        "plot_model_results",
        lambda *_args, save_path, **_kwargs: Path(save_path).write_text("plot"),
    )

    run_model.main()
    run_model.main(with_positions=True)

    assert calls[0] == calls[2]
    assert calls[0]["image_path"] == str(tmp_path / "data" / "image.fits")
    assert calls[1::2] == [False, True]
    for mode in ("image_only", "poslike"):
        output = tmp_path / "output" / mode
        assert (output / "result_samples.csv").exists()
        assert (output / "result_summary.csv").exists()
        assert (output / "model_visualization.png").exists()
        with gzip.open(output / "results.pkl.gz", "rb") as stream:
            assert pickle.load(stream)["log_z"] == -2.0


def test_position_entrypoints_dispatch_to_shared_implementations(monkeypatch):
    from examples.src_only_param_light import run_model

    calls = []
    monkeypatch.setitem(
        sys.modules,
        "run_model",
        types.SimpleNamespace(main=lambda **kwargs: calls.append(kwargs)),
    )
    monkeypatch.setitem(
        sys.modules,
        "sim_data",
        types.SimpleNamespace(main=lambda **kwargs: calls.append(kwargs)),
    )
    runpy.run_path(str(run_model.SCRIPT_DIR / "run_model_poslike.py"), run_name="__main__")
    runpy.run_path(str(run_model.SCRIPT_DIR / "sim_data_poslike.py"), run_name="__main__")

    assert calls == [{"with_positions": True}, {"show_positions": True}]


def test_mock_generation_can_show_positions_without_changing_data(tmp_path, monkeypatch):
    from astropy.io import fits
    from examples.src_only_param_light import run_model, sim_data

    class FakeSimulator:
        def __init__(self, _model, _config):
            pass

        def simulate(self):
            return np.ones((200, 200))

    scatter_calls = []
    monkeypatch.setattr(sim_data, "LensSimulator", FakeSimulator)
    monkeypatch.setattr(sim_data.plt, "show", lambda: None)
    monkeypatch.setattr(
        sim_data.plt, "scatter", lambda x, y, **_kwargs: scatter_calls.append((x, y))
    )
    monkeypatch.setattr(
        sim_data.np.random, "normal", lambda _mean, sigma: np.zeros_like(sigma)
    )

    image_dir = tmp_path / "image"
    position_dir = tmp_path / "positions"
    sim_data.main(data_dir=image_dir)
    sim_data.main(data_dir=position_dir, show_positions=True)
    sim_data.plt.close("all")

    for filename in ("image.fits", "noise.fits", "psf.fits"):
        np.testing.assert_array_equal(
            fits.getdata(image_dir / filename), fits.getdata(position_dir / filename)
        )
    assert len(scatter_calls) == 1
    np.testing.assert_allclose(np.column_stack(scatter_calls[0]), run_model.IMAGE_POSITIONS)
