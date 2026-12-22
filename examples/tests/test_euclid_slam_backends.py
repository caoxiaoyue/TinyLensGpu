"""Euclid SLaM backend selection without running nested sampling."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from TinyLensGpu.utils.fast_nnls import mge
from TinyLensGpu.utils.fast_nnls.precision import enable_x64


@pytest.fixture
def pipe(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "pix_src_demo_operator/pipe/euclid_examples/slam_no_perturber"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("euclid_slam_pipe")


@pytest.mark.parametrize("options, backend, solver", [
    ([], "dense", "nnls"),
    (["--pixel-solver", "nnls"], "dense", "nnls"),
    (["--backend", "operator"], "operator", "schur_apg"),
    (["--backend", "operator", "--pixel-solver", "pnpg"], "operator", "pnpg"),
    (["--backend", "operator", "--pixel-solver", "schur_apg"], "operator", "schur_apg"),
    (["--backend", "operator", "--pixel-solver", "pcg"], "operator", "pcg"),
])
def test_backend_dispatch(pipe, monkeypatch, tmp_path, options, backend, solver):
    monkeypatch.setattr(pipe, "ROOT", tmp_path)
    monkeypatch.setattr(pipe, "load_lens_data", lambda *_: (pipe.np.ones((4, 4)), None, None, False))
    monkeypatch.setattr(pipe, "PixelizedImageProbModel", lambda **kw: ("dense", kw))
    monkeypatch.setattr(pipe, "PixelizedImageProbModelOperator", lambda **kw: ("operator", kw))

    def init(image, noise, psf, mask, out_dir, cfg, **kwargs):
        assert out_dir == tmp_path / f"output_slam_{backend}"
        kind, params = pipe.build_pixelized_likelihood(
            cfg, image_data=image, noise_map=noise, psf_kernel=psf, phys_model=None,
            mask=mask, arc_mask=mask, adapt_image=image,
        )
        assert kind == backend and params["solver_type"] == solver
        assert params["evidence_mode"] == "source_only"
        assert params["adapt_image"] is image and params["arc_mask"] is mask
        assert params.get("preconditioner_type") == ("gmg" if backend == "operator" else None)
        assert params.get("evidence_logdet") == ("block" if backend == "operator" else None)
        return (None,) * 5

    monkeypatch.setattr(pipe, "run_init_mass", init)
    monkeypatch.setattr(sys, "argv", ["pipe", *options, "--stop-after", "init-mass"])
    pipe.main()


@pytest.mark.parametrize("options", [
    ["--pixel-solver", "cholesky"],
    ["--pixel-solver", "pcg"],
    ["--backend", "operator", "--pixel-solver", "nnls"],
    ["--evidence-logdet", "block"],
    ["--pixel-preconditioner", "gmg"],
    ["--free-n2"],
])
def test_incompatible_options_fail_before_sampling(pipe, monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["pipe", *options])
    with pytest.raises(SystemExit) as exc:
        pipe.parse_args()
    assert exc.value.code == 2


def test_init_mass_cache_tracks_resolved_solver(pipe, monkeypatch, tmp_path):
    image = np.ones((5, 5), dtype=np.float32)
    mask = np.eye(5, dtype=bool)
    cfg = pipe.PipeConfig(n_gaussians_lens=3, n_gaussians_src=2)
    args = image, image, image[:1, :1], mask, tmp_path, cfg
    stage = pipe.StagePosterior([[1.]], [1.], ["theta_E"], log_z=0.)
    fits = []

    def sample(*args, **kwargs):
        fits.append(1)
        return stage, {"theta_E": 1.}

    model = SimpleNamespace(
        image_data=image, noise_map=image, set_values=lambda _: None,
        forward_model=lambda **kw: (image, image),
    )
    monkeypatch.setattr(pipe, "build_init_mass_likelihood", lambda *a: model)
    monkeypatch.setattr(pipe, "_run_sampler", sample)
    monkeypatch.setattr(pipe, "plot_model_results", lambda *a, **kw: None)

    def run_twice(expected):
        for _ in range(2):
            pipe.run_init_mass(*args, skip_done=True)
        assert len(fits) == expected

    with enable_x64(False):
        monkeypatch.setattr(mge, "unavailable", lambda *_: None)
        run_twice(1)
        monkeypatch.setattr(mge, "_RIDGE", np.float32(3e-7))
        run_twice(2)
        monkeypatch.setattr(mge, "unavailable", lambda *_: "CPU")
        run_twice(3)
    with enable_x64(True):
        run_twice(4)


def test_decoupled_mge_and_shear_priors_and_brightest_pixel(pipe):
    from TinyLensGpu.Inference.build_prior import make_prior_transformation

    cfg = pipe.PipeConfig(n_gaussians_lens=3, n_gaussians_src=2, nsub=1)
    img = pipe.np.zeros((5, 5), dtype=pipe.np.float32)
    noise = pipe.np.ones_like(img)
    psf = pipe.np.array([[1.0]], dtype=pipe.np.float32)
    mask = pipe.np.zeros((5, 5), dtype=bool)
    likelihood = pipe.build_init_mass_likelihood(img, noise, psf, mask, cfg)
    assert likelihood.sim_obj.solver_type == "nnls"
    _, specs = make_prior_transformation(likelihood)
    by_name = {s.name: s for s in specs}

    for name in ("center_x_lens_1", "center_y_lens_1", "center_x_lens_2", "center_y_lens_2"):
        spec = by_name[name]
        assert spec.prior_type == "truncated_gaussian"
        assert spec.settings == (0.0, 0.1)
        assert spec.limits == (-0.3, 0.3)

    for name in ("e1_lens_1", "e2_lens_1", "e1_lens_2", "e2_lens_2"):
        spec = by_name[name]
        assert spec.prior_type == "gaussian"
        assert spec.settings == (0.0, 0.3)
        assert spec.limits == (-0.9, 0.9)

    for name in ("gamma1", "gamma2"):
        spec = by_name[name]
        assert spec.prior_type == "uniform"
        assert spec.settings == (-0.3, 0.3)
        assert spec.limits == (-0.5, 0.5)

    # Check brightest pixel coordinate helper
    peak = pipe.np.zeros((5, 5), dtype=pipe.np.float64)
    peak[1, 4] = 10.0  # y = (1 - 2) * 0.1 = -0.1, x = (4 - 2) * 0.1 = +0.2
    assert pipe._brightest_pixel_xy(peak, 0.1) == pytest.approx((0.2, -0.1))
