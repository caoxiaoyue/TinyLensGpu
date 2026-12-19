"""Euclid SLaM backend selection without running nested sampling."""

import importlib
from pathlib import Path
import sys

import pytest


@pytest.fixture
def pipe(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "pix_src_demo_operator/pipe/euclid_examples/slam_no_perturber"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("euclid_slam_pipe")


@pytest.mark.parametrize("options, backend, solver", [
    ([], "dense", "cholesky"),
    (["--pixel-solver", "nnls"], "dense", "nnls"),
    (["--backend", "operator"], "operator", "pcg"),
    (["--backend", "operator", "--pixel-solver", "pnpg"], "operator", "pnpg"),
    (["--backend", "operator", "--pixel-solver", "schur_apg"], "operator", "schur_apg"),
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
        assert params["adapt_image"] is image and params["arc_mask"] is mask
        assert params.get("preconditioner_type") == ("gmg" if backend == "operator" else None)
        assert params.get("evidence_logdet") == ("block" if backend == "operator" else None)
        return (None,) * 5

    monkeypatch.setattr(pipe, "run_init_mass", init)
    monkeypatch.setattr(sys, "argv", ["pipe", *options, "--stop-after", "init-mass"])
    pipe.main()


@pytest.mark.parametrize("options", [
    ["--pixel-solver", "pcg"],
    ["--backend", "operator", "--pixel-solver", "nnls"],
    ["--evidence-logdet", "block"],
    ["--pixel-preconditioner", "gmg"],
])
def test_incompatible_options_fail_before_sampling(pipe, monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["pipe", *options])
    with pytest.raises(SystemExit) as exc:
        pipe.parse_args()
    assert exc.value.code == 2
