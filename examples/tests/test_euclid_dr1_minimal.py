"""Unit and stage-flow regression tests for ``examples/pix_src_demo_operator/pipe/euclid_dr1_minimal``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def _pipe_dir(examples_dir: Path) -> Path:
    return examples_dir / "pix_src_demo_operator" / "pipe" / "euclid_dr1_minimal"


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("JAX_PLATFORMS", "cpu")
    env["MPLBACKEND"] = "Agg"
    return env


@pytest.mark.unit
def test_core_noise_masks_and_rescaling(examples_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(_pipe_dir(examples_dir)))
    import core_noise

    shape = (31, 31)
    dpix = 0.1
    circ = core_noise.make_circular_mask(shape, dpix, 1.0)
    ann = core_noise.make_annular_mask(shape, dpix, 0.3, 1.0)
    assert circ.dtype == bool and ann.dtype == bool
    assert np.count_nonzero(~ann) < np.count_nonzero(~circ)
    assert core_noise.adaptive_inner_radius(1.0) == pytest.approx(0.30)
    assert core_noise.adaptive_inner_radius(0.5) == pytest.approx(0.175)

    xx, yy, rr = core_noise.coordinate_grids(shape, dpix, center_xy=(0.0, 0.0))
    noise = np.full(shape, 0.1, dtype=np.float64)
    model_lens = 50.0 * np.exp(-0.5 * (rr / 0.25) ** 2)
    model_src = 5.0 * np.exp(-0.5 * ((rr - 1.0) / 0.12) ** 2)
    fit_mask = core_noise.make_annular_mask(shape, dpix, 0.3, 1.4)

    r_in, r_out = core_noise.arc_seed_radii(model_src, noise, fit_mask, dpix, (0.0, 0.0))
    assert 0.3 <= r_in < 1.0 < r_out <= 1.65

    # Inject a bright core systematic residual strictly inside r < r_core = 0.35.
    img = model_lens + model_src + np.where(rr < 0.35, 0.25 * model_lens, 0.0)
    rescaled, info = core_noise.build_core_rescaled_noise_map(
        img, noise, model_lens, model_src, (0.0, 0.0), dpix, r_core=0.35,
    )
    assert info["triggered"] is True
    assert info["f_sys"] > 0.0
    assert np.all(rescaled[rr < 0.35] >= noise[rr < 0.35])
    np.testing.assert_array_equal(rescaled[rr >= 0.35], noise[rr >= 0.35])


@pytest.mark.integration
def test_euclid_dr1_pipe_cli_and_stage_flow(examples_dir, tmp_path):
    pipe_dir = _pipe_dir(examples_dir)
    script = """
import json
import sys
from pathlib import Path
import numpy as np

pipe_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
sys.path.insert(0, str(pipe_dir))

import euclid_dr1_pipe as pipe
from TinyLensGpu.example_support import resolve_stage_source_interpolation, save_stage

# 1. CLI parsing including --source-interpolation
sys.argv = [
    "euclid_dr1_pipe.py",
    "--mock",
    "--fast",
    "--stop-after", "b",
    "--source-interpolation", "cubic_hermite",
]
args = pipe.parse_args()
assert args.mock is True
assert args.fast is True
assert args.stop_after == "b"
assert args.source_interpolation == "cubic_hermite"

# 2. Build Stage-A likelihood on tiny 41x41 nsub=1 mock and verify ADR-0002 unit amplitudes
image_data, noise_map, psf_kernel, external_mask, truth = pipe.generate_mock_euclid_lens(
    npix=41, dpix=0.12, nsub=1, seed=7,
)
cfg = pipe.PipeConfig(
    dpix=0.12, nsub=1, nsub_pix=1, nsrc=20, n_gaussians_lens=4, n_gaussians_src=4,
    source_interpolation=args.source_interpolation,
)
circ_mask = pipe.make_circular_mask(image_data.shape, cfg.dpix, cfg.r_out_default)
prob_a = pipe.build_stage_a_likelihood(image_data, noise_map, psf_kernel, circ_mask, cfg)
assert prob_a.use_linear is True
assert prob_a.sim_obj.solver_type == "nnls"
assert all(float(c.flux.value) == 1.0 and not c.flux.dynamic for c in prob_a.phys_model.lens_light)

# 3. Run Stage B and verify artifacts + skip_done cache reuse
_, _, rr = pipe.coordinate_grids(image_data.shape, cfg.dpix, center_xy=(0.02, -0.01))
lens_light_est = 0.0 * np.asarray(image_data, dtype=np.float64)
ring_signal = np.where((rr >= 0.7) & (rr <= 1.5), 10.0 * noise_map, 0.0)
synth_img = np.asarray(image_data, dtype=np.float64) * 0.0 + ring_signal

pipe._solve_position_likelihood = lambda *a, **k: {
    "positions": [[1.1, 0.0], [-1.1, 0.0]],
    "threshold_arcsec": 0.25,
    "min_log_like": -1e10,
}
medians_a = {
    "theta_E": float(truth["theta_E"]),
    "center_x_lens": 0.02,
    "center_y_lens": -0.01,
    "center_x_src": 0.08,
    "center_y_src": -0.06,
}
out_dir.mkdir(parents=True, exist_ok=True)
meta1 = pipe.run_stage_b(
    synth_img, noise_map, lens_light_est, medians_a, external_mask, out_dir, cfg,
    psf_kernel=psf_kernel, source_light_model=ring_signal, skip_done=False,
)
meta2 = pipe.run_stage_b(
    synth_img, noise_map, lens_light_est, medians_a, external_mask, out_dir, cfg,
    psf_kernel=psf_kernel, source_light_model=ring_signal, skip_done=True,
)
assert meta1 == meta2
assert meta1["arc_mask_method"] == "auto"
assert isinstance(meta1["arc_mask_info"], dict)

manual_dir = out_dir / "manual_seed"
manual_dir.mkdir(parents=True, exist_ok=True)
cfg_manual = pipe.PipeConfig(
    dpix=0.12, nsub=1, nsub_pix=1, nsrc=20, n_gaussians_lens=4, n_gaussians_src=4,
    seed_radii=(0.7, 1.4), source_interpolation=args.source_interpolation,
)
meta_manual = pipe.run_stage_b(
    synth_img, noise_map, lens_light_est, medians_a, external_mask, manual_dir, cfg_manual,
    psf_kernel=psf_kernel, skip_done=False,
)
assert meta_manual["arc_mask_method"] == "manual_annulus"
assert meta_manual["arc_mask_info"] is None

# Verify PixelizedImageProbModelOperator receives both source_seed_mask and source_support_mask
import inspect
for fn in (pipe.run_stage_c, pipe.run_stage_d, pipe.run_stage_f):
    src_txt = inspect.getsource(fn)
    assert "source_seed_mask=source_seed_mask" in src_txt
    assert "source_support_mask=source_seed_mask" in src_txt

# 4. Checkpoint interpolation provenance & conflict check
storage = pipe._storage(out_dir, "cubic_hermite")
save_stage(storage, "a", samples=[[1.0]], weights=[1.0], param_names=["theta_E"], log_z=0.0, extra={})
resumed = resolve_stage_source_interpolation(out_dir, ("a", "c", "d", "f"), requested=None, resume=True)
assert resumed == "cubic_hermite"
try:
    resolve_stage_source_interpolation(out_dir, ("a", "c", "d", "f"), requested="bilinear", resume=True)
    raise AssertionError("Expected ValueError on conflicting source_interpolation")
except ValueError:
    pass

print("PIPE_TEST_JSON:" + json.dumps({
    "meta_exists": (out_dir / "stage_b_meta.json").is_file(),
    "seed_exists": (out_dir / "stage_b_source_seed_mask.fits").is_file(),
    "sub_exists": (out_dir / "stage_b_lens_subtracted.fits").is_file(),
    "png_exists": (out_dir / "stage_b_check.png").is_file(),
    "seed_pixels": meta1["source_seed_pixels"],
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(pipe_dir), str(tmp_path)],
        cwd=pipe_dir,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [
        line.removeprefix("PIPE_TEST_JSON:")
        for line in proc.stdout.splitlines()
        if line.startswith("PIPE_TEST_JSON:")
    ]
    assert len(lines) == 1, proc.stdout
    res = json.loads(lines[0])
    assert res["meta_exists"] is True
    assert res["seed_exists"] is True
    assert res["sub_exists"] is True
    assert res["png_exists"] is True
    assert res["seed_pixels"] >= 2
