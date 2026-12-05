"""Regression tests for the auto mask demo and synthetic stress gallery."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("JAX_PLATFORMS", "cpu")
    env["MPLBACKEND"] = "Agg"
    return env


def test_committed_gallery_assets_exist(examples_dir):
    auto_dir = examples_dir / "mask_tool" / "auto"
    assert (auto_dir / "README.md").is_file()
    assert (auto_dir / "demo_basic.py").is_file()
    assert (auto_dir / "run_stress_gallery.py").is_file()
    assert (auto_dir / "stress_gallery.png").is_file()
    assert (auto_dir / "source_bbox_comparison.png").is_file()


@pytest.mark.integration
@pytest.mark.slow
def test_demo_basic_runs_and_creates_png(examples_dir, tmp_path):
    auto_dir = examples_dir / "mask_tool" / "auto"
    proc = subprocess.run(
        [sys.executable, str(auto_dir / "demo_basic.py"), "--out-dir", str(tmp_path)],
        cwd=auto_dir,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[auto-mask] mode=physics_ensemble_hybrid" in proc.stdout
    assert "[image-only fallback] mode=fallback_no_stage_a" in proc.stdout
    assert (tmp_path / "demo_basic.png").is_file()
    assert (tmp_path / "demo_basic.png").stat().st_size > 10_000


@pytest.mark.integration
@pytest.mark.slow
def test_stress_gallery_subset_and_true_epl_alignment(examples_dir, tmp_path):
    auto_dir = examples_dir / "mask_tool" / "auto"
    script = """
import json
import sys
from pathlib import Path
import numpy as np

auto_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
sys.path.insert(0, str(auto_dir))

import run_stress_gallery as gallery

gallery_path, bbox_path, records = gallery.run_gallery(
    out_dir, case_filter=["offcenter_double_faint_ci", "stage_a_misfit"]
)
by_id = {r["case_id"]: r for r in records}

spec = next(
    s for s in gallery.build_stress_specs()
    if s["case_id"] == "offcenter_double_faint_ci"
)
case = gallery.simulate_case(spec, seed=5100)
xx, yy, _ = gallery._coord_grids(case["true_src"].shape, case["dpix"])
iy_pk, ix_pk = np.unravel_index(
    int(np.argmax(case["true_src"])), case["true_src"].shape
)
dists = np.hypot(
    case["true_positions"][:, 0] - xx[iy_pk, ix_pk],
    case["true_positions"][:, 1] - yy[iy_pk, ix_pk],
)
payload = {
    "gallery_path": str(gallery_path),
    "bbox_path": str(bbox_path),
    "off": {
        "auto_mode": by_id["offcenter_double_faint_ci"]["auto_mode"],
        "ci_rec": float(by_id["offcenter_double_faint_ci"]["auto_mask"]["ci_rec"]),
        "true_rec": float(by_id["offcenter_double_faint_ci"]["auto_mask"]["true_rec"]),
    },
    "misfit": {
        "true_rec": float(by_id["stage_a_misfit"]["auto_mask"]["true_rec"]),
    },
    "min_peak_dist": float(np.min(dists)),
}
print("GALLERY_JSON:" + json.dumps(payload))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(auto_dir), str(tmp_path)],
        cwd=auto_dir,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    json_lines = [
        line.removeprefix("GALLERY_JSON:")
        for line in proc.stdout.splitlines()
        if line.startswith("GALLERY_JSON:")
    ]
    assert len(json_lines) == 1, proc.stdout
    payload = json.loads(json_lines[0])

    gallery_path = Path(payload["gallery_path"])
    bbox_path = Path(payload["bbox_path"])
    assert gallery_path.is_file() and gallery_path.stat().st_size > 10_000
    assert bbox_path.is_file() and bbox_path.stat().st_size > 10_000

    off = payload["off"]
    assert off["auto_mode"] == "physics_ensemble_hybrid"
    assert off["ci_rec"] >= 0.95
    assert off["true_rec"] >= 0.95

    misfit = payload["misfit"]
    assert misfit["true_rec"] >= 0.98

    assert payload["min_peak_dist"] < 0.1
