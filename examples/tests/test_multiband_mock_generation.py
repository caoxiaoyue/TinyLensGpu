"""Check that both multi-band mock CLIs generate usable FITS inputs."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script_name", "output_dir"),
    [
        pytest.param("sim_data.py", "data", id="shared-shapes"),
        pytest.param("sim_data_galfitm.py", "data/galfitm", id="galfitm"),
    ],
)
def test_multiband_mock_generates_fits_for_all_bands(
    examples_dir, tmp_path, script_name, output_dir
):
    source = examples_dir / "lens_src_param_light" / "multiband" / script_name
    # Outputs are relative to the script, so run a copy to protect local data.
    script = shutil.copy(source, tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(examples_dir.parent)
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    result = subprocess.run(
        [sys.executable, script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"

    for band, size in (("g", 200), ("r", 180), ("i", 160)):
        for product, shape in (
            ("image", (size, size)),
            ("noise", (size, size)),
            ("psf", (21, 21)),
        ):
            path = tmp_path / output_dir / f"{band}_{product}.fits"
            data = fits.getdata(path)
            assert data.shape == shape, path
            assert np.isfinite(data).all(), f"{path.name} contains non-finite values"
