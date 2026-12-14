"""Public workflows and native products from the simulated SIS example."""

import numpy as np
from astropy.io import fits


def test_single_step_native_product(tmp_path):
    from examples.unstructured.run import run

    path = tmp_path / "source.fits"
    result = run(path).result
    assert np.isfinite(result.log_evidence) and result.log_evidence > -1e10
    with fits.open(path) as hdus:
        nodes = hdus["SOURCE_NODES"].data
        assert len(nodes) == 32
        np.testing.assert_array_equal(nodes["INTENSITY"], result.source_pixels)
        assert np.all(nodes["AREA"] > 0)
        anchors = hdus["IMAGE_ANCHORS"].data
        xy = np.column_stack([anchors["X"], anchors["Y"]])
        projected = xy * (1 - 0.55 / np.linalg.norm(xy, axis=1, keepdims=True))
        np.testing.assert_allclose(np.column_stack([nodes["X"], nodes["Y"]]), projected)
        valid = hdus["SOURCE_VALID"].data.astype(bool)
        assert valid.any() and not valid.all()
        np.testing.assert_array_equal(np.isfinite(hdus["SOURCE_IMAGE"].data), valid)


def test_brightness_optimization_recovers_sis(tmp_path):
    from examples.unstructured.run import run

    fit = run(tmp_path / "bright.fits", placement="brightness", optimize=True)
    assert fit.result.log_evidence > fit.initial_score + 10
    assert abs(fit.radius - 0.55) < 0.02
    assert np.log(1e-3) < fit.log_strength < np.log(1e5)
    with fits.open(tmp_path / "bright.fits") as hdus:
        assert hdus["SOURCE_NODES"].header["CONFIG PLACEMENT"] == "brightness"


def test_joint_fit_recovers_foreground(tmp_path):
    from examples.unstructured.run import run

    fit = run(tmp_path / "joint.fits", joint=True, optimize=True)
    assert fit.result.log_evidence > fit.initial_score + 10
    np.testing.assert_allclose(fit.result.lens_amplitudes, [0.2], atol=0.03)


def test_operator_joint_recovery(tmp_path):
    from examples.unstructured.run import run

    fit = run(tmp_path / "operator.fits", joint=True, optimize=True, operator=True)
    assert fit.result.solver_info.converged
    assert fit.result.log_evidence > fit.initial_score + 10
    assert abs(fit.radius - 0.55) < 0.02
    np.testing.assert_allclose(fit.result.lens_amplitudes, [0.2], atol=0.03)
