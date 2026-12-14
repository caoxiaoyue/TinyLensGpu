"""Default strength calibration for pixelized sources."""

import numpy as np
import pytest

from TinyLensGpu.Inference.build_prior import extract_prior_specs
from TinyLensGpu.PhysicalModel import PixelizedSourceModel


@pytest.mark.parametrize(
    "geometry,order,limits",
    [
        ("pixel", "zero-order", (1e-4, 1e5)),
        ("pixel", "first-order", (1e-4, 1e5)),
        ("pixel", "second-order", (1e-4, 1e5)),
        ("metric_energy", "zero-order", (1e-2, 1e8)),
        ("metric_energy", "first-order", (1e-3, 1e5)),
        ("metric_energy", "second-order", (1e-5, 1e2)),
    ],
)
def test_calibrated_strength_uses_natural_log_support(geometry, order, limits):
    source = PixelizedSourceModel(
        8,
        regularization_geometry=geometry,
        regularization_type=order,
    )
    source.log_lambda_reg.to_dynamic()
    (spec,) = extract_prior_specs(source)
    assert spec.prior_type == "uniform"
    np.testing.assert_allclose(spec.limits, np.log(limits))
    np.testing.assert_allclose([spec.transform(x) for x in (0.0, 1.0)], np.log(limits))


def test_transferred_strength_keeps_its_prior_and_fixed_log_value():
    from TinyLensGpu.Inference import ParamU, StagePosterior
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear

    settings = dict(
        strength_prior="calibrated", regularization_geometry="metric_energy"
    )
    strength = ParamU(
        "strength", -12.0, prior_type="uniform",
        prior_settings=[-20.0, 0.0], limits=[-20.0, 0.0],
    )
    strength.to_dynamic()
    original = PixelizedSourceModel(8, log_lambda_reg=strength, **settings)
    fit = PixelizedImageProbModel(
        np.zeros((8, 8)),
        np.ones((8, 8)),
        np.ones((1, 1)),
        0.2,
        PhysicalModel(lens_mass=[Shear(0.1, 0.03)], source_light=[original]),
    )
    stage = StagePosterior.from_likelihood(
        fit, np.array([[-12.0], [-11.0]]), np.array([0.5, 0.5])
    )
    inherited = stage.gaussian(
        "strength",
        model="PixelizedSource",
        attr="log_lambda_reg",
        target="log_lambda_reg",
        limits=[-15.0, -5.0],
    )
    source = PixelizedSourceModel(8, log_lambda_reg=inherited, **settings)
    (spec,) = extract_prior_specs(source)
    assert spec.prior_type == "gaussian"
    np.testing.assert_allclose(spec.limits, [-15.0, -5.0])
    for value in (-12.0, stage.fixed("strength", target="log_lambda_reg")):
        source = PixelizedSourceModel(8, log_lambda_reg=value, **settings)
        assert not source.log_lambda_reg.dynamic
        assert float(source.log_lambda_reg.value) == -12.0


def test_unknown_strength_prior_cannot_fall_back_to_historical():
    with pytest.raises(ValueError, match="strength_prior"):
        PixelizedSourceModel(8, strength_prior="calibrate")
