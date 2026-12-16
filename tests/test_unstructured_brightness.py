"""Image-plane sampling under zero shear, so source nodes equal anchors."""

import jax
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig


def scene():
    image = np.zeros((20, 20))
    image[4:8, 2:6] = image[12:16, 14:18] = 5
    image[9:11, :] = 0.5
    return image


def fit(placement="uniform", count=101, noise=None, settings=None, **kwargs):
    image = scene()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=count,
        unstructured_config=UnstructuredConfig(
            weighting=placement, seed=41, bandwidth_scale=12, **(settings or {})
        ),
        regularization_type="zero-order",
        log_lambda_reg=np.log(2.5),
    )
    return PixelizedImageProbModel(
        image,
        np.ones_like(image) if noise is None else noise,
        np.ones((1, 1)),
        0.1,
        PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source]),
        **kwargs,
    )


def regions(nodes):
    col, row = np.floor(np.asarray(nodes).T / 0.1 + 10).astype(int)
    return scene()[row, col]


def test_brightness_reconstructs_with_separate_or_shared_reference():
    with jax.experimental.enable_x64():
        shared = fit("brightness", adapt_image=scene()).evaluate()
        separate = fit(
            "brightness", source_seed_image=scene(), adapt_image=np.ones_like(scene())
        ).evaluate()
        assert np.isfinite(shared.log_evidence)
        np.testing.assert_array_equal(shared.source_grid.nodes, separate.source_grid.nodes)
        np.testing.assert_array_equal(shared.model_image, separate.model_image)
        levels = regions(shared.source_grid.nodes)
        assert np.mean(levels == 5) > 0.65
        assert np.any(levels == 0.5)


def anchors(*args, **kwargs):
    return np.column_stack(fit(*args, **kwargs).sim_obj.ray_trace_seed())


def test_excess_snr_selects_only_the_low_noise_knot():
    noise = np.ones_like(scene())
    noise[:, 10:] = 3
    options = dict(source_seed_image=scene(), settings=dict(mixing_fraction=1))
    bright = anchors("brightness", **options)
    np.testing.assert_array_equal(bright, anchors("brightness", noise=noise, **options))
    assert np.mean(bright[:, 0] > 0) == pytest.approx(0.5, abs=0.03)
    snr = anchors("snr", noise=noise, **options)
    assert np.all(snr[:, 0] < 0)
    assert np.all(regions(snr) == 5)


def test_custom_weights_match_power_and_uniform_limits():
    assert UnstructuredConfig().weighting == "brightness"
    np.testing.assert_array_equal(
        anchors("custom", source_seed_weights=scene()),
        anchors("brightness", adapt_image=scene()),
    )
    weights = scene() ** 2
    np.testing.assert_array_equal(
        anchors("custom", source_seed_weights=weights),
        anchors("brightness", source_seed_image=scene(), nsub=2, settings=dict(power=2)),
    )
    uniform = anchors()
    for values, alpha in ((weights, 0), (weights * 0, 1), (np.ones_like(weights), 0.8)):
        np.testing.assert_array_equal(
            anchors("custom", source_seed_weights=values, settings=dict(mixing_fraction=alpha)),
            uniform,
        )
    np.testing.assert_array_equal(anchors("snr", adapt_image=-scene()), uniform)


@pytest.mark.parametrize(
    "placement, options, message",
    [
        ("brightness", {}, "source_seed_image"),
        ("brightness", dict(adapt_image=scene()[:, :-1]), "shape"),
        ("brightness", dict(source_seed_image=np.full_like(scene(), np.nan)), "finite"),
        ("brightness", dict(source_seed_image=scene().astype(complex)), "real"),
        ("brightness", dict(source_seed_image=scene() * 1e200, settings=dict(power=2)), "finite"),
        ("custom", {}, "source_seed_weights"),
        ("custom", dict(source_seed_weights=-scene()), "nonnegative"),
        ("custom", dict(source_seed_weights=np.full_like(scene(), np.inf)), "finite"),
        ("snr", dict(adapt_image=scene(), noise=np.full_like(scene(), np.nan)), "noise"),
        ("snr", dict(adapt_image=scene(), noise=np.zeros_like(scene())), "noise"),
    ],
)
def test_invalid_placement_inputs(placement, options, message):
    with pytest.raises(ValueError, match=message):
        fit(placement, **options)


def test_mixed_density_matches_knot_arc_and_background_fractions():
    levels = regions(anchors("brightness", count=401, source_seed_image=scene(), settings=dict(power=2)))
    measured = np.array([np.mean(levels == level) for level in (5, 0.5, 0)])
    # 32 knot pixels, 40 arc pixels, 328 background. Squared brightness
    # totals 800 and 10, respectively, before adding 20% uniform sampling.
    expected = np.array([0.80612346, 0.02987654, 0.164])
    assert np.sum(abs(measured - expected)) / 2 < 0.03


def test_custom_sampling_resolves_one_pixel_inside_seed_mask():
    weights = np.zeros_like(scene())
    weights[0, 0] = 1000
    weights[2, 5] = 1
    mask = np.zeros_like(weights, dtype=bool)
    mask[0, 0] = True
    sites = anchors(
        "custom", source_seed_mask=mask, source_seed_weights=weights,
        settings=dict(mixing_fraction=1),
    )
    assert np.unique(sites, axis=0).shape == (101, 2)
    assert np.all(np.floor(sites / 0.1 + 10) == [5, 2])
