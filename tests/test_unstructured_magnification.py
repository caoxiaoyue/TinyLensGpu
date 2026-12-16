"""Uniform image-plane area sampling for dynamic dense reconstruction."""

import jax
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear, SIS
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig


def fit(side=8, count=17, *, mass=None, noise=None, psf=None, **options):
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=count,
        unstructured_config=UnstructuredConfig(weighting="uniform", seed=41, bandwidth_scale=12),
        regularization_type="zero-order",
        log_lambda_reg=np.log(2.5),
    )
    image = np.arange(side**2).reshape(side, side) / side**2
    return PixelizedImageProbModel(
        image,
        np.ones_like(image) if noise is None else noise,
        np.ones((1, 1)) if psf is None else psf,
        0.1,
        PhysicalModel(
            lens_mass=[Shear(0.0, 0.0) if mass is None else mass],
            source_light=[source],
        ),
        **options,
    )


def test_uniform_anchors_ignore_noise_reference_and_render_sampling():
    with jax.experimental.enable_x64():
        reference = fit().evaluate()
        assert np.isfinite(reference.log_evidence)
        anchors = reference.source_grid.nodes
        assert anchors.shape == (17, 2)
        ramp = np.arange(64).reshape(8, 8)
        for change in (dict(noise=1 + ramp), dict(adapt_image=ramp), dict(nsub=3)):
            result = fit(**change).evaluate()
            np.testing.assert_array_equal(result.source_grid.nodes, anchors)


def test_centroid_between_disconnected_pixels_stays_on_eligible_area():
    seed_mask = np.ones((8, 8), dtype=bool)
    # With two anchors, one centroid must represent disconnected pixels.
    seed_mask[1, [1, 3, 6]] = False
    model = fit(count=2, source_seed_mask=seed_mask)
    x, y = np.asarray(model.sim_obj.ray_trace_seed())
    row, col = np.floor(np.array([y, x]) / 0.1 + 4).astype(int)
    assert not seed_mask[row, col].any()
    assert len(np.unique(col)) == 2


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(source_seed_mask=np.ones((8, 8), bool)), "source_seed_mask"),
        (dict(source_seed_mask=np.zeros((7, 8), bool)), "source_seed_mask"),
        (dict(mask=np.eye(8, dtype=bool), source_seed_mask=np.zeros((8, 8), bool)), "subset"),
        (dict(source_bbox_padding=0.1), "Bounding box"),
        (dict(source_bbox_outlier_frac=0.1), "Bounding box"),
    ],
)
def test_invalid_automatic_geometry(options, message):
    with pytest.raises(ValueError, match=message):
        fit(**options)


def test_irregular_seed_regions_sample_area_including_subpixel_positions():
    # Equal-height patches with a 1:3 area ratio after removing a hole.
    mask = np.ones((16, 16), dtype=bool)
    mask[2:6, 1:3] = False
    mask[2:6, 8:15] = False
    mask[3:5, 10:12] = True
    model = fit(side=16, count=127, source_seed_mask=mask)
    x, y = np.asarray(model.sim_obj.ray_trace_seed())
    row, col = np.floor(np.array([y, x]) / 0.1 + 8).astype(int)
    assert not mask[row, col].any()
    assert np.unique(np.column_stack((x, y)), axis=0).shape == (127, 2)
    assert np.mean(x < 0) == pytest.approx(0.25, abs=0.04)


def test_sis_projected_density_counts_both_images():
    # The preimage of a source disk of radius r < b is the annulus
    # [b-r, b+r], area 4*pi*b*r. Both annuli fit in the 4x4 field.
    model = fit(side=40, count=1537, mass=SIS(1.0, 0.0, 0.0))
    radius = np.hypot(*model.sim_obj.ray_trace_seed())
    for r in (0.3, 0.6):
        assert np.mean(radius < r) == pytest.approx(4 * np.pi * r / 16, abs=0.02)


def test_psf_halo_renders_without_becoming_a_seed_region():
    mask = np.ones((8, 8), dtype=bool)
    mask[3:5, 3:5] = False
    with jax.experimental.enable_x64():
        reference = None
        for support, expected in ((None, 1.0), (mask, 4 / 9)):
            model = fit(
                count=7,
                mask=mask,
                psf=np.ones((3, 3)) / 9,
                source_support_mask=support,
                nsub=2,
            )
            result = model.evaluate()
            assert np.isfinite(result.log_evidence)
            nodes = result.source_grid.nodes
            assert np.max(np.abs(nodes)) < 0.1
            if reference is not None:
                np.testing.assert_array_equal(nodes, reference)
            reference = nodes
            design, _ = model.sim_obj.design_matrix()
            np.testing.assert_allclose(design @ np.ones(7), expected, atol=1e-10, rtol=0)


def test_automatic_anchors_follow_each_trial_sis_in_dense_evaluation():
    with jax.experimental.enable_x64():
        mass = SIS(0.1, 0.0, 0.0)
        mass.theta_E.to_dynamic()
        anchors = np.column_stack(fit().sim_obj.ray_trace_seed())
        direction = anchors / np.linalg.norm(anchors, axis=1, keepdims=True)
        evaluate = jax.jit(fit(mass=mass).evaluate)
        for radius in (0.1, 0.15):
            result = evaluate(np.array([radius]))
            assert np.isfinite(result.log_evidence)
            np.testing.assert_allclose(
                result.source_grid.nodes, anchors - radius * direction, atol=1e-12
            )
