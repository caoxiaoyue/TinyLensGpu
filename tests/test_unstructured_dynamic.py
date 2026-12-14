"""Supplied image-plane anchors in dense SIS inversion."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, SIS
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid

ANCHORS = np.array([[0.75, 0], [0, 1.1], [-0.25, 0], [-0.8, -0.6], [0.4, -0.9]])


def fit(
    *, cls=PixelizedImageProbModel, count=ANCHORS.shape[0], dynamic=True, mls_order=0, **geometry
):
    mass = SIS(0.5, 0.0, 0.0)
    if dynamic:
        mass.theta_E.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=count,
        unstructured_config=UnstructuredConfig(mls_order=mls_order),
        regularization_type="zero-order",
        log_lambda_reg=np.log(2.5),
    )
    return cls(
        np.arange(16).reshape(4, 4) / 10,
        np.full((4, 4), 0.2),
        np.ones((1, 1)),
        0.4,
        PhysicalModel(lens_mass=[mass], source_light=[source]),
        nsub=2,
        **geometry,
    )


def test_sis_nodes_follow_mass_through_an_ordered_coincidence():
    with jax.experimental.enable_x64():
        model = fit(image_plane_anchors=ANCHORS)
        evaluate = jax.jit(model.evaluate)
        direction = ANCHORS / np.linalg.norm(ANCHORS, axis=1, keepdims=True)
        for radius in (0.5, 0.42):
            result = evaluate(jnp.array([radius]))
            assert np.isfinite(result.log_evidence)
            assert result.source_pixels.shape == (5,)
            np.testing.assert_allclose(
                result.source_grid.nodes, ANCHORS - radius * direction, atol=1e-12
            )
        # Two different anchors map to (0.25, 0) at radius 0.5, with opposite slopes.
        derivative = jax.jacrev(lambda r: evaluate(jnp.array([r])).source_grid.nodes)
        np.testing.assert_allclose(derivative(0.5), -direction, atol=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        {"fixed_source_grid": UnstructuredGrid(ANCHORS)},
        {"fixed_source_bbox": (-1, 1, -1, 1)},
        {"source_bbox_padding": 0.2},
        {"source_bbox_outlier_frac": 0.1},
        {"image_plane_anchors": ANCHORS.T},
        {"image_plane_anchors": ANCHORS[:-1]},
        {"image_plane_anchors": ANCHORS + 1j},
        {"image_plane_anchors": ANCHORS * np.nan},
    ],
)
def test_invalid_anchor_geometry_rejected_before_tracing(options):
    with pytest.raises(ValueError, match="image_plane_anchors"):
        fit(**({"image_plane_anchors": ANCHORS} | options))


@pytest.mark.parametrize("mls_order", [0, 1])
def test_frozen_replay_isolates_node_motion_in_compiled_evidence_gradient(mls_order):
    from TinyLensGpu.Inference.build_likelihood import make_likelihood

    with jax.experimental.enable_x64():
        moving = fit(image_plane_anchors=ANCHORS, mls_order=mls_order)
        theta = jnp.array([0.42])
        reference = moving.evaluate(theta)
        frozen = fit(fixed_source_grid=reference.source_grid, mls_order=mls_order)
        trial = jnp.array([0.48])
        replay = frozen.evaluate(trial)
        np.testing.assert_array_equal(
            replay.source_grid.nodes, reference.source_grid.nodes
        )
        np.testing.assert_array_equal(
            replay.source_grid.areas, reference.source_grid.areas
        )
        assert not np.allclose(replay.model_image, reference.model_image)
        areas = moving.evaluate(trial).source_grid.areas
        original = reference.source_grid.areas
        assert not np.allclose(areas / areas.sum(), original / original.sum())

        gradients = []
        for model in (moving, frozen):
            likelihood = make_likelihood(model)
            # Invoke the same compiled executable for two mass proposals.
            compiled = jax.jit(jax.value_and_grad(model)).lower(theta).compile()
            value, gradient = compiled(theta)
            np.testing.assert_allclose(value, reference.log_evidence, rtol=1e-10)
            np.testing.assert_allclose(
                compiled(trial)[0], likelihood(trial), rtol=1e-10
            )
            for h in (1e-5, 5e-6):
                fd = (likelihood(theta + h) - likelihood(theta - h)) / (2 * h)
                np.testing.assert_allclose(gradient[0], fd, rtol=1e-5, atol=1e-8)
            gradients.append(gradient[0])
        assert not np.isclose(*gradients)


def test_square_source_rejects_anchors():
    with pytest.raises(ValueError, match="image_plane_anchors"):
        PixelizedImageProbModel(
            np.zeros((4, 4)),
            np.ones((4, 4)),
            np.ones((1, 1)),
            0.4,
            PhysicalModel(
                lens_mass=[SIS(0.5, 0, 0)], source_light=[PixelizedSourceModel(4)]
            ),
            image_plane_anchors=ANCHORS,
        )


def test_design_matrix_geometry_replays_the_same_projected_source():
    with jax.experimental.enable_x64():
        model = fit(image_plane_anchors=ANCHORS, dynamic=False)
        result = model.evaluate()
        simulator = model.sim_obj
        design, bounds = simulator.design_matrix()
        image = simulator.simulate(result.source_pixels, source_bbox=bounds)
        np.testing.assert_allclose(image, result.model_image, rtol=1e-10)
        np.testing.assert_allclose(
            design @ result.source_pixels, image.ravel(), rtol=1e-10
        )
        with pytest.raises(ValueError, match="image_plane_anchors"):
            simulator.design_matrix(source_bbox=(-1, 1, -1, 1))


@pytest.mark.parametrize("operator", [False, True])
def test_single_node_requires_fixed_grid_with_explicit_area(operator):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    cls = PixelizedImageProbModelOperator if operator else PixelizedImageProbModel
    for geometry in (
        {},
        {"image_plane_anchors": ANCHORS[:1]},
        {"fixed_source_grid": UnstructuredGrid(ANCHORS[:1])},
    ):
        with pytest.raises(ValueError, match="n_nodes"):
            fit(cls=cls, count=1, **geometry)
    fixed = UnstructuredGrid(np.zeros((1, 2)), np.ones(1))
    model = fit(cls=cls, count=1, fixed_source_grid=fixed)
    result = model.evaluate(model.get_values())
    assert result.reconstruction_valid
    assert result.evaluate_source(0.0, 0.0)[1]
