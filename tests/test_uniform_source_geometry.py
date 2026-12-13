"""Physical source coordinates and image predictions on uniform grids."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel


def _masks():
    detector = np.zeros((7, 7), bool)
    detector[0] = True
    seed = np.ones_like(detector)
    seed[2:5, 2:5] = False
    support = np.zeros_like(detector)
    support[3, 3] = True
    return dict(mask=detector, source_seed_mask=seed, source_support_mask=support)


@pytest.mark.integration
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_implicit_mapping_uses_seed_extent_before_support_and_detector_selection(
    interpolation,
):
    source = PixelizedSourceModel(n=3, log_lambda_reg=0.0, interpolation=interpolation)
    phys = PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source])
    config = SimulatorConfig(
        dpix=1.0, npix=7, nsub=1, psf_kernel=np.ones((1, 1)), **_masks()
    )
    sim = PixelizedLensSimulator(phys, config)
    # The seed patch spans exactly three nodes per axis. All other detector
    # samples land on zero exterior nodes, including for Hermite interpolation.
    expected = np.zeros((7, 7))
    expected[2:5, 2:5] = np.arange(1, 10).reshape(3, 3)
    expected[3, 3] = 0
    prediction = sim.build_mapping_matrix() @ jnp.arange(1, 10)
    np.testing.assert_allclose(prediction, expected[~_masks()["mask"]], atol=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize(
    "backend", [PixelizedImageProbModel, PixelizedImageProbModelOperator]
)
def test_inversion_grid_tracks_trial_shear_only_for_dynamic_boxes(backend, fixed):
    with jax.experimental.enable_x64():
        gamma = ParamU("gamma1", 0.1)
        gamma.to_dynamic()
        source = PixelizedSourceModel(n=5, log_lambda_reg=0.0)
        phys = PhysicalModel(lens_mass=[Shear(gamma, 0.0)], source_light=[source])
        bbox = (-1.5, 2.5, -2.25, 1.75) if fixed else None
        model = backend(
            image_data=np.arange(49).reshape(7, 7) / 49,
            noise_map=np.ones((7, 7)),
            psf_kernel=np.ones((1, 1)),
            dpix=1.0,
            phys_model=phys,
            fixed_source_bbox=bbox,
            **_masks(),
        )

        def predict(g):
            result = model.evaluate(jnp.array([g]))
            return result.source_grid.coordinates, result.model_image

        trials = jnp.array([0.1, 0.2])
        nodes, images = jax.jit(jax.vmap(predict))(trials)
        for i, g in enumerate(trials):
            # Positive gamma1 stretches y by 1+g. The square extent follows y.
            x = np.linspace(-1.5, 2.5, 5) if fixed else np.linspace(-1 - g, 1 + g, 5)
            y = np.linspace(-2.25, 1.75, 5) if fixed else x
            expected = [(xi, yi) for yi in y for xi in x]
            np.testing.assert_allclose(nodes[i], expected, atol=1e-12)
            single_nodes, single_image = predict(g)
            np.testing.assert_allclose(nodes[i], single_nodes, atol=1e-12)
            np.testing.assert_allclose(images[i], single_image, atol=1e-7)
        assert not np.allclose(images[0], images[1])
        slope = jax.grad(lambda g: predict(g)[0][-1, 1])(trials[0])
        np.testing.assert_allclose(slope, 0 if fixed else 1)


@pytest.mark.unit
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_fixed_grid_stencil_samples_moving_rays_in_physical_units(interpolation):
    from TinyLensGpu.utils.lensing import UniformSourceGrid

    grid = UniformSourceGrid.from_bbox(5, (-2, 6, -5, 3))
    np.testing.assert_array_equal(grid.x_axis, [-2, 0, 2, 4, 6])
    np.testing.assert_array_equal(grid.y_axis, [-5, -3, -1, 1, 3])
    x, y = grid.coordinates.T
    values = 3 * x - 2 * y

    def brightness(g):
        weights, indices, _ = grid.stencil(
            jnp.array([1 - g]), jnp.array([-1 - g]), interpolation=interpolation
        )
        return (weights * values[indices]).sum()

    value, slope = jax.jit(jax.value_and_grad(brightness))(0.25)
    np.testing.assert_allclose([value, slope], [4.75, -1], atol=1e-6)
