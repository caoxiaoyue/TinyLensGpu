"""Dynamic and fixed MixCDF source geometry and reconstruction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import MixtureCDFConfig


@pytest.mark.unit
def test_native_seed_weight_is_shared_in_subgrid_raster_order():
    source = PixelizedSourceModel(n=5, source_grid_type="mixture_cdf")
    config = source.mixture_cdf_config
    assert config == MixtureCDFConfig(
        mixing_fraction=0.85,
        kernels_per_axis=24,
        bandwidth_multiplier=1.2,
        weighting="brightness",
        snr_threshold=2,
        power=1,
    )
    reference = np.array([[8, 5], [100, 1]])
    noise = np.array([[2, 1], [1, 1]])
    mask = np.array([[False, False], [True, False]])
    np.testing.assert_array_equal(config.seed_weights(reference, None, mask), [8, 5, 1])
    np.testing.assert_array_equal(config.seed_weights(-reference, None, mask), [0, 0, 0])
    uniform = MixtureCDFConfig(weighting="uniform")
    np.testing.assert_array_equal(uniform.seed_weights(None, None, mask, 2), np.full(12, 0.25))
    with pytest.raises(ValueError, match="weighting"):
        MixtureCDFConfig(weighting="custom")
    config = MixtureCDFConfig(weighting="snr", power=2)
    for nsub in (1, 2, 4):
        weights = config.seed_weights(reference, noise, mask, nsub)
        np.testing.assert_allclose(
            weights[: 2 * nsub**2].reshape(nsub, 2, nsub).sum((0, 2)), [4, 9]
        )
        np.testing.assert_array_equal(weights[2 * nsub**2 :], 0)


@pytest.mark.unit
@pytest.mark.parametrize("mix, weight", [(0.85, 1.0), (0.0, 1.0), (0.85, 0.0)])
def test_sparse_marginals_are_normalized_and_invertible(mix, weight):
    config = MixtureCDFConfig(mixing_fraction=mix)
    grid = config.grid(
        65,
        (-2.0, 2.0, 1.0, 5.0),
        jnp.array([1.0]),
        jnp.array([2.0]),
        jnp.array([weight]),
    )
    for axis, marginal, start, peak in (
        (grid.x_axis, grid.x_map, -2, 1),
        (grid.y_axis, grid.y_map, 1, 2),
    ):
        np.testing.assert_array_equal(axis[[0, -1],], [start, start + 4])
        assert np.all(np.diff(axis) > 0)
        np.testing.assert_allclose(
            marginal.forward(axis), np.linspace(0, 1, 65), atol=2e-6
        )
        physical = jnp.linspace(start, start + 4, 37)
        np.testing.assert_allclose(
            marginal.inverse(marginal.forward(physical)), physical, atol=5e-6
        )
        if mix * weight:
            assert np.count_nonzero(abs(axis - peak) < 0.5) > 32
        else:
            np.testing.assert_allclose(
                axis, np.linspace(start, start + 4, 65), atol=1e-6
            )


def _model(reference, interpolation="bilinear", backend=None, *,
           projection_n=None, rho=0.0, n=7, source_options=None, **kwargs):
    from TinyLensGpu.Inference import ParamU
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear

    gamma = ParamU("gamma1", 0.13)
    gamma.to_dynamic()
    source = PixelizedSourceModel(
        n=n,
        adaptive_reg_projection_n=projection_n,
        adaptive_reg_rho=rho,
        log_lambda_reg=0.0,
        source_grid_type="mixture_cdf",
        interpolation=interpolation,
        **(source_options or {}),
    )
    phys = PhysicalModel(lens_mass=[Shear(gamma, 0.03)], source_light=[source])
    detector = np.zeros((7, 7), bool)
    detector[0] = True
    seed = np.ones_like(detector)
    seed[1:6, 1:6] = False
    support = np.zeros_like(detector)
    support[3, 4] = True
    return (backend or PixelizedImageProbModel)(
        image_data=np.arange(49.0).reshape(7, 7) / 10,
        noise_map=np.ones((7, 7)),
        dpix=1.0,
        nsub=2,
        psf_kernel=np.ones((1, 1)),
        phys_model=phys,
        adapt_image=reference,
        mask=detector,
        source_seed_mask=seed,
        source_support_mask=support,
        source_bbox_padding=0.08,
        **kwargs,
    )


@pytest.mark.integration
def test_uniform_image_weights_need_no_reference_and_still_follow_rays():
    options = dict(mixture_cdf_config=MixtureCDFConfig(weighting="uniform"))
    model = _model(None, source_options=options)
    theta = jnp.array([0.137])
    grid = model.evaluate(theta).source_grid
    constant = _model(np.ones((7, 7))).evaluate(theta).source_grid
    np.testing.assert_allclose(grid.x_axis, constant.x_axis)
    assert not np.allclose(np.diff(grid.x_axis), np.diff(grid.x_axis)[0])
    with pytest.raises(ValueError, match="adapt_image"):
        _model(None, source_options=options, rho=1.0)


@pytest.mark.integration
def test_dynamic_grid_requires_reference_and_rejects_fixed_box():
    with pytest.raises(ValueError, match="adapt_image"):
        _model(None)
    with pytest.raises(ValueError, match="fixed_source_bbox"):
        _model(np.ones((7, 7)), fixed_source_bbox=(-1.0, 1.0, -1.0, 1.0))


@pytest.mark.integration
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_dynamic_reconstruction_and_grid_differentiate_at_fixed_shape(interpolation):
    with jax.experimental.enable_x64():
        reference = np.zeros((7, 7))
        reference[3, 4] = 10.0  # Excluded from rendering, included in placement.
        reference[3, 0] = 1e4  # Outside the seed mask.
        model = _model(reference, interpolation, solver_type="cholesky")

        def predict(g):
            result = model.evaluate(jnp.array([g]))
            return result.source_grid.x_axis, result.model_image

        g = jnp.array(0.137)
        (axis, image), slopes = jax.jit(
            lambda t: jax.jvp(predict, (t,), (jnp.ones_like(t),))
        )(g)
        assert axis.shape == (7,) and image.shape == (7, 7)
        assert axis[3] > 0.5
        np.testing.assert_allclose(image[3, 4], 0, atol=1e-12)
        np.testing.assert_array_equal(image[0], 0)
        assert np.linalg.norm(image) > 0
        step = 1e-5
        plus, minus = jax.jit(
            jax.vmap(lambda t: jnp.concatenate([v.ravel() for v in predict(t)]))
        )(jnp.array([g + step, g - step]))
        assert abs(slopes[0][3]) > 0.1
        np.testing.assert_allclose(
            np.concatenate([v.ravel() for v in slopes]),
            (plus - minus) / (2 * step),
            atol=2e-6,
            rtol=2e-5,
        )


@pytest.mark.integration
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_operator_and_source_light_use_reconstructed_coordinate_map(interpolation):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        reference = np.zeros((7, 7))
        reference[2, 4] = 9.0
        model = _model(reference, interpolation, solver_type="cholesky")
        operator = _model(reference, interpolation, PixelizedImageProbModelOperator)
        theta = jnp.array([0.137])
        dense = jax.jit(model.evaluate)(theta)
        result = jax.jit(operator.evaluate)(theta)
        np.testing.assert_allclose(
            result.source_grid.coordinates, dense.source_grid.coordinates
        )
        np.testing.assert_allclose(result.model_image, dense.model_image, atol=1e-4)
        x, y = result.source_grid.coordinates.T
        brightness = model.source_model.light(
            x, y, result.source_pixels, result.source_grid
        )
        np.testing.assert_allclose(brightness, result.source_pixels, atol=1e-10)
        from_bounds = model.source_model.light(
            x, y, result.source_pixels, result.source_bbox
        )
        np.testing.assert_allclose(from_bounds, brightness, atol=1e-10)


@pytest.mark.boundary
def test_one_offset_seed_still_gives_distinct_float32_nodes():
    from TinyLensGpu.ForwardSimulation import SimulatorConfig
    from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear

    source = PixelizedSourceModel(n=64, source_grid_type="mixture_cdf")
    seed = np.ones((5, 5), bool)
    seed[3, 4] = False
    with jax.experimental.disable_x64():
        simulator = PixelizedLensSimulator(
            PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source]),
            SimulatorConfig(
                dpix=1.0,
                npix=5,
                source_seed_mask=seed,
                adapt_image=np.full((5, 5), 5.0),
                noise_map=np.ones((5, 5)),
            ),
        )
        bbox = simulator.infer_source_bbox(*simulator.ray_trace_seed())
        grid = source.mixture_cdf_config.grid(
            source.n,
            bbox,
            *simulator.ray_trace_seed(),
            jnp.ones(1),
        )
        for axis in (grid.x_axis, grid.y_axis):
            assert np.all(np.diff(axis) > 0)


@pytest.mark.integration
def test_mixcdf_keeps_six_field_inversion_and_four_bound_unpacking():
    result = jax.jit(_model(np.full((7, 7), 5.0)).evaluate)(jnp.array([0.12]))
    _, _, _, _, bounds, _ = result
    xmin, xmax, ymin, ymax = bounds
    grid = result.source_grid
    np.testing.assert_array_equal(
        [xmin, xmax, ymin, ymax],
        [grid.x_axis[0], grid.x_axis[-1], grid.y_axis[0], grid.y_axis[-1]],
    )


@pytest.mark.unit
def test_empty_seed_region_has_no_extent():
    with pytest.raises(ValueError, match="source_seed_mask"):
        MixtureCDFConfig().seed_weights(
            np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2), bool)
        )


@pytest.mark.unit
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_stencil_reproduces_affine_unit_brightness_inside_grid(interpolation):
    config = MixtureCDFConfig(kernels_per_axis=12, bandwidth_multiplier=1.5)
    grid = config.grid(
        17, (0.0, 1.0, 0.0, 1.0), jnp.array([0.7]), jnp.array([0.3]), jnp.ones(1)
    )
    x = grid.x_map.inverse(jnp.array([0.43]))
    y = grid.y_map.inverse(jnp.array([0.62]))
    weights, indices, _ = grid.stencil(x, y, interpolation=interpolation)
    unit = jnp.linspace(0.0, 1.0, 17)
    brightness = (unit[None, :] + 2 * unit[:, None]).ravel()
    np.testing.assert_allclose(jnp.sum(weights * brightness[indices]), 1.67, atol=2e-6)


@pytest.mark.integration
@pytest.mark.parametrize("operator", [False, True])
def test_fixed_mixcdf_reuses_reference_map_while_rays_and_image_move(operator):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    reference = np.zeros((7, 7))
    reference[2, 4] = 9.0
    theta = jnp.array([0.137])
    original = jax.jit(_model(reference).evaluate)(theta)
    grid = original.source_grid
    fixed = _model(
        None,
        backend=PixelizedImageProbModelOperator if operator else None,
        fixed_source_grid=grid,
    )
    evaluate = jax.jit(fixed.evaluate)
    same = evaluate(theta)
    trial = evaluate(jnp.array([0.21]))
    np.testing.assert_allclose(same.model_image, original.model_image, atol=2e-4)
    assert not np.allclose(trial.model_image, same.model_image)
    np.testing.assert_array_equal(trial.source_grid.coordinates, grid.coordinates)
    for axis in ("x_map", "y_map"):
        points = jnp.linspace(-2, 2, 31)
        np.testing.assert_array_equal(
            getattr(trial.source_grid, axis).forward(points),
            getattr(grid, axis).forward(points),
        )
    rays = fixed.phys_model.deflection
    x, y = jnp.array([1.0]), jnp.array([0.5])
    assert not np.allclose(rays(x, y, theta), rays(x, y, jnp.array([0.21])))


@pytest.mark.boundary
def test_fixed_mixcdf_requires_complete_consistent_reference_geometry():
    grid = MixtureCDFConfig().grid(
        7, (-1.0, 1.0, -1.0, 1.0), jnp.array([0.4]), jnp.array([-0.3]), jnp.ones(1)
    )
    for invalid in (
        (grid.x_axis, grid.y_axis),
        grid._replace(x_map=None),
        grid._replace(y_map=grid.y_map._replace(coefficients=None)),
        grid._replace(y_axis=grid.y_axis[:-1]),
        grid._replace(x_axis=grid.x_axis[::-1]),
        grid._replace(y_axis=grid.y_axis.at[-1].set(1.1)),
        grid._replace(x_axis=grid.x_axis.at[0].set(-jnp.inf)),
        grid._replace(y_map=grid.x_map),
    ):
        with pytest.raises(ValueError, match="fixed_source_grid"):
            _model(None, fixed_source_grid=invalid)
    with pytest.raises(ValueError, match="fixed_source_bbox"):
        _model(None, fixed_source_grid=grid, fixed_source_bbox=(-1, 1, -1, 1))


@pytest.mark.integration
@pytest.mark.parametrize("operator", [False, True])
def test_fixed_mixcdf_projects_brightness_at_trial_mass(operator):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    reference = np.arange(49.0).reshape(7, 7) / 10
    theta = jnp.array([0.137])
    dynamic, diagnostics = _model(reference, rho=0.5).evaluate_with_diagnostics(theta)
    fixed = _model(
        reference,
        backend=PixelizedImageProbModelOperator if operator else None,
        fixed_source_grid=dynamic.source_grid,
        rho=0.5,
    )
    _, same = fixed.evaluate_with_diagnostics(theta)
    _, trial = fixed.evaluate_with_diagnostics(jnp.array([0.21]))
    # GPU scatter reductions can differ by a few float32 ulps between runs.
    np.testing.assert_allclose(
        same.regularization_scale, diagnostics.regularization_scale,
        rtol=4 * np.finfo(np.float32).eps,
    )
    assert not np.allclose(trial.regularization_scale, same.regularization_scale)


@pytest.mark.integration
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
def test_fixed_mixcdf_mass_gradient_matches_centered_difference(interpolation):
    with jax.experimental.enable_x64():
        reference = np.arange(49.0).reshape(7, 7) / 10
        grid = _model(reference).evaluate(jnp.array([0.137])).source_grid
        fixed = _model(reference, interpolation, fixed_source_grid=grid, rho=0.5)

        def score(gamma):
            return fixed.evaluate(jnp.array([gamma])).log_evidence

        gamma, step = 0.171, 1e-6
        derivative = jax.jit(jax.grad(score))(gamma)
        evaluate = jax.jit(score)
        finite = (evaluate(gamma + step) - evaluate(gamma - step)) / (2 * step)
        assert abs(derivative) > 1e-3
        np.testing.assert_allclose(derivative, finite, atol=2e-6, rtol=2e-5)


@pytest.mark.integration
def test_projection_preserves_mixcdf_imaging_and_zero_strength():
    import caskade as ck

    with jax.experimental.enable_x64():
        reference = np.arange(49.0).reshape(7, 7) / 6
        theta = jnp.array([0.137])

        def observe(size):
            model = _model(reference, projection_n=size, solver_type="cholesky")
            result, diagnostics = model.evaluate_with_diagnostics(theta)
            np.testing.assert_array_equal(diagnostics.regularization_scale, 1)
            with ck.ActiveContext(model):
                model.fill_params(theta)
                matrix, _ = model.sim_obj.design_matrix(source_bbox=result.source_bbox)
            assert matrix.shape == (42, 49)
            return matrix, result.source_grid.coordinates, result.source_pixels

        for direct, coarse in zip(observe(None), observe(4)):
            # Allow float64 roundoff from GPU reductions, FFTs and the solve.
            np.testing.assert_allclose(direct, coarse, atol=1e-13, rtol=1e-13)


@pytest.mark.integration
def test_mixcdf_projection_uses_unit_coordinates_and_tracks_shear():
    from scipy.interpolate import RegularGridInterpolator

    with jax.experimental.enable_x64():
        reference = np.arange(49.0).reshape(7, 7) / 6
        theta = jnp.array([0.137])
        model = _model(reference, projection_n=4, rho=2.0, solver_type="cholesky")
        direct = _model(reference, n=4, rho=2.0, solver_type="cholesky")
        _, coarse = direct.evaluate_with_diagnostics(theta)
        _, fine = model.evaluate_with_diagnostics(theta)
        # Invert the asinh envelope of the direct 4x4 reconstruction.
        norm = np.arcsinh(1 / 0.08)
        brightness = 0.08 * np.sinh(norm * (1 - np.log(coarse.regularization_scale)))
        axis = np.linspace(0, 1, 4)
        sampled = RegularGridInterpolator((axis, axis), brightness)(
            tuple(np.mgrid[0:1:7j, 0:1:7j])
        )
        expected = np.exp(1 - np.arcsinh(sampled / 0.08) / norm)
        np.testing.assert_allclose(fine.regularization_scale, expected, atol=1e-10)

        def score(g):
            return model.evaluate(jnp.array([g])).log_evidence

        g = theta[0]
        slope = jax.jit(jax.grad(score))(g)
        step = 1e-5
        evaluate = jax.jit(score)
        difference = (evaluate(g + step) - evaluate(g - step)) / (2 * step)
        np.testing.assert_allclose(slope, difference, rtol=2e-5, atol=2e-6)


@pytest.mark.integration
@pytest.mark.parametrize("operator", [False, True])
def test_unrepresentable_dynamic_nodes_reject_pixel_evidence(operator):
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.disable_x64():
        reference = np.zeros((7, 7))
        reference[3, 3] = 10
        model = _model(
            reference, n=12, backend=PixelizedImageProbModelOperator if operator else None,
            source_options=dict(
                regularization_geometry="pixel",
                mixture_cdf_config=MixtureCDFConfig(bandwidth_multiplier=1e-6),
            ),
        )
        theta = jnp.array([0.0])
        result = jax.jit(model.evaluate)(theta)
        assert result.log_evidence <= -1e10
        _, info = model.evaluate_with_diagnostics(theta)
        assert not info.valid and not info.evidence_valid
