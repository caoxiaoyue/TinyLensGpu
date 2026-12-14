"""Matrix-free scattered source reconstruction and implicit derivatives."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid

ANCHORS = (np.indices((7, 8)).reshape(2, -1).T - [3, 3.5]) * 0.3
DATA = np.arange(16).reshape(4, 4) / 10
PSF = np.array([[0, 1, 0], [2, 5, 0], [0, 1, 1]]) / 10


def fit(
    cls=PixelizedImageProbModelOperator,
    frozen=False,
    width=32,
    data=DATA,
    noise=0.2 + DATA / 10,
    method=None,
    areas=None,
    reg_width=32,
    radius=3,
    bandwidth=3.0,
    **kwargs,
):
    mass = Shear(0.1, 0.05)
    mass.gamma1.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(ANCHORS),
        unstructured_config=UnstructuredConfig(
            max_neighbors=width,
            chunk_size=13,
            reg_bandwidth_scale=radius,
            bandwidth_scale=bandwidth,
            first_order_method=method,
            max_reg_neighbors=reg_width,
        ),
        regularization_type="first-order" if method else "zero-order",
        log_lambda_reg=np.log(25.0),
    )
    source.log_lambda_reg.to_dynamic()
    geometry = (
        dict(fixed_source_grid=UnstructuredGrid(ANCHORS, areas))
        if frozen
        else dict(image_plane_anchors=ANCHORS)
    )
    return cls(
        data,
        noise,
        PSF,
        0.4,
        PhysicalModel(lens_mass=[mass], source_light=[source]),
        mask=DATA == 0.5,
        nsub=2,
        **geometry,
        **kwargs,
    )


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("method", [None, "mls", "graph"])
def test_pcg_matches_cholesky_and_reports_true_residual(frozen, method):
    from .test_unstructured_graph import explicit_precision
    from .test_unstructured_mls_energy import explicit_prior

    with jax.experimental.enable_x64():
        model = fit(frozen=frozen, method=method)
        dense = fit(PixelizedImageProbModel, frozen, method=method)
        theta = model.get_values()
        result = jax.jit(model.reconstruct)(theta)
        reference = dense.evaluate(theta)
        np.testing.assert_allclose(
            result.source_grid.nodes, reference.source_grid.nodes
        )
        with ck.ActiveContext(dense):
            dense.fill_params(theta)
            design, _ = dense.sim_obj.design_matrix(source_bbox=reference.source_bbox)
        response = np.asarray(design / dense.noise_1d[:, None])
        rhs = response.T @ np.asarray(dense.data_1d / dense.noise_1d)
        areas = np.asarray(reference.source_grid.areas)
        grid = reference.source_grid
        if method == "graph":
            prior = explicit_precision(grid, model.source_model.unstructured_config)
        elif method == "mls":
            prior = explicit_prior(np.asarray(grid.nodes), areas, 3, 1e-3)
        else:
            prior = np.diag(areas / areas.sum())
        curvature = response.T @ response + 25 * prior
        operator, diagonal = model.source_curvature(theta)
        np.testing.assert_allclose(diagonal, np.diag(curvature), rtol=1e-10)
        probe = jnp.linspace(-1, 1, len(areas))
        np.testing.assert_allclose(
            operator.matvec(probe), curvature @ probe, rtol=1e-9, atol=1e-10
        )
        source = result.source_pixels
        energy = source @ (operator.matvec(source) - response.T @ (response @ source))
        expected = 25 * reference.source_pixels @ prior @ reference.source_pixels
        np.testing.assert_allclose(energy, expected, rtol=1e-5)
        residual = np.linalg.norm(curvature @ result.source_pixels - rhs)
        error = np.linalg.norm(result.source_pixels - reference.source_pixels)
        relative = error / np.linalg.norm(reference.source_pixels)
        info = result.solver_info
        print(
            frozen,
            info,
            "relative source error",
            relative,
            "condition",
            np.linalg.cond(curvature),
        )
        assert info.converged and not info.failed and info.n_iter > 0
        np.testing.assert_allclose(info.residual_norm, residual, atol=1e-12)
        assert residual <= model.pcg_rtol * np.linalg.norm(rhs)
        assert relative <= 1e-5
        np.testing.assert_allclose(result.model_image, reference.model_image, atol=1e-7)


def objective(result):
    return jnp.sum(result.source_pixels**2) + jnp.sum(result.model_image**2)


@pytest.mark.parametrize("failure", ["forward", "adjoint"])
def test_failed_pcg_rejects_gradients_and_only_zeroes_failed_forward(failure):
    with jax.experimental.enable_x64():
        model = fit()
        if failure == "forward":
            model.pcg_max_iter = 1
        else:
            model.pcg_backward_max_iter = 1

        def evaluate(theta):
            result = model.reconstruct(theta)
            return objective(result), result

        (_, result), gradient = jax.jit(jax.value_and_grad(evaluate, has_aux=True))(
            model.get_values()
        )
        assert np.isnan(gradient).all()
        if failure == "forward":
            assert not result.solver_info.converged
            assert result.solver_info.n_iter == 1
            assert result.solver_info.residual_norm > 0
            assert not np.any(result.source_pixels) and not np.any(result.model_image)
        else:
            assert result.solver_info.converged
            assert np.linalg.norm(result.source_pixels) > 0


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("method", [None, "graph", "mls"])
def test_implicit_shear_and_strength_gradients(frozen, method):
    with jax.experimental.enable_x64():
        model = fit(frozen=frozen, method=method)
        dense = fit(PixelizedImageProbModel, frozen, method=method)
        theta = model.get_values()
        gradient = jax.jit(jax.grad(lambda t: objective(model.reconstruct(t))))(theta)
        reference = jax.jit(lambda t: objective(dense.evaluate(t)))
        for step in (1e-5, 5e-6):
            fd = np.array(
                [
                    (reference(theta + delta) - reference(theta - delta)) / (2 * step)
                    for delta in step * np.eye(2)
                ]
            )
            print(frozen, step, "AD", gradient, "FD", fd)
            np.testing.assert_allclose(gradient, fd, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("method", [None, "graph", "mls"])
def test_large_moving_pcg_forward_and_gradient_fit_local_storage(method):
    side = 100
    count = side**2
    anchors = np.indices((side, side)).reshape(2, -1).T - (side - 1) / 2
    shear = Shear(0.01, 0.0)
    shear.gamma1.to_dynamic()
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=count,
        unstructured_config=UnstructuredConfig(
            first_order_method=method,
            max_neighbors=32,
            max_reg_neighbors=32,
            chunk_size=128,
            reg_bandwidth_scale=3,
        ),
        regularization_type="first-order" if method else "zero-order",
        log_lambda_reg=np.log(0.1 if method else count),
    )
    model = PixelizedImageProbModelOperator(
        np.linspace(0, 1, count).reshape(side, side),
        np.ones((side, side)),
        np.ones((1, 1)),
        1.0,
        PhysicalModel(lens_mass=[shear], source_light=[source]),
        image_plane_anchors=anchors,
    )

    def solve(theta):
        result = model.reconstruct(theta)
        return objective(result), result.solver_info

    theta = model.get_values()
    for fn in (solve, jax.value_and_grad(solve, has_aux=True)):
        lowered = jax.jit(fn).lower(theta)
        assert f"tensor<{count}x{count}x" not in lowered.as_text()
        compiled = lowered.compile()
        stats = compiled.memory_analysis()
        # Any global ray/node, node/node or response matrix needs >=400 MB.
        if stats is not None:
            print("Temporary bytes", stats.temp_size_in_bytes)
            assert stats.temp_size_in_bytes < 400_000_000
        output = compiled(theta)
        if fn is not solve:
            output, grad = output
            assert np.isfinite(grad).all()
        value, info = output
        print(info)
        assert info.converged and value > 0


def test_insufficient_capacity_invalidates_even_zero_data():
    model = fit(width=1, data=np.zeros_like(DATA))
    theta = model.get_values()
    assert model.initial_grid_diagnostics["candidate_overflow"]
    assert not jax.jit(model.grid_diagnostics)(theta)["valid"]
    result = jax.jit(model.reconstruct)(theta)
    assert not result.solver_info.converged
    assert not np.any(result.model_image)


def test_zero_rhs_is_a_valid_zero_iteration_solution():
    model = fit(data=np.zeros_like(DATA))
    result = jax.jit(model.reconstruct)(model.get_values())
    assert result.solver_info.converged
    assert result.solver_info.n_iter == result.solver_info.residual_norm == 0


@pytest.mark.parametrize("method", ["mls", "graph"])
@pytest.mark.parametrize("width,kind", [(1, "candidate"), (14, "active")])
@pytest.mark.parametrize("supplied", [True, False])
def test_prior_capacity_failure_is_distinct_from_ray_coverage(
    method, width, kind, supplied
):
    model = fit(
        method=method,
        data=np.zeros_like(DATA),
        radius=6,
        reg_width=width,
        frozen=supplied,
        areas=np.full(len(ANCHORS), 0.09) if supplied else None,
    )
    theta = model.get_values()
    for stats in (
        model.initial_grid_diagnostics,
        jax.jit(model.grid_diagnostics)(theta),
    ):
        assert stats["reg_candidate_overflow"] == (kind == "candidate")
        assert stats["reg_active_overflow"] == (kind == "active")
        assert not stats["valid"]
        assert not stats["candidate_overflow"] and not stats["active_overflow"]
        assert stats["uncovered_rays"] == 0
        if kind == "candidate":
            assert stats["max_reg_candidates"] > 4 * width
        else:
            assert stats["max_reg_neighbors"] > width
    result = jax.jit(model.reconstruct)(theta)
    assert not result.solver_info.converged


@pytest.mark.parametrize("method", ["mls", "graph"])
def test_independent_radii_and_capacity_invariance(method):
    # Supply areas so changing KDE support cannot rescale interpolation.
    def stats(**options):
        return fit(
            frozen=True, areas=np.full(len(ANCHORS), 0.09), method=method, **options
        ).initial_grid_diagnostics

    base = stats()
    narrow = stats(bandwidth=2)
    broad = stats(radius=6)
    assert base["valid"] and narrow["valid"] and broad["valid"]
    assert narrow["max_neighbors"] < base["max_neighbors"] == broad["max_neighbors"]
    assert (
        broad["max_reg_neighbors"]
        > base["max_reg_neighbors"]
        == narrow["max_reg_neighbors"]
    )
    limited = stats(width=1)
    assert limited["candidate_overflow"] and not limited["reg_candidate_overflow"]
    assert not limited["reg_active_overflow"]

    with jax.experimental.enable_x64():

        def solve(**options):
            model = fit(method=method, **options)

            def evaluate(theta):
                result = model.reconstruct(theta)
                return objective(result), result.source_pixels

            (_, source), grad = jax.jit(jax.value_and_grad(evaluate, has_aux=True))(
                model.get_values()
            )
            assert np.isfinite(grad).all() and np.linalg.norm(source) > 0
            return np.concatenate([source, grad])

        reference = solve()
        for options in (dict(width=48), dict(reg_width=48)):
            np.testing.assert_allclose(
                solve(**options), reference, rtol=1e-6, atol=1e-8
            )


@pytest.mark.parametrize("width,kind", [(1, "candidate"), (14, "active")])
def test_fixed_kde_reports_prior_capacity_before_fitting(width, kind):
    with pytest.raises(ValueError, match=f"{kind} overflow.*max_reg_neighbors"):
        fit(frozen=True, method="graph", radius=6, reg_width=width)


def test_moving_prior_can_exceed_capacity_after_valid_preflight():
    model = fit(method="graph", radius=4, reg_width=14, width=56)
    assert model.initial_grid_diagnostics["valid"]
    theta = model.get_values()
    trial = jnp.where(theta == 0.1, 0.5, theta)
    check = jax.jit(model.grid_diagnostics)
    stats = check(trial)
    assert stats["reg_active_overflow"] and not stats["reg_candidate_overflow"]
    assert not stats["valid"] and stats["uncovered_rays"] == 0
    assert not jax.jit(model.reconstruct)(trial).solver_info.converged
    assert check(theta)["valid"]


@pytest.mark.parametrize("width,kind", [(1, "candidate"), (14, "active")])
def test_dense_reports_prior_overflow_even_when_kde_areas_are_invalid(width, kind):
    model = fit(PixelizedImageProbModel, method="graph", radius=6, reg_width=width)
    theta = model.get_values()
    _, diagnostics = model.evaluate_with_diagnostics(theta)
    assert not diagnostics.valid and not diagnostics.evidence_valid
    assert "max_reg_neighbors" in diagnostics.invalid_reason
    for stats in (
        model.initial_grid_diagnostics,
        jax.jit(model.grid_diagnostics)(theta),
        diagnostics.grid_diagnostics,
    ):
        assert not stats["valid"] and stats["uncovered_rays"] == 0
        assert stats[f"reg_{kind}_overflow"]


def test_failed_pcg_cannot_publish_zero_placeholders(tmp_path):
    from TinyLensGpu.ObservationModel.LensImage.inversion_result import (
        InvalidReconstructionError,
    )
    from TinyLensGpu.ObservationModel.LensImage.source_fits import write_source_fits

    model = fit()
    model.pcg_max_iter = 1
    result = model.reconstruct(model.get_values())
    assert not result.solver_info.converged
    for values, valid in (
        jax.jit(result.evaluate_source)(0.0, 0.0),
        result.rasterize_source((3, 3)),
    ):
        assert not valid.any()
        assert np.isnan(values).all()
    with pytest.raises(InvalidReconstructionError):
        write_source_fits(tmp_path / "failed.fits", result, intensity_unit="Jy")


@pytest.mark.parametrize(
    "cls", [PixelizedImageProbModel, PixelizedImageProbModelOperator]
)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_fitted_noise_rejected_with_supplied_anchors(cls, bad):
    noise = np.ones_like(DATA)
    noise[0, 0] = bad
    with pytest.raises(ValueError, match="noise_map"):
        fit(cls, noise=noise)
