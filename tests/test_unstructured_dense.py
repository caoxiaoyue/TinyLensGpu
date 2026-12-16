"""Small full-node reference for fixed unstructured Cholesky fits."""

from dataclasses import FrozenInstanceError

import jax
import numpy as np
import pytest

from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def source(**overrides):
    options = dict(
        source_grid_type="unstructured",
        n_nodes=3,
        unstructured_config=UnstructuredConfig(
            mls_order=0, bandwidth_scale=3, reg_bandwidth_scale=3
        ),
        regularization_type="zero-order",
        log_lambda_reg=np.log(2.5),
    )
    return PixelizedSourceModel(**(options | overrides))


def test_no_qualified_first_order_default():
    with pytest.raises(ValueError, match="no qualified default.*first_order_method.*graph.*mls"):
        PixelizedSourceModel(
            source_grid_type="unstructured",
            n_nodes=32,
            unstructured_config=UnstructuredConfig(),
        )


def test_scattered_count_and_immutable_configuration():
    model = source()
    assert model.n is None and model.n_nodes == 3
    assert model.source_settings["unstructured_config"]["mls_order"] == 0
    with pytest.raises(FrozenInstanceError):
        model.unstructured_config.mls_order = 1


@pytest.mark.parametrize(
    "options",
    [
        {"n": 3},
        {"n_nodes": None},
        {"n_nodes": 0},
        {"n_nodes": 2.5},
        {"n_nodes": True},
        {"unstructured_config": None},
        {"unstructured_config": object()},
        {"regularization_type": "first-order"},
        {"regularization_geometry": "pixel"},
        {"interpolation": "bilinear"},
        {"adaptive_reg_rho": -1.0},
        {"adaptive_reg_projection_n": 1},
        {"mixture_cdf_config": object()},
    ],
)
def test_unsupported_scattered_options_fail_at_construction(options):
    with pytest.raises(ValueError):
        source(**options)


@pytest.mark.parametrize(
    "options",
    [
        {"n_nodes": 3},
        {"unstructured_config": UnstructuredConfig()},
    ],
)
def test_square_source_rejects_scattered_options(options):
    with pytest.raises(ValueError):
        PixelizedSourceModel(4, **options)


@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf])
def test_invalid_support_radius(scale):
    with pytest.raises(ValueError):
        UnstructuredConfig(bandwidth_scale=scale)


NODES = np.array([[-0.6, -0.4], [0.55, -0.35], [0.1, 0.65]])
GRID = UnstructuredGrid(NODES, np.full(3, 0.36))


def physical_model():
    from TinyLensGpu.PhysicalModel import PhysicalModel, Shear

    return PhysicalModel(lens_mass=[Shear(0.1, 0.05)], source_light=[source()])


def test_mapping_preserves_constants_and_nonnegative_nodes():
    from TinyLensGpu.ForwardSimulation import SimulatorConfig
    from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator

    with jax.experimental.enable_x64():
        config = SimulatorConfig(
            npix=4,
            dpix=0.4,
            nsub=2,
            psf_kernel=np.ones((1, 1)),
            fixed_source_grid=GRID,
        )
        simulator = PixelizedLensSimulator(physical_model(), config)
        mapping = simulator.build_mapping_matrix(use_subgrid=True)
        assert mapping.shape == (64, 3)
        assert np.all(mapping >= 0)
        np.testing.assert_allclose(mapping @ np.ones(3), 1, atol=1e-12, rtol=0)


DATA = np.arange(16).reshape(4, 4) / 10
NOISE = 0.2 + DATA / 10
PSF = np.array([[0, 1, 0], [2, 5, 0], [0, 1, 1]]) / 10
MASK = DATA == 0.5


def fit(grid=GRID, **options):
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel

    return PixelizedImageProbModel(
        DATA,
        NOISE,
        PSF,
        0.4,
        physical_model(),
        mask=MASK,
        nsub=2,
        fixed_source_grid=grid,
        **options,
    )


def explicit_system(areas, nodes=NODES, radius=1.8, shear=0.1):
    from scipy.signal import convolve2d

    # Integrate each basis separately on the entire detector, including the halo.
    response = np.zeros((4, 4, 3))
    for i, j in np.ndindex(8, 8):
        x, y = (j - 3.5) / 5, (i - 3.5) / 5
        beta = [(1 - shear) * x - 0.05 * y, (1 + shear) * y - 0.05 * x]
        r = np.linalg.norm(nodes - beta, axis=1) / radius
        kernel = np.where(r < 1, (1 - r) ** 4 * (1 + 4 * r), 0)
        response[i // 2, j // 2] += kernel / (4 * sum(kernel))
    response[MASK] = 0
    blurred = np.stack(
        [convolve2d(col, PSF, "same") for col in np.moveaxis(response, -1, 0)], -1
    )
    F = blurred[~MASK] / NOISE[~MASK, None]
    d = DATA[~MASK] / NOISE[~MASK]
    prior = np.diag(2.5 * areas / sum(areas))
    curvature = F.T @ F + prior
    pixels = np.linalg.solve(curvature, F.T @ d)
    image = np.where(MASK, 0, blurred @ pixels)
    energy = pixels @ prior @ pixels
    objective = np.linalg.norm(F @ pixels - d) ** 2 + energy
    logdet = np.linalg.slogdet(curvature)[1] - np.linalg.slogdet(prior)[1]
    evidence = -0.5 * (objective + logdet + np.log(2 * np.pi * NOISE[~MASK] ** 2).sum())
    return pixels, image, objective, evidence


@pytest.mark.parametrize("areas", [GRID.areas, np.array([0.18, 0.54, 0.36])])
def test_fixed_dense_fit_matches_explicit_system(areas):
    with jax.experimental.enable_x64():
        model = fit(UnstructuredGrid(NODES, areas))
        result, terms = model.evaluate_with_evidence_terms()
        expected, image, objective, evidence = explicit_system(areas)
        assert terms.evidence_valid
        np.testing.assert_array_equal(result.source_grid.nodes, NODES)
        np.testing.assert_array_equal(result.source_grid.areas, areas)
        residual = (result.model_image - DATA) / NOISE
        actual = np.sum(residual[~MASK] ** 2) + terms.source_regularization_energy
        for value, target in [
            (result.source_pixels, expected),
            (result.model_image, image),
            (actual, objective),
            (result.log_evidence, evidence),
            (model.likelihood(), evidence),
        ]:
            np.testing.assert_allclose(value, target, rtol=1e-10, atol=1e-12)


def test_nodes_only_equilateral_grid_has_equal_physical_areas():
    # Unit circumradius, side sqrt(3). With the fixture KDE radius sqrt(3)
    # only each node's self weight contributes. Integral of phi is pi h²/7.
    nodes = np.array([[1, 0], [-0.5, np.sqrt(0.75)], [-0.5, -np.sqrt(0.75)]])
    with jax.experimental.enable_x64():
        result = fit(UnstructuredGrid(nodes)).evaluate()
        np.testing.assert_allclose(result.source_grid.areas, 3 * np.pi / 7, rtol=1e-12)
        expected, image, _, evidence = explicit_system(
            np.full(3, 3 * np.pi / 7), nodes, radius=3 * np.sqrt(3 * np.pi / 7)
        )
        np.testing.assert_allclose(result.source_pixels, expected, rtol=1e-10)
        np.testing.assert_allclose(result.model_image, image, rtol=1e-10)
        np.testing.assert_allclose(result.log_evidence, evidence, rtol=1e-10)


@pytest.mark.parametrize(
    "grid",
    [
        NODES,
        UnstructuredGrid(NODES[:2]),
        UnstructuredGrid(NODES.T),
        UnstructuredGrid(NODES * np.nan),
        UnstructuredGrid(np.zeros((3, 2))),
        UnstructuredGrid(NODES, np.ones(2)),
        UnstructuredGrid(NODES, np.zeros(3)),
        UnstructuredGrid(NODES, np.array([1, np.inf, 2])),
    ],
)
def test_invalid_fixed_geometry_rejected(grid):
    with pytest.raises(ValueError, match="fixed_source_grid"):
        fit(grid)


@pytest.mark.parametrize(
    "options",
    [
        {"fixed_source_bbox": (-1, 1, -1, 1)},
        {"source_bbox_padding": 0.1},
        {"source_bbox_outlier_frac": 0.1},
    ],
)
def test_incompatible_fit_settings_rejected(options):
    with pytest.raises(ValueError, match="unstructured"):
        fit(**options)


def test_fixed_operator_reconstructs_explicit_system():
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        model = PixelizedImageProbModelOperator(
            DATA, NOISE, PSF, 0.4, physical_model(), mask=MASK, nsub=2,
            fixed_source_grid=GRID,
        )
        result = jax.jit(model.reconstruct)()
        pixels, image, *_ = explicit_system(GRID.areas)
        assert result.solver_info.converged
        np.testing.assert_allclose(result.source_pixels, pixels, rtol=1e-5)
        np.testing.assert_allclose(result.model_image, image, rtol=1e-5)


def test_jitted_fit_traces_new_rays_while_nodes_stay_fixed():
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel

    with jax.experimental.enable_x64():
        lens = physical_model()
        lens.lens_mass[0].gamma1.to_dynamic()
        model = PixelizedImageProbModel(
            DATA,
            NOISE,
            PSF,
            0.4,
            lens,
            mask=MASK,
            nsub=2,
            fixed_source_grid=GRID,
        )
        evaluate = jax.jit(model.evaluate)
        for shear in (0.1, -0.2):
            result = evaluate(np.array([shear]))
            *_, evidence = explicit_system(GRID.areas, shear=shear)
            np.testing.assert_array_equal(result.source_grid.nodes, NODES)
            np.testing.assert_allclose(result.log_evidence, evidence, rtol=1e-10)


def test_dense_diagnostics_report_the_physical_objective():
    with jax.experimental.enable_x64():
        result, diagnostics = fit().evaluate_with_diagnostics()
        assert diagnostics.valid and diagnostics.evidence_valid
        assert diagnostics.regularization_scale.shape == result.source_pixels.shape
        objective = diagnostics.chi2 + diagnostics.source_regularization_energy
        np.testing.assert_allclose(
            objective, explicit_system(GRID.areas)[2], rtol=1e-10
        )
