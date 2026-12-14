"""Analytic brightness fields on a small fixed scattered grid."""

import jax
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


NODES = np.array([[-0.6, -0.4], [0.55, -0.35], [0.1, 0.65], [0.2, 0.1]])
X, Y = np.meshgrid([-0.4, 0, 0.4], [-0.4, 0, 0.4])
PSF = np.ones((1, 1))


def lens(order):
    source = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(NODES),
        unstructured_config=UnstructuredConfig(mls_order=order),
        regularization_type="zero-order",
        log_lambda_reg=0.0,
    )
    return PhysicalModel(lens_mass=[Shear(0.0, 0.0)], source_light=[source])


def mapping(order, nodes=NODES, scale=1.0):
    config = SimulatorConfig(
        npix=3,
        dpix=0.4 * scale,
        nsub=1,
        psf_kernel=PSF,
        fixed_source_grid=UnstructuredGrid(nodes * scale, np.full(4, 0.36 * scale**2)),
    )
    return np.asarray(PixelizedLensSimulator(lens(order), config).build_mapping_matrix())


def test_linear_mls_recovers_affine_fields_and_preserves_constants():
    with jax.experimental.enable_x64():
        linear, constant = mapping(1), mapping(0)
        np.testing.assert_allclose(linear.sum(axis=1), 1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(linear @ np.full(4, 3.5), 3.5, atol=1e-10, rtol=0)
        for field, target in zip(NODES.T, (X, Y)):
            error = np.max(np.abs(linear @ field - target.ravel()))
            assert error < 1e-5
            assert error < np.max(np.abs(constant @ field - target.ravel())) / 1000


@pytest.mark.parametrize("width", [0.0, 1e-9])
def test_collinear_limit_retains_resolved_slope_under_dilation(width):
    nodes = NODES * [1, width]
    with jax.experimental.enable_x64():
        weights = mapping(1, nodes)
        assert np.all(np.isfinite(weights))
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(weights @ nodes[:, 0], X.ravel(), atol=1e-5)
        np.testing.assert_allclose(weights @ nodes[:, 1], 0, atol=1e-9)
        np.testing.assert_allclose(mapping(1, nodes, 100), weights, atol=1e-10)


def fit(order, data, nodes=NODES):
    return PixelizedImageProbModel(
        data,
        np.full_like(data, 0.01),
        PSF,
        0.4,
        lens(order),
        nsub=1,
        fixed_source_grid=UnstructuredGrid(nodes, np.full(4, 0.36)),
    )


@pytest.mark.parametrize("order", [0, 1])
def test_missing_coverage_is_distinct_from_a_dark_source(order):
    with jax.experimental.enable_x64():
        dark = np.zeros_like(X)
        result, diagnostics = fit(order, dark).evaluate_with_diagnostics()
        assert diagnostics.valid and diagnostics.evidence_valid
        np.testing.assert_array_equal(result.model_image, dark)
        _, missing = fit(order, dark, NODES + 10).evaluate_with_diagnostics()
        assert not missing.valid and not missing.evidence_valid
        assert "insufficient coverage" in missing.invalid_reason.lower()


def test_signed_response_matches_independent_local_plane_fits():
    # Solve the full three-parameter normal equations for each basis field.
    reference = []
    for point in zip(X.ravel(), Y.ravel()):
        offsets = (NODES - point) / 1.8
        r = np.linalg.norm(offsets, axis=1)
        kernel = np.maximum(1 - r, 0) ** 4 * (1 + 4 * r)
        basis = np.column_stack((np.ones(4), offsets))
        rhs = basis.T * kernel
        penalty = kernel.sum() * np.diag([0, 1e-7, 1e-7])
        reference.append(np.linalg.solve(rhs @ basis + penalty, rhs)[0])
    reference = np.array(reference)
    with jax.experimental.enable_x64():
        np.testing.assert_allclose(mapping(1), reference, atol=1e-10, rtol=0)
        # A single bright node produces a negative lobe outside the node hull.
        data = reference[:, 0].reshape(X.shape)
        assert data.min() < -0.01
        linear = jax.jit(fit(1, data).evaluate)()
        constant = fit(0, data).evaluate()
        assert np.isfinite(linear.log_evidence)
        assert linear.model_image.min() < -0.01
        assert np.linalg.norm(linear.model_image - data) < 1e-3
        assert np.linalg.norm(constant.model_image - data) > 0.01


def test_tilted_collinear_grid_preserves_constants_in_single_precision():
    nodes = np.column_stack((NODES[:, 0], NODES[:, 0] * 0.73))
    with jax.experimental.enable_x64(False):
        weights = mapping(1, nodes)
        assert weights.dtype == np.float32
        np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-5)
        projected_x = (X + 0.73 * Y) / (1 + 0.73**2)
        np.testing.assert_allclose(weights @ nodes[:, 0], projected_x.ravel(), atol=0.05)
