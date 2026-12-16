"""
TDD specifications for dense pixelized-source regularization builders.

These tests define the expected matrix contracts for traditional finite-
difference regularization and Gaussian-process kernel regularization.
"""

# pyright: reportMissingImports=false

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Mass import SIE
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import (
    PixelizedSourceModel,
)
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
    source_template_scale_map,
)
from TinyLensGpu.utils.inversion.gp_regularization import (
    GaussianProcessRegularization,
)


@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_pixel_units_apply_to_dense_and_matrix_free_precision(reg_type):
    n = 5
    scale = jnp.linspace(1.0, 3.0, n**2)
    source = jnp.linspace(0.0, 1.0, n**2)
    builder = FiniteDifferenceRegularization(n, reg_type, adaptive_reg_weighting_scheme="node")

    with pytest.raises(TypeError):
        FiniteDifferenceRegularization(n, reg_type, regularization_units="angular")

    # Compare the operator with full float32 dense arithmetic on CUDA.
    with jax.default_matmul_precision("float32"):
        matrix = builder.matrix(scale=scale)
        np.testing.assert_allclose(
            builder.matvec_free(source, scale=scale),
            matrix @ source,
            rtol=1e-5,
            atol=1e-5,
        )
    np.testing.assert_allclose(builder.diag_R(scale=scale), np.diag(matrix), rtol=1e-6)
    np.testing.assert_allclose(builder.block_matrices(scale=scale, block_size=n)[0], matrix, rtol=1e-6)
    reg_data = builder.make_reg_data(scale=scale)
    np.testing.assert_allclose(reg_data.scale, scale)
    np.testing.assert_allclose(reg_data.inv_scale, 1.0 / scale, rtol=1e-6)


@pytest.fixture
def small_source_grid_shape():
    """Return a small source grid dimension for regularization tests."""
    return 5


def assert_valid_regularization_matrix(matrix, n_pixels):
    """Assert common dense regularization matrix validity constraints."""
    assert matrix.shape == (n_pixels, n_pixels)
    assert jnp.all(jnp.isfinite(matrix))
    assert jnp.allclose(matrix, matrix.T, atol=1e-6)

    eigenvalues = jnp.linalg.eigvalsh(matrix)
    assert jnp.min(eigenvalues) >= -1e-5


def pairwise_source_distances(n, xmin, xmax, ymin, ymax):
    """Return pairwise Euclidean distances between source-grid pixels."""
    x_axis = jnp.linspace(xmin, xmax, n)
    y_axis = jnp.linspace(ymin, ymax, n)
    source_x_mesh, source_y_mesh = jnp.meshgrid(x_axis, y_axis)
    coordinates = jnp.stack(
        [source_x_mesh.reshape(-1), source_y_mesh.reshape(-1)],
        axis=1,
    )
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    return jnp.sqrt(jnp.sum(delta**2, axis=-1))


@pytest.mark.unit
class TestFiniteDifferenceRegularization:
    """Test dense regularization matrix builder behavior."""

    @pytest.mark.parametrize(
        "regularization_type",
        ["zero-order", "first-order", "second-order"],
    )
    def test_regularization_matrices_are_valid(self, small_source_grid_shape, regularization_type):
        """Test shape, symmetry, finite values, and PSD stability for all types."""
        n = small_source_grid_shape
        builder = FiniteDifferenceRegularization(n, regularization_type, adaptive_reg_weighting_scheme="node")

        matrix = builder.matrix()

        assert_valid_regularization_matrix(matrix, n * n)

    def test_zero_regularization_is_identity(self, small_source_grid_shape):
        """Test that zero-order regularization defaults to an identity penalty."""
        n = small_source_grid_shape
        builder = FiniteDifferenceRegularization(n, "zero-order", adaptive_reg_weighting_scheme="node")

        matrix = builder.matrix()

        assert jnp.allclose(matrix, jnp.eye(n * n))


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["first-order", "second-order"])
def test_adaptive_dense_matrix_is_warning_free_with_x64_enabled(
    regularization_type,
):
    """Adaptive dense matrices should use the scale dtype for weight storage."""
    with jax.experimental.enable_x64():
        builder = FiniteDifferenceRegularization(5, regularization_type, adaptive_reg_weighting_scheme="node")
        scale = jnp.linspace(0.5, 1.5, 25)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            matrix = builder.matrix(scale=scale)

        assert matrix.dtype == jnp.float64


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["first-order", "second-order"])
def test_adaptive_diagonal_is_warning_free_with_x64_enabled(
    regularization_type,
):
    """Adaptive analytic diagonals should preserve x64 scale weights."""
    with jax.experimental.enable_x64():
        builder = FiniteDifferenceRegularization(5, regularization_type, adaptive_reg_weighting_scheme="node")
        scale = jnp.linspace(0.5, 1.5, 25)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            diagonal = builder.diag_R(scale=scale)

        assert diagonal.dtype == jnp.float64


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["first-order", "second-order"])
@pytest.mark.parametrize("vectorized", [False, True])
def test_adaptive_block_matrix_is_warning_free_with_x64_enabled(
    regularization_type,
    vectorized,
):
    """Adaptive legacy and scan-compatible blocks should be x64-safe."""
    with jax.experimental.enable_x64():
        builder = FiniteDifferenceRegularization(5, regularization_type, adaptive_reg_weighting_scheme="node")
        scale = jnp.linspace(0.5, 1.5, 25)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            if vectorized:
                block = builder.block_diag_R_vec(
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.asarray(5, dtype=jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.asarray(5, dtype=jnp.int32),
                    scale=scale,
                    block_size=5,
                )
            else:
                block = builder.block_diag_R(
                    0,
                    3,
                    0,
                    3,
                    scale=scale,
                )

        assert block.dtype == jnp.float64


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["first-order", "second-order"])
def test_adaptive_block_logdet_is_warning_free_with_x64_enabled(
    regularization_type,
):
    """Adaptive block log determinants should preserve x64 scale weights."""
    with jax.experimental.enable_x64():
        builder = FiniteDifferenceRegularization(5, regularization_type, adaptive_reg_weighting_scheme="node")
        scale = jnp.linspace(0.5, 1.5, 25)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            logdet = builder.logdet_free(
                scale=scale,
                block_size=3,
            )

        assert logdet.dtype == jnp.float64


@pytest.mark.unit

class TestGaussianProcessRegularization:
    """Test distance-kernel construction for the standalone GP regularizer."""

    def test_exponential_regularization_uses_distance_kernel(self, small_source_grid_shape):
        """Test exponential kernel returns precision (inverse covariance) matrix."""
        n = small_source_grid_shape
        bbox = (-1.0, 1.0, -1.0, 1.0)
        kernel_scale = 0.7
        jitter = 1e-6
        builder = GaussianProcessRegularization(n, "exponential", jitter=jitter)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        distances = pairwise_source_distances(n, *bbox)
        covariance = jnp.exp(-distances / kernel_scale) + jitter * jnp.eye(n * n)
        expected = jnp.linalg.inv(covariance)

        assert jnp.allclose(matrix, expected, rtol=1e-4, atol=1e-4)
        _, expected_logdet = jnp.linalg.slogdet(covariance)
        assert jnp.allclose(logdet_precision, -expected_logdet, atol=1e-4)

    def test_gaussian_regularization_uses_distance_kernel(self, small_source_grid_shape):
        """Test Gaussian kernel returns precision (inverse covariance) matrix."""
        n = small_source_grid_shape
        bbox = (-1.0, 1.0, -1.0, 1.0)
        kernel_scale = 0.7
        jitter = 1e-6
        builder = GaussianProcessRegularization(n, "gaussian", jitter=jitter)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        distances = pairwise_source_distances(n, *bbox)
        covariance = jnp.exp(-0.5 * (distances / kernel_scale) ** 2) + jitter * jnp.eye(n * n)
        expected = jnp.linalg.inv(covariance)

        assert jnp.allclose(matrix, expected, rtol=1e-3, atol=1e-3)
        _, expected_logdet = jnp.linalg.slogdet(covariance)
        assert jnp.allclose(logdet_precision, -expected_logdet, atol=1e-3)

    @pytest.mark.parametrize("reg_type,nu", [("matern32", 1.5), ("matern52", 2.5), ("matern72", 3.5)])
    def test_matern_regularization_uses_distance_kernel(self, small_source_grid_shape, reg_type, nu):
        n = small_source_grid_shape
        bbox = (-1.0, 1.0, -1.0, 1.0)
        kernel_scale = 0.7
        jitter = 1e-6
        builder = GaussianProcessRegularization(n, reg_type, jitter=jitter)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        distances = pairwise_source_distances(n, *bbox)
        r = distances / kernel_scale
        if nu == 1.5:
            sqrt3_r = jnp.sqrt(3.0) * r
            covariance = (1.0 + sqrt3_r) * jnp.exp(-sqrt3_r)
        elif nu == 2.5:
            sqrt5_r = jnp.sqrt(5.0) * r
            covariance = (1.0 + sqrt5_r + 5.0 * r ** 2 / 3.0) * jnp.exp(-sqrt5_r)
        else:
            sqrt7_r = jnp.sqrt(7.0) * r
            covariance = (1.0 + sqrt7_r + 14.0 * r ** 2 / 5.0 + 7.0 * jnp.sqrt(7.0) * r ** 3 / 15.0) * jnp.exp(-sqrt7_r)
        stabilized = covariance + jitter * jnp.eye(n * n)
        expected = jnp.linalg.inv(stabilized)

        assert jnp.allclose(matrix, expected, rtol=1e-4, atol=1e-4)
        _, expected_logdet = jnp.linalg.slogdet(stabilized)
        assert jnp.allclose(logdet_precision, -expected_logdet, atol=1e-4)

    @pytest.mark.parametrize(
        "reg_type",
        ["exponential", "gaussian", "matern32", "matern52", "matern72"],
    )
    def test_per_pixel_scale_scales_precision_and_logdet(self, reg_type):
        """Scaled GP precision is diag(sqrt(scale)) R diag(sqrt(scale))."""
        n = 3
        bbox = (-1.0, 1.0, -1.0, 1.0)
        kernel_scale = 0.5
        scale = jnp.linspace(0.5, 1.5, 9)
        builder = GaussianProcessRegularization(n, reg_type)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        scaled, logdet_scaled = builder.matrix(
            *bbox, kernel_scale=kernel_scale, scale=scale,
        )

        sqrt_scale = jnp.sqrt(scale)
        expected = sqrt_scale[:, None] * matrix * sqrt_scale[None, :]
        assert jnp.allclose(scaled, expected, rtol=1e-5, atol=1e-5)
        assert jnp.allclose(
            logdet_scaled,
            logdet_precision + jnp.sum(jnp.log(scale)),
            rtol=1e-5,
            atol=1e-5,
        )

@pytest.mark.unit
class TestSlogdetMatchesUnitPrecision:
    """Regression: slogdet on unit-spacing Q0_sym matches exact logdet_free."""

    @pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
    def test_slogdet_matches_exact_logdet_free(self, small_source_grid_shape, reg_type):
        n = small_source_grid_shape
        builder = FiniteDifferenceRegularization(n, reg_type, adaptive_reg_weighting_scheme="node")
        H = builder.matrix()
        sign_h, logdet_h = jnp.linalg.slogdet(H)
        assert float(sign_h) > 0.0
        assert jnp.allclose(logdet_h, builder.logdet_free(exact=True), rtol=1e-5, atol=1e-5)
        if reg_type == "zero-order":
            assert jnp.allclose(logdet_h, 0.0, atol=1e-6)


@pytest.mark.unit
class TestGpKernelLogdetNonSquareBbox:
    """GP kernel logdet(R) validation for non-square bboxes on square grids."""

    def test_exponential_logdet_non_square_bbox(self, small_source_grid_shape):
        """Exponential kernel logdet matches slogdet on independently built covariance."""
        n = small_source_grid_shape
        bbox = (-0.5, 1.5, -2.0, 2.0)  # dx≠dy, offset from origin
        kernel_scale = 0.7
        jitter = 1e-6
        builder = GaussianProcessRegularization(n, "exponential", jitter=jitter)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        distances = pairwise_source_distances(n, *bbox)
        covariance = jnp.exp(-distances / kernel_scale) + jitter * jnp.eye(n * n)
        _, expected_logdet = jnp.linalg.slogdet(covariance)

        assert jnp.allclose(logdet_precision, -expected_logdet, atol=1e-4), (
            f"Exponential logdet_precision mismatch for non-square bbox"
        )

    def test_gaussian_logdet_non_square_bbox(self, small_source_grid_shape):
        """Gaussian kernel logdet matches slogdet on independently built covariance."""
        n = small_source_grid_shape
        bbox = (-0.5, 1.5, -2.0, 2.0)
        kernel_scale = 0.7
        jitter = 1e-6
        builder = GaussianProcessRegularization(n, "gaussian", jitter=jitter)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        distances = pairwise_source_distances(n, *bbox)
        covariance = jnp.exp(-0.5 * (distances / kernel_scale) ** 2) + jitter * jnp.eye(n * n)
        _, expected_logdet = jnp.linalg.slogdet(covariance)

        assert jnp.allclose(logdet_precision, -expected_logdet, atol=1e-3), (
            f"Gaussian logdet_precision mismatch for non-square bbox"
        )

    def test_matern32_logdet_non_square_bbox(self, small_source_grid_shape):
        """Matern-3/2 kernel logdet matches slogdet on independently built covariance."""
        n = small_source_grid_shape
        bbox = (-0.5, 1.5, -2.0, 2.0)
        kernel_scale = 0.7
        jitter = 1e-6
        builder = GaussianProcessRegularization(n, "matern32", jitter=jitter)

        matrix, logdet_precision = builder.matrix(*bbox, kernel_scale=kernel_scale)
        distances = pairwise_source_distances(n, *bbox)
        r = distances / kernel_scale
        sqrt3_r = jnp.sqrt(3.0) * r
        covariance = (1.0 + sqrt3_r) * jnp.exp(-sqrt3_r) + jitter * jnp.eye(n * n)
        _, expected_logdet = jnp.linalg.slogdet(covariance)

        assert jnp.allclose(logdet_precision, -expected_logdet, atol=1e-4), (
            f"Matern32 logdet_precision mismatch for non-square bbox"
        )


@pytest.mark.unit
class TestFiniteDifferenceRegularizationValidation:
    """Test configuration validation for dense regularization builders."""

    def test_invalid_regularization_type_raises_value_error(self, small_source_grid_shape):
        """Test that unsupported regularization types fail with ValueError."""
        n = small_source_grid_shape

        with pytest.raises(ValueError):
            FiniteDifferenceRegularization(n, "unsupported", adaptive_reg_weighting_scheme="node")


@pytest.mark.unit
class TestAdaptiveRegUtilities:
    """Test adaptive-regularisation edge-weight and scale-application utilities."""

    # --- integration: scale applied via edge weights preserves PSD ---

    @pytest.mark.parametrize("reg_type", ["first-order", "second-order"])
    def test_scale_preserves_psd(self, reg_type):
        """Regularisation matrix with non-uniform scale remains PSD."""
        n = 8
        builder = FiniteDifferenceRegularization(n, reg_type, adaptive_reg_weighting_scheme="node")
        bbox = (-1.0, 1.0, -1.0, 1.0)

        # Non-uniform scale: alternating bright/dark rows
        scale = jnp.ones(n * n, dtype=jnp.float32)
        scale = scale.at[n//2 * n:].set(0.3)  # bottom half "bright"

        matrix = builder.matrix(scale=scale)
        eigenvalues = jnp.linalg.eigvalsh(matrix)
        assert jnp.min(eigenvalues) >= -1e-5, (
            f"{reg_type} with non-uniform scale not PSD"
        )

    @pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
    @pytest.mark.parametrize("grid_n", [2, 3, 5, 10, 11])
    def test_symmetric_congruence_parity_across_apis_even_and_odd(self, reg_type, grid_n):
        """Symmetric Q0_sym and congruence R = D Q0_sym D match across all APIs."""
        from TinyLensGpu.utils.inversion._reg_stencils import make_1d_reg_factor_f64

        with jax.experimental.enable_x64():
            builder = FiniteDifferenceRegularization(grid_n, reg_type, adaptive_reg_weighting_scheme="node")
            expected_rows = {
                "zero-order": grid_n * grid_n,
                "first-order": 2 * grid_n * (grid_n + 1),
                "second-order": 2 * grid_n * (grid_n + 2),
            }[reg_type]
            assert builder.factor_row_count == expected_rows

            q0 = np.asarray(builder.matrix(dtype=jnp.float64))
            # Centrosymmetry: J Q0_sym J == Q0_sym
            q0_flipped = q0[::-1, ::-1]
            np.testing.assert_allclose(q0_flipped, q0, rtol=1e-12, atol=1e-12)

            rng = np.random.default_rng(grid_n + 7)
            d = jnp.asarray(rng.uniform(1.0, 6.0, size=grid_n * grid_n), dtype=jnp.float64)
            v = jnp.asarray(rng.normal(size=grid_n * grid_n), dtype=jnp.float64)

            R_dense = np.asarray(builder.matrix(scale=d))
            D = np.diag(np.asarray(d))
            np.testing.assert_allclose(R_dense, D @ q0 @ D, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                np.asarray(builder.matvec_free(v, scale=d)),
                R_dense @ np.asarray(v),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                np.asarray(builder.diag_R(scale=d)),
                np.diag(R_dense),
                rtol=1e-12,
                atol=1e-12,
            )

            reg_data = builder.make_reg_data(scale=d)
            np.testing.assert_allclose(np.asarray(reg_data.inv_scale), 1.0 / np.asarray(d), rtol=1e-13)
            eye = jnp.eye(grid_n * grid_n, dtype=jnp.float64)
            F = np.asarray(builder.apply_factor_free(eye, reg_data))
            assert F.shape == (expected_rows, grid_n * grid_n)
            np.testing.assert_allclose(F.T @ F, R_dense, rtol=1e-11, atol=1e-11)

            bands_by_offset = {}
            for offset, band in builder.scaled_off_diagonal_bands(reg_data, jnp.asarray(1.0)):
                bands_by_offset[offset] = bands_by_offset.get(offset, 0.0) + np.asarray(band)
            for offset, band in bands_by_offset.items():
                idx = np.arange(grid_n * grid_n - offset)
                np.testing.assert_allclose(
                    band[: grid_n * grid_n - offset],
                    R_dense[idx, idx + offset],
                    rtol=1e-12,
                    atol=1e-12,
                )

            _, expected_logdet = np.linalg.slogdet(R_dense)
            np.testing.assert_allclose(
                float(builder.logdet_free(scale=d, exact=True)),
                expected_logdet,
                rtol=1e-12,
                atol=1e-12,
            )

            blk = builder.block_diag_R(0, min(3, grid_n), 0, min(3, grid_n), scale=d)
            sub_idx = [
                iy * grid_n + ix
                for iy in range(min(3, grid_n))
                for ix in range(min(3, grid_n))
            ]
            np.testing.assert_allclose(np.asarray(blk), R_dense[np.ix_(sub_idx, sub_idx)], rtol=1e-12, atol=1e-12)
            if grid_n == 10:
                blk_vec = builder.block_diag_R_vec(
                    jnp.asarray(5, dtype=jnp.int32),
                    jnp.asarray(10, dtype=jnp.int32),
                    jnp.asarray(5, dtype=jnp.int32),
                    jnp.asarray(10, dtype=jnp.int32),
                    scale=d,
                    block_size=5,
                )
                sub_vec = [iy * 10 + ix for iy in range(5, 10) for ix in range(5, 10)]
                np.testing.assert_allclose(
                    np.asarray(blk_vec), R_dense[np.ix_(sub_vec, sub_vec)], rtol=1e-12, atol=1e-12,
                )

        assert make_1d_reg_factor_f64(0, reg_type).shape == (0, 0)
        L1 = make_1d_reg_factor_f64(1, reg_type)
        assert L1.shape == (1, 1)
        expected_L1 = np.sqrt(0.5) if reg_type == "zero-order" else 0.0
        assert np.isclose(L1[0, 0], expected_L1)


# ------------------------------------------------------------------
# Fixtures and helpers for adaptive scale-map computation tests
# ------------------------------------------------------------------

def _delta_psf():
    return jnp.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])


def _static_sie():
    sie = SIE(theta_E=0.12, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    for p in [sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y]:
        p.to_static()
    return sie


def _adaptive_source(n=5, *, rho=1.0,
                     reg_type="first-order"):
    log_lambda = ParamU(
        "log_lambda_reg", 0.0, prior_type="uniform",
        prior_settings=[jnp.log(1e-3), jnp.log(1e3)],
    )
    log_lambda.to_dynamic()
    return PixelizedSourceModel(n=n, log_lambda_reg=log_lambda,
        regularization_type=reg_type,
        adaptive_reg_rho=rho,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )


def _dense_prob(n=5, *, rho=1.0,
                image_data=None, noise_map=None, source_seed_mask=None,
                reg_type="first-order"):
    source = _adaptive_source(
        n, rho=rho, reg_type=reg_type,
    )
    phys = PhysicalModel(
        lens_mass=[_static_sie()], source_light=[source], lens_light=[],
    )
    data = image_data if image_data is not None else jnp.ones((10, 10)) * 0.5
    noise = noise_map if noise_map is not None else jnp.ones((10, 10)) * 0.1
    return PixelizedImageProbModel(
        image_data=data, noise_map=noise, psf_kernel=_delta_psf(),
        dpix=0.08, phys_model=phys, source_seed_mask=source_seed_mask,
    )


def _operator_prob(n=5, *, rho=1.0,
                   image_data=None, noise_map=None, source_seed_mask=None,
                   reg_type="first-order", fixed_source_bbox=None,
                   adapt_image=None):
    source = _adaptive_source(
        n, rho=rho, reg_type=reg_type,
    )
    phys = PhysicalModel(
        lens_mass=[_static_sie()], source_light=[source], lens_light=[],
    )
    data = image_data if image_data is not None else jnp.ones((10, 10)) * 0.5
    noise = noise_map if noise_map is not None else jnp.ones((10, 10)) * 0.1
    return PixelizedImageProbModelOperator(
        image_data=data, noise_map=noise, psf_kernel=_delta_psf(),
        dpix=0.08, phys_model=phys, source_seed_mask=source_seed_mask,
        fixed_source_bbox=fixed_source_bbox,
        adapt_image=adapt_image,
    )


@pytest.mark.unit
class TestSourceTemplateScaleMap:
    """Test S0-derived adaptive congruence amplitude maps."""

    def test_faint_pixels_receive_stronger_scale(self):
        source = jnp.array([
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        for env in ("asinh", "pow1"):
            scale = source_template_scale_map(source, 3, rho=2.0, envelope=env)
            assert scale is not None
            center = 1 * 3 + 1
            fainter = 2 * 3 + 1
            dark = 0
            assert float(scale[center]) < float(scale[fainter]) < float(scale[dark])
            assert np.isclose(float(scale[center]), 1.0)
            assert np.isclose(float(scale[dark]), float(jnp.exp(1.0)))

    def test_negative_source_pixels_are_clipped(self):
        source = jnp.array([-5.0, 0.0, 2.0, 0.0])
        scale = source_template_scale_map(source, 2, rho=1.0)
        assert scale is not None
        assert jnp.all(jnp.isfinite(scale))
        assert jnp.all(scale > 0.0)
        assert np.isclose(float(scale[0]), float(jnp.exp(0.5)))
        assert np.isclose(float(scale[2]), 1.0)

    def test_all_dark_template_is_finite_and_uniform(self):
        scale = source_template_scale_map(
            jnp.zeros((2, 2)), 2, rho=1.0,
        )
        assert scale is not None
        assert jnp.all(jnp.isfinite(scale))
        np.testing.assert_allclose(
            np.asarray(scale), np.ones(4) * np.exp(0.5), atol=1e-6,
        )

    def test_rho_zero_uses_uniform_fast_path_and_validates_envelope(self):
        scale = source_template_scale_map(
            jnp.ones((2, 2)), 2, rho=0.0,
        )
        assert scale is None
        with pytest.raises(ValueError, match="adaptive_reg_envelope"):
            source_template_scale_map(jnp.ones((2, 2)), 2, rho=0.0, envelope="invalid")

    def test_envelopes_formulas_and_rho_zero_smooth_autodiff(self):
        from TinyLensGpu.utils.inversion.regularization import (
            ADAPTIVE_REG_ASINH_OMEGA,
            _source_template_scale_from_normalized,
        )

        with jax.experimental.enable_x64():
            u = jnp.array([0.0, 0.08, 0.25, 0.7, 1.0], dtype=jnp.float64)
            rho_pos = 3.0
            d_asinh = _source_template_scale_from_normalized(u, rho_pos, envelope="asinh")
            u_eff = np.arcsinh(np.asarray(u) / ADAPTIVE_REG_ASINH_OMEGA) / np.arcsinh(
                1.0 / ADAPTIVE_REG_ASINH_OMEGA
            )
            np.testing.assert_allclose(d_asinh, np.exp(0.5 * rho_pos * (1.0 - u_eff)), rtol=1e-13)

            d_pow1 = _source_template_scale_from_normalized(u, rho_pos, envelope="pow1")
            expected_pow1 = 1.0 / (np.asarray(u) + (1.0 - np.asarray(u)) * np.exp(-0.5 * rho_pos))
            np.testing.assert_allclose(d_pow1, expected_pow1, rtol=1e-13)

            for env in ("asinh", "pow1"):
                fn = lambda r: jnp.sum(_source_template_scale_from_normalized(u, r, envelope=env))
                val0, grad0 = jax.value_and_grad(fn)(jnp.asarray(0.0, dtype=jnp.float64))
                np.testing.assert_allclose(val0, float(u.size), rtol=1e-14)
                eps = 1e-6
                fd0 = (fn(jnp.asarray(eps, dtype=jnp.float64)) - val0) / eps
                assert np.isfinite(grad0) and float(grad0) > 0.0
                np.testing.assert_allclose(grad0, fd0, rtol=1e-5, atol=1e-6)

                valp, gradp = jax.value_and_grad(fn)(jnp.asarray(1.5, dtype=jnp.float64))
                fdp = (
                    fn(jnp.asarray(1.5 + eps, dtype=jnp.float64))
                    - fn(jnp.asarray(1.5 - eps, dtype=jnp.float64))
                ) / (2.0 * eps)
                np.testing.assert_allclose(gradp, fdp, rtol=1e-7, atol=1e-8)

            # Overflow safety in inactive branch: rho=1500 gives inf without NaN/crash in jit
            inf_scale = jax.jit(
                lambda r: _source_template_scale_from_normalized(u, r, envelope="pow1")
            )(jnp.asarray(1500.0, dtype=jnp.float64))
            assert np.isinf(float(inf_scale[0]))
            assert np.isfinite(float(inf_scale[-1]))

    def test_traced_rho_changes_scale(self):
        source = jnp.array([0.0, 1.0, 3.0, 0.0])

        def build(rho):
            return source_template_scale_map(source, 2, rho=rho)

        scale_low = jax.jit(build)(jnp.asarray(0.5))
        scale_high = jax.jit(build)(jnp.asarray(3.0))

        assert scale_low is not None
        assert scale_high is not None
        assert scale_low.shape == (4,)
        assert jnp.all(jnp.isfinite(scale_low))
        assert jnp.all(jnp.isfinite(scale_high))
        assert float(scale_high[0]) > float(scale_low[0])
        assert np.isclose(float(scale_high[2]), 1.0)

    def test_traced_zero_rho_returns_uniform_scale(self):
        source = jnp.array([0.0, 1.0, 3.0, 0.0])

        @jax.jit
        def build(rho):
            return source_template_scale_map(
                source, 2, rho=rho,
            )

        scale = build(jnp.asarray(0.0))
        np.testing.assert_allclose(np.asarray(scale), np.ones(4), atol=1e-6)

    def test_accepts_flat_or_2d_source_templates(self):
        source_2d = jnp.array([[0.0, 1.0], [2.0, 3.0]])
        scale_2d = source_template_scale_map(source_2d, 2, rho=1.0)
        scale_1d = source_template_scale_map(
            source_2d.ravel(), 2, rho=1.0,
        )
        np.testing.assert_allclose(np.asarray(scale_2d), np.asarray(scale_1d))

    def test_rejects_wrong_template_shape(self):
        with pytest.raises(ValueError, match="source_pixels must have shape"):
            source_template_scale_map(jnp.ones((3, 2)), 3, rho=1.0)

    def test_rejects_invalid_static_rho(self):
        with pytest.raises(ValueError, match="rho must be"):
            source_template_scale_map(jnp.ones((2, 2)), 2, rho=-1.0)

    def test_percentile_reference_clips_outliers(self):
        source = jnp.concatenate([jnp.ones(399), jnp.asarray([1000.0])])
        scale = source_template_scale_map(source, 20, rho=2.0)
        assert scale is not None
        assert np.isclose(float(scale[-1]), 1.0)


@pytest.mark.unit
class TestRetiredAdaptiveRegPath:
    """Old seed-ray adaptive regularization APIs are no longer active."""

    @pytest.mark.parametrize(
        "kwarg",
        [
            {"adaptive_reg_mode": "brightness_only"},
            {"adaptive_reg_smooth_sigma": 1.0},
            {"adaptive_reg_freeze": True},
        ],
    )
    def test_source_model_rejects_retired_kwargs(self, kwarg):
        with pytest.raises(TypeError):
            PixelizedSourceModel(n=5, log_lambda_reg=0.0,
                regularization_type="first-order",
                **kwarg,
                regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
            )

    def test_dense_backend_requires_reference_for_adaptive_reg(self):
        with pytest.raises(ValueError, match="requires adapt_image"):
            _dense_prob(n=5, rho=1.0)

    def test_dense_backend_has_no_freeze_api(self):
        model = _dense_prob(n=5, rho=0.0)
        assert not hasattr(model, "freeze_scale")
        assert not hasattr(model, "unfreeze_scale")


@pytest.mark.integration
class TestAdaptiveRegIntegration:
    """End-to-end evidence finiteness with adaptive regularization enabled."""

    @staticmethod
    def _mock_image():
        """Build a mock lensed image from a compact source for finite evidence."""
        sie = SIE(theta_E=0.12, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
        for p in [sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y]:
            p.to_static()
        log_lambda = ParamU(
            "log_lambda_reg", 0.0, prior_type="uniform",
            prior_settings=[jnp.log(1e-3), jnp.log(1e3)],
        )
        log_lambda.to_dynamic()
        source = PixelizedSourceModel(
            n=5, log_lambda_reg=log_lambda,
            regularization_type="second-order", regularization_geometry="pixel",
            adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        phys = PhysicalModel(
            lens_mass=[sie], source_light=[source], lens_light=[],
        )
        config = SimulatorConfig(
            dpix=0.08, npix=10,
            psf_kernel=_delta_psf(),
        )
        sim = PixelizedLensSimulator(phys, config)
        true_src = jnp.abs(jnp.linspace(-1.0, 1.0, 25))
        mock = sim.simulate(true_src, psf_kernel=_delta_psf())
        noise = jnp.ones((10, 10)) * 0.05
        return mock, noise

    def test_dense_uniform_finite_evidence(self):
        """Dense backend remains finite for uniform pixelized regularization."""
        mock, noise = self._mock_image()
        model = _dense_prob(
            n=5, rho=0.0,
            image_data=mock, noise_map=noise,
        )
        log_ev = model()
        assert jnp.shape(log_ev) == ()
        assert jnp.isfinite(log_ev)

    def test_operator_adapt_image_finite_evidence(self):
        """Operator backend: projected reference brightness yields finite evidence."""
        mock, noise = self._mock_image()
        model = _operator_prob(
            n=5, rho=1.0,
            image_data=mock, noise_map=noise,
            fixed_source_bbox=(-0.3, 0.3, -0.3, 0.3),
            adapt_image=mock,
        )
        log_ev = model()
        assert jnp.shape(log_ev) == ()
        assert jnp.isfinite(log_ev)

    def test_operator_adapt_image_reuses_evidence_inputs(self):
        """Repeated operator calls reuse the same reference arc and bbox."""
        mock, noise = self._mock_image()
        model = _operator_prob(
            n=5, rho=1.0,
            image_data=mock, noise_map=noise,
            fixed_source_bbox=(-0.3, 0.3, -0.3, 0.3),
            adapt_image=mock,
        )
        log_ev_1 = float(model())
        log_ev_2 = float(model())
        assert np.isfinite(log_ev_1)
        assert abs(log_ev_1 - log_ev_2) < 1e-2 * abs(log_ev_1)


if __name__ == "__main__":
    pytest.main()


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["zero-order", "first-order", "second-order"])
def test_operator_regularization_preparation_has_linear_storage(regularization_type):
    """Preparing a source prior must not allocate dense source-sized operators."""
    n = 48
    existing = {id(array) for array in jax.live_arrays()}
    builder = FiniteDifferenceRegularization(n, regularization_type, adaptive_reg_weighting_scheme="node")
    reg_data = builder.make_reg_data()
    jax.block_until_ready(reg_data)
    allocated = sum(
        array.nbytes for array in jax.live_arrays() if id(array) not in existing
    )
    # Even an O(Ns) topology with several arrays fits comfortably here. A
    # single Ns-by-Ns float32 array would require more than 20 MiB.
    assert allocated < 128 * n * n


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["zero-order", "first-order", "second-order"])
def test_explicit_double_precision_survives_source_prior_preparation(regularization_type):
    """Explicit x64 scale arrays retain their precision in compact priors."""
    with jax.experimental.disable_x64():
        builder = FiniteDifferenceRegularization(4, regularization_type, adaptive_reg_weighting_scheme="node")
        builder.matrix()
    with jax.experimental.enable_x64():
        scale = jnp.linspace(0.5, 1.75, 16, dtype=jnp.float64)
        reg_data = builder.make_reg_data(scale=scale)
        diagonal = builder.diag_R(scale=scale)
        block = builder.block_diag_R(0, 4, 0, 4, scale=scale)
        assert reg_data.scale.dtype == jnp.float64
        assert reg_data.inv_scale.dtype == jnp.float64
        assert diagonal.dtype == block.dtype == jnp.float64
        matrix = builder.matrix(scale=scale)
        assert matrix.dtype == jnp.float64
        np.testing.assert_allclose(block, matrix, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(diagonal, np.diag(matrix), rtol=1e-13, atol=1e-13)
        assert builder.logdet_free(scale=scale, block_size=4).dtype == jnp.float64


@pytest.mark.unit
@pytest.mark.parametrize("regularization_type", ["first-order", "second-order"])
def test_first_dense_request_is_jittable_and_differentiable(regularization_type):
    """Lazy constants remain valid across subsequent traces and gradients."""
    builder = FiniteDifferenceRegularization(3, regularization_type, adaptive_reg_weighting_scheme="node")
    penalty = jax.jit(
        lambda s: jnp.trace(builder.matrix(scale=jnp.full((9,), s)))
    )
    first = penalty(jnp.asarray(2.0))
    second = penalty(jnp.asarray(4.0))
    np.testing.assert_allclose(second, 4.0 * first, rtol=1e-6)
    np.testing.assert_allclose(jax.grad(penalty)(jnp.asarray(2.0)), first, rtol=1e-6)


def _pixel_energy(values, order):
    """Independent sum over grid lines, counting each corner on both axes."""
    if order == "zero-order":
        return np.sum(values**2)
    total = 0.0
    for lines in (values, values.T):
        for line in lines:
            total += line[0] ** 2 + line[-1] ** 2
            slopes = np.diff(line)
            if order == "first-order":
                total += np.sum(slopes**2)
            else:
                total += slopes[0] ** 2 + slopes[-1] ** 2 + np.sum(np.diff(slopes)**2)
    return total


@pytest.mark.unit
@pytest.mark.parametrize("order", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("envelope", [None, "asinh", "pow1"])
def test_pixel_prior_actions_match_difference_sum(order, n, envelope):
    with jax.experimental.enable_x64():
        prior = FiniteDifferenceRegularization(n, order, adaptive_reg_weighting_scheme="node")
        source = jnp.cos(1.7 * jnp.arange(n * n))
        scale = None
        if envelope:
            scale = source_template_scale_map(
                jnp.linspace(0, 1, n * n), n, rho=2.5, envelope=envelope,
            ).astype(jnp.float64)
        scaled = source if scale is None else scale * source
        expected = _pixel_energy(np.asarray(scaled).reshape(n, n), order)
        matrix = prior.matrix(scale=scale)
        np.testing.assert_array_equal(matrix, matrix.T)
        assert np.linalg.eigvalsh(matrix).min() > 0
        action = jax.jit(prior.matvec_free)(source, scale=scale)
        np.testing.assert_allclose(action, matrix @ source, atol=1e-12, rtol=1e-12)
        factor = prior.apply_factor_free(source[:, None], prior.make_reg_data(scale=scale))
        np.testing.assert_allclose(jnp.sum(factor**2), expected, rtol=1e-12)
        np.testing.assert_allclose(source @ action, expected, rtol=1e-12)
        energy = prior.quadratic_form_free(source, scale=scale)
        np.testing.assert_allclose(energy, expected, rtol=1e-12)
        reflected = scaled.reshape(n, n)[:, ::-1].ravel()
        np.testing.assert_allclose(prior.quadratic_form_free(reflected), energy, rtol=1e-12)
