# pyright: reportMissingImports=false

"""
TDD specifications for pixelized source inversion workflows.

These tests define the expected public behavior for the first pixelized-source
simulator and Bayesian evidence probability model. They intentionally exercise
small synthetic problems so the future implementation can be validated quickly.
"""

import jax
import numpy as np
import pytest
import jax.numpy as jnp
import TinyLensGpu.ObservationModel.LensImage.pixelized_image_model as dense_image_model
import caskade as ck
from scipy.linalg import cho_solve
from scipy.signal import fftconvolve

from TinyLensGpu.ForwardSimulation import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.utils.geometry.transforms import phi_q2_ellipticity
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
)
from TinyLensGpu.utils.lensing.mapping import infer_source_bbox as infer_square_source_bbox
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.Inference.build_prior import make_prior_transformation
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import (
    ConstantBackground,
    GaussianEllipse,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Mass import SIE
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import PixelizedSourceModel
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel


def _delta_psf() -> jnp.ndarray:
    """Return a normalized Dirac-delta PSF kernel."""
    return jnp.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])


def _blur_psf() -> jnp.ndarray:
    """Return a compact non-delta PSF kernel for FFT-convolution tests."""
    return jnp.asarray([[0.05, 0.10, 0.05], [0.10, 0.40, 0.10], [0.05, 0.10, 0.05]])


def _dynamic_sie() -> SIE:
    """Build a simple mass model with one dynamic parameter."""
    theta_e = ParamU("theta_E", 0.12, prior_type="uniform", prior_settings=[0.05, 0.20], limits=[0.0, 1.0])
    sie = SIE(theta_E=theta_e, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    sie.theta_E.to_dynamic()
    for param in [sie.e1, sie.e2, sie.center_x, sie.center_y]:
        param.to_static()
    return sie


def _static_parametric_source() -> GaussianEllipse:
    """Build a static parametric source used in invalid mixed-source tests."""
    source = GaussianEllipse(flux=1.0, sigma=0.1, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    for param in [source.flux, source.sigma, source.e1, source.e2, source.center_x, source.center_y]:
        param.to_static()
    return source


def _pixelized_source(*, log_lambda_value: float = 0.0) -> PixelizedSourceModel:
    """Build a pixelized source with dynamic regularization parameters."""
    log_lambda_reg = ParamU(
        "log_lambda_reg",
        log_lambda_value,
        prior_type="uniform",
        prior_settings=[jnp.log(1.0e-3), jnp.log(1.0e3)],
        limits=[jnp.log(1.0e-6), jnp.log(1.0e6)],
    )
    log_lambda_reg.to_dynamic()
    return PixelizedSourceModel(
        n=5, log_lambda_reg=log_lambda_reg,
        regularization_type="second-order", regularization_geometry="pixel",
        adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )


def _physical_model(*, source: PixelizedSourceModel | None = None) -> PhysicalModel:
    """Build the canonical tiny pixelized physical model."""
    return PhysicalModel(lens_mass=[_dynamic_sie()], source_light=[source or _pixelized_source()], lens_light=[])


def _simulator(
    *,
    mask: jnp.ndarray | None = None,
    psf_kernel: jnp.ndarray | None = None,
    phys_model: PhysicalModel | None = None,
    nsub: int = 1,
) -> PixelizedLensSimulator:
    """Build a small pixelized lens simulator for fast unit tests."""
    config = SimulatorConfig(
        dpix=0.08,
        npix=10,
        nsub=nsub,
        psf_kernel=psf_kernel if psf_kernel is not None else _delta_psf(),
        mask=mask,
    )
    return PixelizedLensSimulator(phys_model or _physical_model(), config)


def _prob_model(
    *,
    image_data: jnp.ndarray | None = None,
    noise_map: jnp.ndarray | None = None,
    psf_kernel: jnp.ndarray | None = None,
    source: PixelizedSourceModel | None = None,
    mask: jnp.ndarray | None = None,
    nsub: int = 1,
    position_likelihood: dict | None = None,
    fixed_source_bbox: tuple[float, float, float, float] | None = None,
    adapt_image=None,
) -> PixelizedImageProbModel:
    """Build a small pixelized evidence model."""
    data = image_data if image_data is not None else jnp.zeros((10, 10))
    noise = noise_map if noise_map is not None else jnp.ones((10, 10)) * 0.1
    return PixelizedImageProbModel(
        image_data=data,
        noise_map=noise,
        psf_kernel=psf_kernel if psf_kernel is not None else _delta_psf(),
        dpix=0.08,
        phys_model=_physical_model(source=source),
        mask=mask,
        nsub=nsub,
        position_likelihood=position_likelihood,
        fixed_source_bbox=fixed_source_bbox,
        adapt_image=adapt_image,
    )


def _assert_square_bbox(source_bbox) -> None:
    xmin, xmax, ymin, ymax = source_bbox
    assert jnp.allclose(xmax - xmin, ymax - ymin)


@pytest.mark.unit
def test_pixelized_simulator_returns_full_2d_image_matching_data_shape() -> None:
    """Test that simulate returns a full image-plane array, not only unmasked pixels."""
    mask = jnp.zeros((10, 10), dtype=bool).at[0, 0].set(True).at[4, 4].set(True)
    simulator = _simulator(mask=mask)
    source_pixels = jnp.linspace(-1.0, 1.0, 25)

    model_image = simulator.simulate(source_pixels)

    assert model_image.shape == mask.shape
    assert jnp.all(jnp.isfinite(model_image))


@pytest.mark.unit
def test_delta_psf_simulation_places_mapping_product_on_unmasked_pixels() -> None:
    """Test that the delta-PSF path approximates the dense mapping product."""
    mask = jnp.zeros((10, 10), dtype=bool).at[1, 1].set(True).at[7, 2].set(True)
    simulator = _simulator(mask=mask, psf_kernel=_delta_psf())
    source_pixels = jnp.arange(25, dtype=float) - 12.0

    design_matrix, _ = simulator.design_matrix(psf_kernel=_delta_psf())
    model_image = simulator.simulate(source_pixels, psf_kernel=_delta_psf())

    assert jnp.allclose(model_image[~mask], design_matrix @ source_pixels, atol=1e-4)


@pytest.mark.unit
def test_non_delta_psf_simulation_uses_fft_convolution_and_is_finite() -> None:
    """Test that the non-delta PSF branch returns finite convolved values."""
    simulator = _simulator(psf_kernel=_blur_psf())
    source_pixels = jnp.linspace(0.1, 2.5, 25)

    model_image = simulator.simulate(source_pixels, psf_kernel=_blur_psf())

    unconvolved = simulator.simulate(source_pixels, psf_kernel=_delta_psf())


    assert model_image.shape == (10, 10)
    assert jnp.all(jnp.isfinite(model_image))
    assert not jnp.allclose(model_image, unconvolved)


@pytest.mark.unit
def test_design_matrix_shape_matches_unmasked_pixels_and_source_grid() -> None:
    """Test design-matrix dimensions for a masked 10x10 image and 5x5 source."""
    mask = jnp.zeros((10, 10), dtype=bool).at[0, :].set(True).at[:, 0].set(True)
    simulator = _simulator(mask=mask)

    design_matrix, _ = simulator.design_matrix()

    assert design_matrix.shape == (int(jnp.sum(~mask)), 25)


@pytest.mark.unit
def test_infer_source_bbox_uses_lensed_coordinate_extent_with_floor() -> None:
    """Test source bounding-box inference from ray-traced coordinates."""
    simulator = _simulator()
    beta_x = jnp.asarray([-0.2, 0.3, 0.1])
    beta_y = jnp.asarray([0.4, -0.1, 0.05])
    tiny_beta = jnp.asarray([0.0, 1.0e-14])

    xmin, xmax, ymin, ymax = simulator.infer_source_bbox(
        beta_x, beta_y, padding=0.05, outlier_frac=0.0
    )
    span_x, span_y = 0.5, 0.5
    assert jnp.allclose(xmin, -0.2 - 0.05 * span_x)
    assert jnp.allclose(xmax, 0.3 + 0.05 * span_x)
    assert jnp.allclose(ymin, -0.1 - 0.05 * span_y)
    assert jnp.allclose(ymax, 0.4 + 0.05 * span_y)
    # Tiny values still produce a valid (non-degenerate) bbox
    xmin_t, xmax_t, ymin_t, ymax_t = simulator.infer_source_bbox(
        tiny_beta, tiny_beta, padding=0.05, outlier_frac=0.0
    )
    assert xmax_t > xmin_t and ymax_t > ymin_t


@pytest.mark.unit
def test_pixelized_simulator_infers_square_source_bbox_for_asymmetric_betas() -> None:
    """Test dense pixelized simulator expands asymmetric bbox spans to square."""
    simulator = _simulator()
    beta_x = jnp.asarray([0.0, 3.0])
    beta_y = jnp.asarray([-0.2, 0.2])

    source_bbox = simulator.infer_source_bbox(
        beta_x, beta_y, padding=0.0, outlier_frac=0.0
    )

    _assert_square_bbox(source_bbox)
    xmin, xmax, ymin, ymax = source_bbox
    assert jnp.allclose(xmin, 0.0)
    assert jnp.allclose(xmax, 3.0)
    assert jnp.allclose(ymin, -1.5)
    assert jnp.allclose(ymax, 1.5)


@pytest.mark.unit
def test_bayesian_evidence_returns_finite_scalar_for_tiny_problem() -> None:
    """Test that the evidence call returns one finite scalar value."""
    model = _prob_model(image_data=jnp.ones((10, 10)) * 0.05)

    log_evidence = model()

    assert jnp.shape(log_evidence) == ()
    assert jnp.isfinite(log_evidence)


@pytest.mark.unit
def test_evidence_prefers_reasonable_regularization_over_extreme_values() -> None:
    """Test evidence ranking rejects strongly under- and over-smoothed solutions."""
    reference = _prob_model(image_data=jnp.ones((10, 10)) * 0.5, source=_pixelized_source(log_lambda_value=0.0))
    model_image, _ = reference.forward_model(return_source=True)
    noise_map = jnp.ones((10, 10)) * 0.05

    reasonable = _prob_model(image_data=model_image, noise_map=noise_map, source=_pixelized_source(log_lambda_value=0.0))
    under_smoothed = _prob_model(image_data=model_image, noise_map=noise_map, source=_pixelized_source(log_lambda_value=jnp.log(1.0e-8)))
    over_smoothed = _prob_model(image_data=model_image, noise_map=noise_map, source=_pixelized_source(log_lambda_value=jnp.log(1.0e8)))

    reasonable_log_evidence = reasonable()

    assert reasonable_log_evidence > under_smoothed()
    assert reasonable_log_evidence > over_smoothed()


@pytest.mark.unit
def test_source_reconstruction_allows_negative_values_without_nnls_constraint() -> None:
    """Test that the linear solve can reconstruct signed source pixels."""
    true_source = jnp.linspace(-1.0, 1.0, 25)
    simulator = _simulator(psf_kernel=_delta_psf())
    image_data = simulator.simulate(true_source, psf_kernel=_delta_psf())
    model = _prob_model(image_data=image_data, noise_map=jnp.ones((10, 10)) * 0.01, psf_kernel=_delta_psf())

    _, source_pixels = model.forward_model(return_source=True)

    assert jnp.any(source_pixels < 0.0)
    assert jnp.all(jnp.isfinite(source_pixels))


@pytest.mark.unit
def test_nnls_solver_enforces_non_negative_source_pixels() -> None:
    """NNLS solver clamps source pixels to >= 0, even when unconstrained solve goes negative."""
    true_source = jnp.linspace(-1.0, 1.0, 25)
    simulator = _simulator(psf_kernel=_delta_psf())
    image_data = simulator.simulate(true_source, psf_kernel=_delta_psf())
    model = _prob_model(image_data=image_data, noise_map=jnp.ones((10, 10)) * 0.01, psf_kernel=_delta_psf())
    model.solver_type = "nnls"

    _, source_pixels = model.forward_model(return_source=True)

    assert jnp.all(source_pixels >= -1e-6)
    assert jnp.all(jnp.isfinite(source_pixels))


@pytest.mark.unit
def test_nnls_solver_reconstructs_positive_source() -> None:
    """NNLS solver faithfully reconstructs a strictly positive source."""
    true_source = jnp.abs(jnp.linspace(-1.0, 1.0, 25))
    simulator = _simulator(psf_kernel=_delta_psf())
    image_data = simulator.simulate(true_source, psf_kernel=_delta_psf())
    model = _prob_model(image_data=image_data, noise_map=jnp.ones((10, 10)) * 0.01, psf_kernel=_delta_psf())
    model.solver_type = "nnls"

    _, source_pixels = model.forward_model(return_source=True)

    assert jnp.all(source_pixels >= -1e-6)
    assert jnp.all(jnp.isfinite(source_pixels))
    assert jnp.any(source_pixels > 0.0)  # not all zeros


@pytest.mark.unit
def test_prior_transformation_sees_mass_and_regularization_parameters() -> None:
    """Test that prior extraction includes lens mass and lambda_reg parameters."""
    _, prior_specs = make_prior_transformation(_prob_model())

    assert {spec.name for spec in prior_specs} == {"theta_E", "log_lambda_reg"}


@pytest.mark.unit
def test_vectorized_likelihood_works_for_small_parameter_batch() -> None:
    """Test that the sampler-facing vectorized wrapper supports batched evidence."""
    model = _prob_model(image_data=jnp.ones((10, 10)) * 0.02)
    theta = jnp.asarray(model.get_values("flat"), dtype=float)
    batch = jnp.stack([theta, theta.at[-1].set(0.5), theta.at[-1].set(2.0)], axis=0)

    loglike = make_likelihood(model, vectorized=True)
    values = loglike(batch)

    assert values.shape == (3,)
    assert jnp.all(jnp.isfinite(values))


@pytest.mark.unit
@pytest.mark.parametrize(
    "phys_model, message",
    [
        (
            PhysicalModel(lens_mass=[_dynamic_sie()], source_light=[_pixelized_source(), _pixelized_source()], lens_light=[]),
            "single pixelized source",
        ),
        (
            PhysicalModel(lens_mass=[_dynamic_sie()], source_light=[_pixelized_source(), _static_parametric_source()], lens_light=[]),
            "parametric source",
        ),
    ],
)
def test_invalid_source_configurations_raise_value_error(phys_model: PhysicalModel, message: str) -> None:
    """Test restrictions on pixelized model composition."""
    with pytest.raises(ValueError, match=message):
        PixelizedImageProbModel(
            image_data=jnp.zeros((10, 10)),
            noise_map=jnp.ones((10, 10)) * 0.1,
            psf_kernel=_delta_psf(),
            dpix=0.08,
            phys_model=phys_model,
        )


@pytest.mark.unit
def test_pixelized_simulator_accepts_lens_light() -> None:
    """Test that pixelized simulator now accepts lens_light components."""
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import SersicEllipse
    lens_light = SersicEllipse(
        R_sersic=1.0, n_sersic=4.0, Ie=1.0,
        e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    )
    for p in [lens_light.R_sersic, lens_light.n_sersic, lens_light.Ie, lens_light.e1, lens_light.e2, lens_light.center_x, lens_light.center_y]:
        p.to_static()
    phys_model = PhysicalModel(
        lens_mass=[_dynamic_sie()],
        source_light=[_pixelized_source()],
        lens_light=[lens_light],
    )
    # Should not raise
    simulator = _simulator(phys_model=phys_model)
    assert simulator.has_lens_light
    assert simulator.n_lens_light == 1


@pytest.mark.unit
def test_build_lens_light_matrix_matches_independent_convolved_lens_light() -> None:
    """Test that build_lens_light_matrix matches independent PSF-convolved lens light."""
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import SersicEllipse
    from TinyLensGpu.ForwardSimulation.LensImage.config import make_grid_2d

    lens_light = SersicEllipse(
        R_sersic=1.0, n_sersic=4.0, Ie=1.0,
        e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    )
    for p in [lens_light.R_sersic, lens_light.n_sersic, lens_light.Ie, lens_light.e1, lens_light.e2, lens_light.center_x, lens_light.center_y]:
        p.to_static()

    phys_model = PhysicalModel(
        lens_mass=[_dynamic_sie()],
        source_light=[_pixelized_source()],
        lens_light=[lens_light],
    )

    psf = _blur_psf()
    simulator = _simulator(phys_model=phys_model, psf_kernel=psf)

    # Build lens light matrix via the method under test
    L = simulator.build_lens_light_matrix()  # (Nd, Nl), Nl=1
    assert L.shape == (simulator.flat_indices.shape[0], 1)

    # Independent ground truth: evaluate lens light on native grid,
    # convolve with PSF, extract active pixels
    xgrid, ygrid = make_grid_2d(10, 0.08)
    lens_img = lens_light.light(x=xgrid, y=ygrid)
    expected_convolved = fftconvolve(np.array(lens_img), np.array(psf), mode="same")
    expected_1d = expected_convolved.ravel()[np.array(simulator.flat_indices)]

    # Compare: unit-amplitude basis, should match closely
    L_np = np.array(L).ravel()
    assert np.allclose(L_np, expected_1d, atol=1e-6)


@pytest.mark.unit
def test_build_lens_light_matrix_returns_empty_for_no_lens_light() -> None:
    """Test that build_lens_light_matrix returns (Nd, 0) when no lens light present."""
    simulator = _simulator()
    L = simulator.build_lens_light_matrix()
    assert L.shape == (simulator.flat_indices.shape[0], 0)
    assert L.dtype == jnp.float32


@pytest.mark.unit
def test_joint_design_matrix_shape_adds_lens_columns() -> None:
    """Test that joint design matrix [F|L] has correct shape."""
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import SersicEllipse
    lens_light = SersicEllipse(
        R_sersic=1.0, n_sersic=4.0, Ie=1.0,
        e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    )
    for p in [lens_light.R_sersic, lens_light.n_sersic, lens_light.Ie, lens_light.e1, lens_light.e2, lens_light.center_x, lens_light.center_y]:
        p.to_static()
    phys_model = PhysicalModel(
        lens_mass=[_dynamic_sie()],
        source_light=[_pixelized_source()],
        lens_light=[lens_light],
    )
    simulator = _simulator(phys_model=phys_model)
    design_matrix, _ = simulator.design_matrix()
    n_source = simulator.n_source_pixels
    n_lens = simulator.n_lens_light
    n_data = simulator.flat_indices.shape[0]
    assert design_matrix.shape == (n_data, n_source + n_lens)


@pytest.mark.unit
def test_source_only_design_matrix_is_unchanged() -> None:
    """Test that source-only design matrix shape is unchanged."""
    simulator = _simulator()
    design_matrix, _ = simulator.design_matrix()
    n_source = simulator.n_source_pixels
    n_data = simulator.flat_indices.shape[0]
    assert design_matrix.shape == (n_data, n_source)
    assert not simulator.has_lens_light


@pytest.mark.unit
def test_joint_evidence_is_finite_for_lens_light() -> None:
    """Test that joint evidence with lens_light returns finite scalar."""
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import SersicEllipse
    lens_light = SersicEllipse(
        R_sersic=1.0, n_sersic=4.0, Ie=1.0,
        e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    )
    for p in [lens_light.R_sersic, lens_light.n_sersic, lens_light.Ie, lens_light.e1, lens_light.e2, lens_light.center_x, lens_light.center_y]:
        p.to_static()
    phys_model = PhysicalModel(
        lens_mass=[_dynamic_sie()],
        source_light=[_pixelized_source()],
        lens_light=[lens_light],
    )
    model = PixelizedImageProbModel(
        image_data=jnp.ones((10, 10)) * 0.05,
        noise_map=jnp.ones((10, 10)) * 0.1,
        psf_kernel=_delta_psf(),
        dpix=0.08,
        phys_model=phys_model,
    )
    log_evidence = model()
    assert jnp.shape(log_evidence) == ()
    assert jnp.isfinite(log_evidence)


@pytest.mark.unit
def test_forward_model_returns_image_and_source_when_requested() -> None:
    """Test return_source=True returns both model image and source pixels."""
    model = _prob_model(image_data=jnp.ones((10, 10)) * 0.03)

    model_image, source_pixels = model.forward_model(return_source=True)

    assert model_image.shape == (10, 10)
    assert source_pixels.shape == (25,)
    assert jnp.all(jnp.isfinite(model_image))
    assert jnp.all(jnp.isfinite(source_pixels))


@pytest.mark.unit
def test_nsub_two_design_matrix_matches_simulate_on_active_pixels() -> None:
    """Test design_matrix and simulate are consistent when nsub > 1."""
    mask = jnp.zeros((10, 10), dtype=bool).at[1, 1].set(True).at[7, 2].set(True)
    simulator = _simulator(mask=mask, nsub=2, psf_kernel=_delta_psf())
    source_pixels = jnp.arange(25, dtype=float) - 12.0

    design_matrix, _ = simulator.design_matrix(psf_kernel=_delta_psf())
    model_image = simulator.simulate(source_pixels, psf_kernel=_delta_psf())

    assert jnp.allclose(model_image[~mask], design_matrix @ source_pixels, atol=1e-4)


@pytest.mark.unit
def test_nsub_two_returns_finite_convolved_image() -> None:
    """Test nsub=2 with a non-delta PSF returns finite values."""
    simulator = _simulator(nsub=2, psf_kernel=_blur_psf())
    source_pixels = jnp.linspace(0.1, 2.5, 25)

    model_image = simulator.simulate(source_pixels, psf_kernel=_blur_psf())

    assert model_image.shape == (10, 10)
    assert jnp.all(jnp.isfinite(model_image))


@pytest.mark.unit
def test_nsub_two_prob_model_returns_finite_evidence() -> None:
    """Test that PixelizedImageProbModel with nsub=2 returns finite evidence."""
    model = _prob_model(image_data=jnp.ones((10, 10)) * 0.05, nsub=2)

    log_evidence = model()

    assert jnp.shape(log_evidence) == ()
    assert jnp.isfinite(log_evidence)


@pytest.mark.unit
def test_nsub_two_forward_model_reconstructs_source() -> None:
    """Test forward_model with nsub=2 solves source pixels correctly."""
    true_source = jnp.linspace(-1.0, 1.0, 25)
    simulator = _simulator(nsub=2, psf_kernel=_delta_psf())
    image_data = simulator.simulate(true_source, psf_kernel=_delta_psf())
    model = _prob_model(image_data=image_data, noise_map=jnp.ones((10, 10)) * 0.01, psf_kernel=_delta_psf(), nsub=2)

    _, source_pixels = model.forward_model(return_source=True)

    assert source_pixels.shape == (25,)
    assert jnp.all(jnp.isfinite(source_pixels))


def _gaussian_psf_kernel(size: int = 5, sigma_pixels: float = 0.8) -> np.ndarray:
    if size % 2 == 0:
        raise ValueError("PSF kernel size must be odd")
    coord = np.arange(size) - size // 2
    xx, yy = np.meshgrid(coord, coord)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_pixels**2))
    kernel /= kernel.sum()
    return kernel


@pytest.mark.unit
@pytest.mark.parametrize("nsub", [1, 2])
def test_pixelized_mapping_and_design_matrix_match_independent_lensed_source_truth(nsub: int) -> None:
    """Test that L @ s and M @ s match an independent ground-truth lensed image.

    The ground-truth lensed image is built from parametric Gaussian sources
    evaluated directly via PhysicalModel.source_surface_brightness, independent
    of the pixelized bilinear mapping path.  For the ideal (unconvolved) check
    the mapping matrix is built on the native-resolution grid; when nsub > 1
    the design_matrix path uses the sub-grid internally and aggregates back to
    native resolution before PSF convolution.

    The PSF ground truth clips emission to the default arc, convolves with
    zero extension and then applies the observation mask.
    """
    npix = 30
    dpix = 0.08
    source_n = 15
    source_bbox_test = (-0.6, 0.6, -0.6, 0.6)

    psf_kernel = _gaussian_psf_kernel(size=5, sigma_pixels=0.8)

    xgrid, ygrid = tuple(np.asarray(v) for v in make_grid_2d(npix, dpix))
    center_x, center_y = 0.0, 0.0
    radius = np.hypot(xgrid - center_x, ygrid - center_y)
    mask = ~((radius >= 0.65) & (radius <= 1.18))

    e1_1, e2_1 = phi_q2_ellipticity(np.deg2rad(-20.0), 0.72)
    e1_1, e2_1 = float(e1_1), float(e2_1)
    true_src1 = GaussianEllipse(
        flux=1.0 * 2.0 * np.pi * 0.16**2,
        sigma=0.16,
        e1=e1_1,
        e2=e2_1,
        center_x=0.04,
        center_y=0.02,
    )
    for p in [true_src1.flux, true_src1.sigma, true_src1.e1, true_src1.e2, true_src1.center_x, true_src1.center_y]:
        p.to_static()

    e1_2, e2_2 = phi_q2_ellipticity(np.deg2rad(35.0), 0.85)
    e1_2, e2_2 = float(e1_2), float(e2_2)
    true_src2 = GaussianEllipse(
        flux=0.35 * 2.0 * np.pi * 0.10**2,
        sigma=0.10,
        e1=e1_2,
        e2=e2_2,
        center_x=-0.08,
        center_y=0.07,
    )
    for p in [true_src2.flux, true_src2.sigma, true_src2.e1, true_src2.e2, true_src2.center_x, true_src2.center_y]:
        p.to_static()

    e1_lens, e2_lens = phi_q2_ellipticity(np.deg2rad(28.0), 0.76)
    e1_lens, e2_lens = float(e1_lens), float(e2_lens)
    sie = SIE(theta_E=1.12, e1=e1_lens, e2=e2_lens, center_x=center_x, center_y=center_y)
    for p in [sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y]:
        p.to_static()

    gt_phys = PhysicalModel(lens_mass=[sie], source_light=[true_src1, true_src2], lens_light=[])

    beta_x, beta_y = gt_phys.deflection(xgrid, ygrid)
    ideal_lensed_truth = np.asarray(gt_phys.source_surface_brightness(beta_x, beta_y))

    source_x_axis = np.linspace(source_bbox_test[0], source_bbox_test[1], source_n)
    source_y_axis = np.linspace(source_bbox_test[2], source_bbox_test[3], source_n)
    source_xx, source_yy = np.meshgrid(source_x_axis, source_y_axis, indexing="xy")
    source_pixels = np.asarray(gt_phys.source_surface_brightness(source_xx, source_yy)).ravel()

    pixelized_src = PixelizedSourceModel(
        n=source_n, log_lambda_reg=jnp.log(1.0),
        regularization_type="second-order", regularization_geometry="pixel",
        adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    test_phys = PhysicalModel(lens_mass=[sie], source_light=[pixelized_src], lens_light=[])
    config = SimulatorConfig(
        dpix=dpix,
        npix=npix,
        nsub=nsub,
        psf_kernel=psf_kernel,
        mask=jnp.asarray(mask),
    )
    simulator = PixelizedLensSimulator(test_phys, config)

    # Build the native-resolution mapping matrix (no sub-grid).  For nsub=1
    # this is the same as the internal ray-tracing grid; for nsub>1 the
    # design_matrix path traces on the sub-grid and aggregates, so this
    # ideal check only validates the native-resolution interpolation.
    mapping_matrix = simulator.build_mapping_matrix(source_bbox=source_bbox_test)
    m_ideal = np.asarray(mapping_matrix @ jnp.asarray(source_pixels))
    expected_ideal = ideal_lensed_truth[~mask]

    ideal_rms = np.sqrt(np.mean((m_ideal - expected_ideal) ** 2))
    truth_scale = max(float(np.max(np.abs(expected_ideal))), 1.0e-12)
    # The 5% threshold might seem weak, but it is tightly bound to the coarse grid
    # resolution used in this test (npix=30, source_n=15) to keep the test fast.
    # A source with sigma=0.10 spans only ~1.25 pixels on this source grid.
    # Bilinear interpolation of such narrow features naturally introduces ~2-4% error.
    # Increasing resolution (e.g., npix=60, source_n=30) drops this error to ~0.6%.
    assert ideal_rms / truth_scale < 5.0e-2, (
        f"Ideal RMS relative error too large (nsub={nsub}): {ideal_rms / truth_scale:.3e}"
    )

    gx, gy = make_grid_2d(npix, dpix, nsub)
    bx, by = gt_phys.deflection(gx, gy)
    integrated = np.asarray(gt_phys.source_surface_brightness(bx, by))
    integrated = integrated.reshape(npix, nsub, npix, nsub).mean(axis=(1, 3))
    integrated[mask] = 0  # Default arc equals the fit, before PSF convolution.
    blurred_truth = fftconvolve(integrated, psf_kernel, mode="same")
    expected_blurred = blurred_truth[~mask]

    design_matrix, inferred_bbox = simulator.design_matrix(
        source_bbox=source_bbox_test,
        psf_kernel=jnp.asarray(psf_kernel),
    )
    m_blurred = np.asarray(design_matrix @ jnp.asarray(source_pixels))

    model_image = simulator.simulate(
        jnp.asarray(source_pixels),
        source_bbox=source_bbox_test,
        psf_kernel=jnp.asarray(psf_kernel),
    )

    blurred_matrix_rms = np.sqrt(np.mean((m_blurred - expected_blurred) ** 2))
    blurred_sim_rms = np.sqrt(np.mean((np.asarray(model_image)[~mask] - expected_blurred) ** 2))
    blurred_scale = max(float(np.max(np.abs(expected_blurred))), 1.0e-12)

    # Similarly, the 5% threshold here is due to the coarse resolution.
    assert blurred_matrix_rms / blurred_scale < 5.0e-2, (
        f"Blurred matrix RMS too large (nsub={nsub}): {blurred_matrix_rms / blurred_scale:.3e}"
    )
    assert blurred_sim_rms / blurred_scale < 5.0e-2, (
        f"Blurred sim RMS too large (nsub={nsub}): {blurred_sim_rms / blurred_scale:.3e}"
    )

    assert jnp.allclose(jnp.array(inferred_bbox), jnp.array(source_bbox_test))


@pytest.mark.unit
def test_pixelized_position_likelihood_evidence_is_finite() -> None:
    """PixelizedImageProbModel with position_likelihood returns a finite scalar."""
    model = _prob_model(
        image_data=jnp.ones((10, 10)) * 0.05,
        position_likelihood={
            "positions": [(0.0, 0.0), (0.1, 0.1)],
            "threshold_arcsec": 0.3,
            "min_log_like": -1.0e10,
        },
    )
    log_evidence = model()
    assert jnp.shape(log_evidence) == ()
    assert jnp.isfinite(log_evidence)


@pytest.mark.unit
def test_pixelized_position_likelihood_inactive_returns_zero() -> None:
    """A very large threshold should yield zero penalty and unchanged evidence."""
    model_without = _prob_model(image_data=jnp.ones((10, 10)) * 0.05)
    model_with = _prob_model(
        image_data=jnp.ones((10, 10)) * 0.05,
        position_likelihood={
            "positions": [(0.0, 0.0), (0.1, 0.1)],
            "threshold_arcsec": 1.0e3,
            "min_log_like": -10.0,
        },
    )

    log_ev_without = float(model_without())
    log_ev_with = float(model_with())
    assert np.isclose(log_ev_with, log_ev_without, atol=1e-4)


@pytest.mark.unit
def test_pixelized_position_likelihood_penalizes_bad_model() -> None:
    """A lens model with shifted centre should incur a negative penalty."""
    theta_e = ParamU("theta_E", 0.12, prior_type="uniform", prior_settings=[0.05, 0.20], limits=[0.0, 1.0])
    sie = SIE(theta_E=theta_e, e1=0.0, e2=0.0, center_x=0.5, center_y=0.0)
    sie.theta_E.to_dynamic()
    for param in [sie.e1, sie.e2, sie.center_x, sie.center_y]:
        param.to_static()

    source = _pixelized_source()
    phys_model = PhysicalModel(lens_mass=[sie], source_light=[source], lens_light=[])

    data = jnp.ones((10, 10)) * 0.05
    noise = jnp.ones((10, 10)) * 0.1

    prob_without = PixelizedImageProbModel(
        image_data=data,
        noise_map=noise,
        psf_kernel=_delta_psf(),
        dpix=0.08,
        phys_model=phys_model,
        nsub=1,
    )
    prob_with = PixelizedImageProbModel(
        image_data=data,
        noise_map=noise,
        psf_kernel=_delta_psf(),
        dpix=0.08,
        phys_model=phys_model,
        nsub=1,
        position_likelihood={
            "positions": [(0.0, 0.0), (0.1, 0.1)],
            "threshold_arcsec": 0.01,
            "min_log_like": -1.0e4,
        },
    )

    log_ev_without = float(prob_without())
    log_ev_with = float(prob_with())
    penalty = log_ev_with - log_ev_without

    assert penalty < 0.0
    assert log_ev_with < log_ev_without


@pytest.mark.unit
def test_pixelized_position_likelihood_diagnostics_after_make_likelihood() -> None:
    """Calling evaluate_with_diagnostics after jitted make_likelihood must not leak tracers."""
    from TinyLensGpu.Inference.build_prior import extract_prior_specs

    model = _prob_model(
        image_data=jnp.ones((10, 10)) * 0.05,
        position_likelihood={
            "positions": [(-0.5, 0.0), (0.5, 0.0)],
            "threshold_arcsec": 0.05,
            "min_log_like": -1.0e4,
        },
    )
    names = [spec.name for spec in extract_prior_specs(model)]
    theta0 = np.array([{"theta_E": 0.5, "log_lambda_reg": 0.0}[name] for name in names], dtype=np.float32)
    theta1 = np.array([{"theta_E": 0.15, "log_lambda_reg": 0.0}[name] for name in names], dtype=np.float32)

    loglike = make_likelihood(model, vectorized=True, vectorized_chunk_size=2)
    scores = np.asarray(loglike(np.stack([theta0, theta1])))
    assert scores.shape == (2,)
    assert np.all(np.isfinite(scores))

    res0, diag0 = model.evaluate_with_diagnostics(jnp.asarray(theta0))
    res1, diag1 = model.evaluate_with_diagnostics(jnp.asarray(theta1))
    assert diag0.valid and diag0.evidence_valid
    assert diag1.valid and diag1.evidence_valid
    assert diag0.position is not None and diag1.position is not None
    assert diag1.position.penalty < diag0.position.penalty
    np.testing.assert_allclose(
        [float(res0.log_evidence), float(res1.log_evidence)],
        scores,
        rtol=1e-4,
        atol=1e-3,
    )


@pytest.mark.unit
def test_source_grid_shape_invariant_under_mass_param_changes() -> None:
    """Test that source grid shape remains fixed when mass params change."""
    import jax
    theta_e = ParamU("theta_E", 0.12, prior_type="uniform", prior_settings=[0.05, 0.20], limits=[0.0, 1.0])
    sie = SIE(theta_E=theta_e, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    sie.theta_E.to_dynamic()
    for param in [sie.e1, sie.e2, sie.center_x, sie.center_y]:
        param.to_static()

    source = _pixelized_source()
    phys_model = PhysicalModel(lens_mass=[sie], source_light=[source], lens_light=[])
    simulator = _simulator(phys_model=phys_model)

    design_matrix_1, bbox_1 = simulator.design_matrix()
    shape_1 = design_matrix_1.shape

    sie.theta_E.value = 0.18
    design_matrix_2, bbox_2 = simulator.design_matrix()
    shape_2 = design_matrix_2.shape

    assert shape_1 == shape_2
    assert not jnp.allclose(jnp.array(bbox_1), jnp.array(bbox_2))
    assert not jnp.allclose(design_matrix_1, design_matrix_2)
    # theta_E increased → deflection angles larger → bbox must change
    span_1_x = jnp.array(bbox_1[1] - bbox_1[0])
    span_2_x = jnp.array(bbox_2[1] - bbox_2[0])
    span_1_y = jnp.array(bbox_1[3] - bbox_1[2])
    span_2_y = jnp.array(bbox_2[3] - bbox_2[2])
    assert not jnp.allclose(span_2_x, span_1_x), (
        f"Expected different bbox x-span for different theta_E: {span_2_x} == {span_1_x}"
    )
    assert not jnp.allclose(span_2_y, span_1_y), (
        f"Expected different bbox y-span for different theta_E: {span_2_y} == {span_1_y}"
    )


@pytest.mark.unit
def test_bilinear_interpolation_gradients_flow_through_beta() -> None:
    """Test that build_lens_mapping_matrix is differentiable w.r.t. beta coordinates."""
    import jax
    from TinyLensGpu.utils.lensing.mapping import build_lens_mapping_matrix, build_source_grid

    source_x_axis, source_y_axis, _, _ = build_source_grid(5, -1.0, 1.0, -1.0, 1.0)

    def loss_fn(beta_x, beta_y):
        mapping_matrix = build_lens_mapping_matrix(beta_x, beta_y, source_x_axis, source_y_axis)
        return jnp.sum(mapping_matrix ** 2)

    beta_x = jnp.array([0.1, -0.3, 0.5])
    beta_y = jnp.array([0.2, 0.4, -0.1])

    grad_fn = jax.grad(loss_fn, argnums=(0, 1))
    grad_x, grad_y = grad_fn(beta_x, beta_y)

    assert jnp.all(jnp.isfinite(grad_x))
    assert jnp.all(jnp.isfinite(grad_y))
    # All beta points are in-bounds and should produce non-zero gradients
    assert jnp.all(grad_x != 0.0), "all in-bounds beta points should contribute x-gradients"
    assert jnp.all(grad_y != 0.0), "all in-bounds beta points should contribute y-gradients"


@pytest.mark.unit
def test_infer_source_bbox_asymmetric_offset_betas() -> None:
    """Test bounding-box inference with betas fully offset from the origin."""
    import jax
    from TinyLensGpu.utils.lensing.mapping import infer_source_bbox

    # Betas entirely in the first quadrant, no symmetry around origin
    beta_x = jnp.asarray([0.5, 0.8, 1.2, 1.5])
    beta_y = jnp.asarray([0.3, 0.6, 0.9, 1.1])

    xmin, xmax, ymin, ymax = infer_source_bbox(
        beta_x, beta_y, padding=0.05, outlier_frac=0.0
    )

    # Square bbox: x-span determines both axes
    span_x = 1.5 - 0.5  # = 1.0 (longer span)
    expected_half = 0.5 * span_x * (1.0 + 2.0 * 0.05)  # padded half-span
    x_center = 1.0
    y_center = 0.7
    assert jnp.allclose(xmin, x_center - expected_half)
    assert jnp.allclose(xmax, x_center + expected_half)
    assert jnp.allclose(ymin, y_center - expected_half)
    assert jnp.allclose(ymax, y_center + expected_half)
    # Bbox should be fully offset — min values should be far from origin
    assert xmin > 0.0
    assert ymin > 0.0

    # Single-point source: should produce a valid (non-degenerate) bbox
    single = jnp.asarray([0.7])
    xmin_s, xmax_s, ymin_s, ymax_s = infer_source_bbox(
        single, single, padding=0.05, outlier_frac=0.0
    )
    assert xmax_s > xmin_s
    assert ymax_s > ymin_s


@pytest.mark.unit
def test_infer_source_bbox_custom_padding() -> None:
    """Test infer_source_bbox respects non-default padding values."""
    from TinyLensGpu.utils.lensing.mapping import infer_source_bbox

    beta_x = jnp.asarray([-1.0, 1.0])
    beta_y = jnp.asarray([-1.0, 1.0])

    # 5% padding (explicit)
    xmin_5, xmax_5, ymin_5, ymax_5 = infer_source_bbox(
        beta_x, beta_y, padding=0.05, outlier_frac=0.0
    )
    assert jnp.allclose(xmin_5, -1.0 - 0.05 * 2.0)
    assert jnp.allclose(xmax_5, 1.0 + 0.05 * 2.0)

    # 20% padding
    xmin_20, xmax_20, ymin_20, ymax_20 = infer_source_bbox(
        beta_x, beta_y, padding=0.20, outlier_frac=0.0
    )
    assert jnp.allclose(xmin_20, -1.0 - 0.20 * 2.0)
    assert jnp.allclose(xmax_20, 1.0 + 0.20 * 2.0)

    # Zero padding: bbox == data extent
    xmin_0, xmax_0, ymin_0, ymax_0 = infer_source_bbox(
        beta_x, beta_y, padding=0.0, outlier_frac=0.0
    )
    assert jnp.allclose(xmin_0, -1.0)
    assert jnp.allclose(xmax_0, 1.0)

    # Floor still applies for point-like sources with zero padding
    tiny = jnp.asarray([1.0e-10])
    xmin_t, xmax_t, ymin_t, ymax_t = infer_source_bbox(
        tiny, tiny, padding=0.0, outlier_frac=0.0
    )
    assert xmax_t > xmin_t


@pytest.mark.unit
def test_dynamic_bbox_gradients_flow_through_mass_and_bbox() -> None:
    """Inferred dynamic source bboxes always remain differentiable through mass params."""
    import jax

    theta_e = ParamU("theta_E", 0.12, prior_type="uniform",
                     prior_settings=[0.05, 0.20], limits=[0.0, 1.0])
    sie = SIE(theta_E=theta_e, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
    sie.theta_E.to_dynamic()
    for param in [sie.e1, sie.e2, sie.center_x, sie.center_y]:
        param.to_static()

    source = _pixelized_source(log_lambda_value=jnp.log(0.1))
    phys_model = PhysicalModel(lens_mass=[sie], source_light=[source], lens_light=[])
    simulator = PixelizedLensSimulator(phys_model, SimulatorConfig(
        dpix=0.08, npix=10, psf_kernel=_delta_psf(), nsub=1,
    ))

    def loss_fn(theta_e_val):
        sie.theta_E.value = theta_e_val
        design_matrix, _ = simulator.design_matrix()
        return jnp.sum(design_matrix ** 2)

    theta_e_val = jnp.array(0.12)
    grad = jax.grad(loss_fn)(theta_e_val)
    eps = 1e-4
    fd = (loss_fn(theta_e_val + eps) - loss_fn(theta_e_val - eps)) / (2.0 * eps)

    assert jnp.isfinite(grad).all()
    assert grad != 0.0
    np.testing.assert_allclose(float(grad), float(fd), rtol=5e-3, atol=1e-3)


def _normal_equation_evidence(model: PixelizedImageProbModel, source_bbox: tuple) -> float:
    """Evidence of one explicit source grid, solved outside the probability model."""
    design, _ = model.sim_obj.design_matrix(source_bbox=source_bbox)
    regularizer = model._regularization_matrix(source_bbox)
    matrix = np.asarray(design, dtype=np.float64)
    precision = np.asarray(regularizer, dtype=np.float64)
    noise = np.asarray(model.noise_1d, dtype=np.float64)
    data = np.asarray(model.data_1d, dtype=np.float64)
    log_lambda = float(np.asarray(model.source_model.log_lambda_reg.value))
    lam = np.exp(log_lambda)
    weighted = matrix / noise[:, None]
    curvature = weighted.T @ weighted
    n_source = precision.shape[0]
    curvature[:n_source, :n_source] += lam * precision
    rhs = weighted.T @ (data / noise)
    factor = np.linalg.cholesky(curvature)
    linear = cho_solve((factor, True), rhs)
    source = linear[:n_source]
    residual = data - matrix @ linear
    data_term = 0.5 * np.sum((residual / noise) ** 2)
    source_term = 0.5 * float(source @ precision @ source)
    logdet_curvature = 2.0 * np.sum(np.log(np.diag(factor)))
    sign, logdet_reg = np.linalg.slogdet(precision)
    if sign <= 0.0:
        return -1.0e10
    evidence = (
        -data_term
        - lam * source_term
        - 0.5 * logdet_curvature
        + 0.5 * n_source * log_lambda
        + 0.5 * logdet_reg
        - 0.5 * data.size * np.log(2.0 * np.pi)
        - 0.5 * float(np.asarray(model.logdet_C))
    )
    return float(evidence) if np.isfinite(evidence) else -1.0e10


@pytest.mark.unit
def test_fixed_source_bbox_keeps_evidence_and_reconstruction_on_that_grid() -> None:
    """Mass proposals keep the frozen source grid for the solve and the reconstruction."""
    fixed_bbox = (-0.8, 0.8, -0.8, 0.8)
    model = _prob_model(
        image_data=jnp.ones((10, 10)) * 0.05,
        fixed_source_bbox=fixed_bbox,
    )
    inferred = _prob_model(image_data=jnp.ones((10, 10)) * 0.05).infer_source_bbox()
    assert not np.allclose(inferred, fixed_bbox, atol=1e-3)

    for theta_e in (0.12, 0.45):
        model.phys_model.lens_mass[0].theta_E.value = theta_e
        image, source = model.forward_model(return_source=True)
        fixed_design, _ = model.sim_obj.design_matrix(source_bbox=fixed_bbox)
        inferred_design, inferred_now = model.sim_obj.design_matrix()
        active = np.asarray(image)[np.asarray(model.unmask)]
        fixed_image = np.asarray(fixed_design @ source)
        inferred_image = np.asarray(inferred_design @ source)
        np.testing.assert_allclose(active, fixed_image, rtol=1e-5, atol=1e-5)
        assert not np.allclose(inferred_now, fixed_bbox, atol=1e-3)
        assert not np.allclose(active, inferred_image, rtol=1e-4, atol=1e-4)
        fixed_evidence = _normal_equation_evidence(model, fixed_bbox)
        inferred_evidence = _normal_equation_evidence(model, tuple(inferred_now))
        np.testing.assert_allclose(float(model()), fixed_evidence, rtol=1e-5, atol=1e-5)
        assert abs(float(model()) - inferred_evidence) > 1.0e-2


@pytest.mark.unit
def test_fixed_source_bbox_outside_the_rays_reconstructs_nothing() -> None:
    """Rays that miss a frozen source grid contribute no source light."""
    bbox = (5.0, 5.4, 5.0, 5.4)
    model = _prob_model(
        image_data=jnp.ones((10, 10)) * 0.05,
        fixed_source_bbox=bbox,
    )
    design, _ = model.sim_obj.design_matrix(source_bbox=bbox)
    assert np.all(np.asarray(design) == 0.0)
    image, source = model.forward_model(return_source=True)
    assert np.all(np.asarray(image) == 0.0)
    assert np.all(np.asarray(source) == 0.0)


@pytest.mark.unit
def test_fixed_source_bbox_replaces_nonfinite_evidence_with_penalty() -> None:
    """A non-finite fixed-grid evidence stays the existing penalty value."""
    image = jnp.ones((10, 10)) * 0.05
    image = image.at[4, 4].set(jnp.nan)
    model = _prob_model(image_data=image, fixed_source_bbox=(-0.8, 0.8, -0.8, 0.8))
    assert float(model()) == -1.0e10


@pytest.mark.unit
def test_fixed_source_bbox_requires_template_for_adaptive_regularization() -> None:
    """A fixed grid still needs an S0 template when adaptation is enabled."""
    rho = ParamU(
        "adaptive_reg_rho",
        0.4,
        prior_type="uniform",
        prior_settings=[0.0, 1.0],
        limits=[0.0, 2.0],
    )
    source = PixelizedSourceModel(
        n=5, log_lambda_reg=0.0, adaptive_reg_rho=rho,
        regularization_type="second-order", regularization_geometry="pixel",
        adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    with pytest.raises(ValueError, match="adapt_image"):
        _prob_model(source=source, fixed_source_bbox=(-0.5, 0.5, -0.5, 0.5))


@pytest.mark.unit
def test_fixed_source_bbox_keeps_position_penalty() -> None:
    """A position constraint still lowers fixed-grid evidence for a shifted lens."""
    theta_e = ParamU("theta_E", 0.12, prior_type="uniform", prior_settings=[0.05, 0.20], limits=[0.0, 1.0])
    sie = SIE(theta_E=theta_e, e1=0.0, e2=0.0, center_x=0.5, center_y=0.0)
    sie.theta_E.to_dynamic()
    for param in [sie.e1, sie.e2, sie.center_x, sie.center_y]:
        param.to_static()
    phys_model = PhysicalModel(
        lens_mass=[sie],
        source_light=[_pixelized_source()],
        lens_light=[],
    )
    data = jnp.ones((10, 10)) * 0.05
    noise = jnp.ones((10, 10)) * 0.1
    shared = dict(
        image_data=data,
        noise_map=noise,
        psf_kernel=_delta_psf(),
        dpix=0.08,
        phys_model=phys_model,
        fixed_source_bbox=(-0.8, 0.8, -0.8, 0.8),
    )
    without = PixelizedImageProbModel(**shared)
    with_penalty = PixelizedImageProbModel(
        **shared,
        position_likelihood={
            "positions": [(0.0, 0.0), (0.1, 0.1)],
            "threshold_arcsec": 0.01,
            "min_log_like": -1.0e4,
        },
    )
    assert float(with_penalty()) < float(without())


@pytest.mark.unit
def test_dense_infer_source_bbox_reports_fixed_or_seed_ray_grid() -> None:
    """The helper reports the grid a second dense model should freeze."""
    free = _prob_model(image_data=jnp.ones((10, 10)) * 0.05)
    beta_x, beta_y = free.phys_model.deflection(
        x=free.sim_obj.image_x_seed,
        y=free.sim_obj.image_y_seed,
    )
    expected = infer_square_source_bbox(beta_x, beta_y, padding=0.0, outlier_frac=0.0)
    np.testing.assert_allclose(
        free.infer_source_bbox(),
        [float(np.asarray(value)) for value in expected],
        atol=1e-6,
    )

    near_square = (0.0, 1.0, 0.0, 1.0 + 5.0e-7)
    frozen = _prob_model(
        image_data=jnp.ones((10, 10)) * 0.05,
        fixed_source_bbox=near_square,
    )
    np.testing.assert_allclose(frozen.infer_source_bbox(), near_square, atol=1e-6)
    frozen.phys_model.lens_mass[0].theta_E.value = 0.5
    np.testing.assert_allclose(frozen.infer_source_bbox(), near_square, atol=1e-6)
    moved = free.infer_source_bbox()
    free.phys_model.lens_mass[0].theta_E.value = 0.5
    assert not np.allclose(moved, free.infer_source_bbox(), atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fixed_source_bbox", "message"),
    [
        ((-1.0, 1.0, -0.5, 0.5), "fixed_source_bbox must be square"),
        ((0.0, 1.0, 0.0, 1.0 + 2.0e-6), "fixed_source_bbox must be square"),
        ((-0.3, -0.3, -0.3, 0.3), "xmin < xmax and ymin < ymax"),
        ((0.3, -0.3, -0.3, 0.3), "xmin < xmax and ymin < ymax"),
        ((-0.3, 0.3, float("nan"), 0.3), "fixed_source_bbox values must be finite"),
        ((-0.3, 0.3, -0.3, float("inf")), "fixed_source_bbox values must be finite"),
        ((0.0, 1.0, 0.0), "fixed_source_bbox must be a 4-tuple"),
    ],
)
def test_dense_model_rejects_invalid_fixed_source_bbox(fixed_source_bbox, message) -> None:
    """A fixed pixelized source grid must be a finite square before any solve."""
    with pytest.raises(ValueError, match=message):
        _prob_model(fixed_source_bbox=fixed_source_bbox)


_FIXED_BBOX = (-0.8, 0.8, -0.8, 0.8)
_REFERENCE_ARC = jnp.abs(jnp.linspace(-1.0, 1.0, 100)).reshape(10, 10)


def _static_sie(theta_e: float = 0.12) -> SIE:
    """Build an SIE whose mass parameters are all static."""
    sie = SIE(theta_E=theta_e, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    for param in (sie.theta_E, sie.e1, sie.e2, sie.center_x, sie.center_y):
        param.to_static()
    return sie


def _regularized_source(
    reg_type: str = "second-order",
    *,
    log_lambda: float = 0.0,
    adaptive_reg_rho=0.0,
) -> PixelizedSourceModel:
    """Build a pixelized source with a dynamic regularization strength."""
    log_lambda_reg = ParamU(
        "log_lambda_reg",
        log_lambda,
        prior_type="uniform",
        prior_settings=[jnp.log(1.0e-3), jnp.log(1.0e3)],
        limits=[jnp.log(1.0e-6), jnp.log(1.0e6)],
    )
    log_lambda_reg.to_dynamic()
    return PixelizedSourceModel(
        n=5,
        log_lambda_reg=log_lambda_reg,
        regularization_type=reg_type,
        adaptive_reg_rho=adaptive_reg_rho,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )


def _unit_lens_light(*, sigma_dynamic: bool = False) -> GaussianEllipse:
    """Build a unit-amplitude Gaussian lens-light basis."""
    light = GaussianEllipse(
        flux=1.0, sigma=0.2, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    )
    for param in (light.flux, light.sigma, light.e1, light.e2, light.center_x, light.center_y):
        param.to_static()
    if sigma_dynamic:
        light.sigma.to_dynamic()
    return light


def _dense_model(
    *,
    reg_type: str = "second-order",
    fixed_source_bbox=_FIXED_BBOX,
    dynamic_mass: bool = True,
    lens_mass=None,
    lens_light=None,
    source: PixelizedSourceModel | None = None,
    solver_type: str = "cholesky",
    nsub: int = 1,
    mask=None,
    psf_kernel=None,
    image_data=None,
    position_likelihood=None,
    log_lambda: float = 0.0,
    adapt_image=None,
) -> PixelizedImageProbModel:
    """Build a small dense evidence model for cache tests."""
    data = jnp.ones((10, 10)) * 0.05 if image_data is None else image_data
    if lens_mass is None:
        lens_mass = [_dynamic_sie()] if dynamic_mass else [_static_sie()]
    if source is None:
        source = _regularized_source(
            reg_type,
            log_lambda=log_lambda,
        )
    phys_model = PhysicalModel(
        lens_mass=list(lens_mass),
        source_light=[source],
        lens_light=list(lens_light or []),
    )
    return PixelizedImageProbModel(
        image_data=data,
        noise_map=jnp.ones((10, 10)) * 0.1,
        psf_kernel=_delta_psf() if psf_kernel is None else psf_kernel,
        dpix=0.08,
        phys_model=phys_model,
        mask=mask,
        nsub=nsub,
        solver_type=solver_type,
        position_likelihood=position_likelihood,
        fixed_source_bbox=fixed_source_bbox,
        adapt_image=adapt_image,
    )


def _refuse_reconstruction(*_args, **_kwargs):
    raise AssertionError("fixed-grid construction was repeated")


def _clear_dense_cache(model: PixelizedImageProbModel) -> None:
    """Drop the prepared regularization and design terms on a reference model."""
    model._prepared = model._prepared._replace(regularization=None, design=None)


def _assert_cache_agreement(cached: PixelizedImageProbModel, cleared: PixelizedImageProbModel) -> None:
    """Cached and cache-cleared evidence, image, and source agree for both solvers."""
    _clear_dense_cache(cleared)
    for solver in ("cholesky", "nnls"):
        cached.solver_type = solver
        cleared.solver_type = solver
        np.testing.assert_allclose(float(cached()), float(cleared()), rtol=1e-6, atol=1e-6)
        cached_image, cached_source = cached.forward_model(return_source=True)
        cleared_image, cleared_source = cleared.forward_model(return_source=True)
        np.testing.assert_allclose(cached_image, cleared_image, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(cached_source, cleared_source, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_fixed_grid_reuses_finite_difference_regularization(monkeypatch, reg_type) -> None:
    """A fixed grid keeps the finite-difference matrix and its evidence determinant."""
    model = _dense_model(reg_type=reg_type)
    _assert_cache_agreement(model, _dense_model(reg_type=reg_type))
    stored_matrix = model._regularization_matrix(model.infer_source_bbox())
    evidence = float(model())
    image, source = model.forward_model(return_source=True)

    monkeypatch.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    np.testing.assert_allclose(float(model()), evidence, rtol=1e-6, atol=1e-6)
    cached_image, cached_source = model.forward_model(return_source=True)
    np.testing.assert_allclose(cached_image, image, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cached_source, source, rtol=1e-6, atol=1e-6)
    hit_matrix = model._regularization_matrix(model._fixed_source_bbox)
    assert hit_matrix is stored_matrix

    calls = []

    def _count_other_bbox(**kwargs):
        calls.append(kwargs)
        builder = FiniteDifferenceRegularization(5, reg_type, adaptive_reg_weighting_scheme="node")
        return builder.matrix(**kwargs)

    monkeypatch.setattr(model.reg_builder, "matrix", _count_other_bbox)
    other_bbox = (0.0, 1.2, 0.0, 1.2)
    other_matrix = model._regularization_matrix(other_bbox)
    assert len(calls) == 1
    assert other_matrix is not stored_matrix

    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    restored = model._regularization_matrix(model.infer_source_bbox())
    assert restored is stored_matrix
    np.testing.assert_allclose(float(model()), evidence, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
def test_fixed_grid_regularization_strength_still_changes_the_source(solver) -> None:
    """Regularization strength stays outside the cached finite-difference matrix."""
    cached = _dense_model(solver_type=solver, log_lambda=float(jnp.log(0.1)))
    cleared = _dense_model(solver_type=solver, log_lambda=float(jnp.log(0.1)))
    _clear_dense_cache(cleared)
    weak_evidence = float(cached())
    weak_source = np.asarray(cached.forward_model(return_source=True)[1])
    np.testing.assert_allclose(weak_evidence, float(cleared()), rtol=1e-6, atol=1e-6)

    for model in (cached, cleared):
        model.source_model.log_lambda_reg.value = float(jnp.log(10.0))
    strong_evidence = float(cached())
    strong_source = np.asarray(cached.forward_model(return_source=True)[1])
    np.testing.assert_allclose(strong_evidence, float(cleared()), rtol=1e-6, atol=1e-6)
    cached_image, cached_source = cached.forward_model(return_source=True)
    cleared_image, cleared_source = cleared.forward_model(return_source=True)
    np.testing.assert_allclose(cached_image, cleared_image, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cached_source, cleared_source, rtol=1e-6, atol=1e-6)
    assert abs(strong_evidence - weak_evidence) > 1.0e-3
    assert not np.allclose(weak_source, strong_source, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
def test_dynamic_mass_reuses_regularization_and_rebuilds_the_design(monkeypatch) -> None:
    """Sampling lens mass keeps the fixed-grid regularizer and retraces the mapping."""
    model = _dense_model(dynamic_mass=True)
    calls = []
    design_matrix = model.sim_obj.design_matrix

    def _count_design(*args, **kwargs):
        calls.append(kwargs.get("source_bbox"))
        return design_matrix(*args, **kwargs)

    monkeypatch.setattr(model.sim_obj, "design_matrix", _count_design)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    monkeypatch.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)
    assert np.isfinite(float(model()))
    image, source = model.forward_model(return_source=True)
    assert jnp.all(jnp.isfinite(image))
    assert source.shape == (25,)
    assert len(calls) == 2
    for bbox in calls:
        np.testing.assert_allclose(bbox, _FIXED_BBOX, atol=1e-6)


@pytest.mark.unit
def test_unfixed_model_still_builds_regularization_and_design(monkeypatch) -> None:
    """Omitting the fixed bbox leaves both constructions on the evaluation path."""
    model = _dense_model(fixed_source_bbox=None)
    calls = {"design": 0, "regularization": 0}
    design_matrix = model.sim_obj.design_matrix
    regularize = model.reg_builder.matrix

    def _count_design(*args, **kwargs):
        calls["design"] += 1
        return design_matrix(*args, **kwargs)

    def _count_regularization(*args, **kwargs):
        calls["regularization"] += 1
        return regularize(*args, **kwargs)

    monkeypatch.setattr(model.sim_obj, "design_matrix", _count_design)
    monkeypatch.setattr(model.reg_builder, "matrix", _count_regularization)
    assert np.isfinite(float(model()))
    assert calls == {"design": 1, "regularization": 1}


@pytest.mark.unit
def test_fixed_mapping_reuses_the_joint_design_matrix(monkeypatch) -> None:
    """Fixed mass and lens light keep the design matrix out of later evaluations."""
    joint = dict(dynamic_mass=False, lens_light=[_unit_lens_light()])
    model = _dense_model(**joint)
    cleared = _dense_model(**joint)
    _assert_cache_agreement(model, cleared)

    monkeypatch.setattr(model.sim_obj, "design_matrix", _refuse_reconstruction)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    assert np.isfinite(float(model()))
    image, source = model.forward_model(return_source=True)
    assert image.shape == (10, 10)
    assert source.shape == (25,)

    empty = _dense_model(lens_mass=[], lens_light=[])
    monkeypatch.setattr(empty.sim_obj, "design_matrix", _refuse_reconstruction)
    assert np.isfinite(float(empty()))
    assert empty.forward_model().shape == (10, 10)


@pytest.mark.unit
def test_subpixel_joint_design_matches_a_cleared_cache() -> None:
    """A cached sub-pixel design matrix matches the matrix rebuilt for the solver."""
    mask = jnp.zeros((10, 10), dtype=bool).at[0, :].set(True)
    kwargs = dict(
        dynamic_mass=False,
        lens_light=[_unit_lens_light()],
        nsub=2,
        mask=mask,
        psf_kernel=_blur_psf(),
        log_lambda=5.0,
    )
    _assert_cache_agreement(_dense_model(**kwargs), _dense_model(**kwargs))


@pytest.mark.unit
def test_cached_design_refits_regularization_under_vmap(monkeypatch) -> None:
    """Two compiled proposals share the design matrix and not the regularization strength."""
    model = _dense_model(dynamic_mass=False, lens_light=[_unit_lens_light()])
    monkeypatch.setattr(model.sim_obj, "design_matrix", _refuse_reconstruction)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    base = jnp.asarray(model.get_values("flat"))
    proposals = jnp.stack([base.at[0].set(jnp.log(0.05)), base.at[0].set(jnp.log(30.0))])

    @jax.jit
    def one_source(theta):
        return model.forward_model(theta, return_source=True)[1]

    @jax.jit
    def one_evidence(theta):
        return model(theta)

    sources = jax.jit(jax.vmap(one_source))(proposals)
    evidences = jax.jit(jax.vmap(one_evidence))(proposals)
    assert not np.allclose(sources[0], sources[1], rtol=1e-6, atol=1e-6)
    assert abs(float(evidences[0]) - float(evidences[1])) > 1.0e-3


@pytest.mark.unit
@pytest.mark.parametrize("vary", ["mass", "lens_light", "mass_pointer", "childless_pointer"])
def test_dynamic_mapping_skips_the_design_cache(monkeypatch, vary) -> None:
    """A dynamic mass or lens-light basis leaves the design triple unstored."""
    lens_light = [_unit_lens_light(sigma_dynamic=(vary == "lens_light"))]
    if vary == "mass":
        lens_mass = [_dynamic_sie()]
    elif vary == "lens_light":
        lens_mass = [_static_sie()]
    else:
        sie = _static_sie()
        if vary == "mass_pointer":
            driver = ParamU(
                "driver", 0.12, prior_type="uniform", prior_settings=[0.05, 0.2], limits=[0.0, 1.0],
            )
            driver.to_dynamic()
            sie.theta_E = ck.Param("theta_E", lambda _: driver.value, link=(driver,))
        else:
            sie.theta_E = ck.Param("theta_E", lambda _: jnp.asarray(0.12))
        lens_mass = [sie]
    model = _dense_model(lens_mass=lens_mass, lens_light=lens_light, dynamic_mass=False)
    assert model._prepared.design is None
    assert model._prepared.regularization is not None
    calls = []
    design_matrix = model.sim_obj.design_matrix

    def _count_design(*args, **kwargs):
        calls.append(kwargs.get("source_bbox"))
        return design_matrix(*args, **kwargs)

    monkeypatch.setattr(model.sim_obj, "design_matrix", _count_design)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    assert np.isfinite(float(model()))
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], _FIXED_BBOX, atol=1e-6)


@pytest.mark.unit
def test_static_mass_caches_design_and_regularization(monkeypatch) -> None:
    """Fixed mass on a fixed grid caches both the design and the regularizer."""
    model = _dense_model(dynamic_mass=False)
    assert model._prepared.design is not None
    assert model._prepared.regularization is not None
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    monkeypatch.setattr(model.sim_obj, "design_matrix", _refuse_reconstruction)
    assert np.isfinite(float(model()))
    image, source = model.forward_model(return_source=True)
    assert image.shape == (10, 10)
    assert source.shape == (25,)


@pytest.mark.unit
def test_simulator_design_matrix_ignores_the_evidence_cache() -> None:
    """The simulator follows the mass and bbox of the call, not the stored design."""
    model = _dense_model(dynamic_mass=False)
    fixed = model._fixed_source_bbox
    original = np.asarray(model.sim_obj.design_matrix(source_bbox=fixed)[0])
    model.phys_model.lens_mass[0].theta_E.value = 0.45
    moved = np.asarray(model.sim_obj.design_matrix(source_bbox=fixed)[0])
    other = np.asarray(model.sim_obj.design_matrix(source_bbox=(0.0, 1.2, 0.0, 1.2))[0])
    assert not np.allclose(original, moved)
    assert not np.allclose(moved, other)
    cached_evidence = float(model())
    model.sim_obj.design_matrix = _refuse_reconstruction
    np.testing.assert_allclose(float(model()), cached_evidence, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
def test_design_cache_keeps_position_and_nonfinite_penalties(monkeypatch) -> None:
    """Position and non-finite penalties stay outside the cached design solve."""
    sie = _static_sie()
    sie.center_x.value = 0.5
    penalty = {
        "positions": [(0.0, 0.0), (0.1, 0.1)],
        "threshold_arcsec": 0.01,
        "min_log_like": -1.0e4,
    }
    plain = _dense_model(lens_mass=[_static_sie()], dynamic_mass=False)
    shifted = _dense_model(
        lens_mass=[sie], dynamic_mass=False, position_likelihood=penalty,
    )
    assert float(shifted()) < float(plain())

    image = jnp.ones((10, 10)) * 0.05
    image = image.at[4, 4].set(jnp.nan)
    nonfinite = _dense_model(dynamic_mass=False, image_data=image)
    monkeypatch.setattr(shifted.sim_obj, "design_matrix", _refuse_reconstruction)
    monkeypatch.setattr(nonfinite.sim_obj, "design_matrix", _refuse_reconstruction)
    assert float(shifted()) < float(plain())
    assert float(nonfinite()) == -1.0e10


def _dynamic_adaptive_rho(value: float = 0.0) -> ParamU:
    """Build a dynamic adaptive-regularization strength parameter."""
    rho = ParamU(
        "adaptive_reg_rho",
        value,
        prior_type="uniform",
        prior_settings=[0.0, 3.0],
        limits=[0.0, 3.0],
    )
    rho.to_dynamic()
    return rho


def _theta_for(model: PixelizedImageProbModel, **values) -> jnp.ndarray:
    """Build a public flat parameter vector addressed by parameter name."""
    return jnp.asarray([
        values.get(p.name, p.value) for p in model.get_dynamic_params()
    ], dtype=jnp.float32)


@pytest.mark.unit
@pytest.mark.parametrize("reg_type", ["zero-order", "first-order", "second-order"])
def test_fixed_adaptive_rho_caches_weighted_regularization(monkeypatch, reg_type) -> None:
    """Fixed grid caches uniform symmetric Q0_sym while exposing physical D Q0_sym D."""
    def build() -> PixelizedImageProbModel:
        return _dense_model(
            source=_regularized_source(reg_type, adaptive_reg_rho=1.0),
            adapt_image=_REFERENCE_ARC,
            dynamic_mass=False,
        )

    model = build()
    _assert_cache_agreement(model, build())

    _, diagnostics = model.evaluate_with_diagnostics(model.get_values("flat"))
    expected_scale = diagnostics.regularization_scale.ravel()
    expected_q0 = FiniteDifferenceRegularization(5, reg_type, adaptive_reg_weighting_scheme="node").matrix()
    expected_matrix = FiniteDifferenceRegularization(5, reg_type, adaptive_reg_weighting_scheme="node").matrix(
        scale=expected_scale,
    )
    np.testing.assert_allclose(
        np.asarray(model._prepared.regularization[0]),
        np.asarray(expected_q0),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(model._regularization_matrix(_FIXED_BBOX)),
        np.asarray(expected_matrix),
        rtol=1e-6,
        atol=1e-6,
    )

    model.get_values("flat")
    evidence = float(model())
    image, source = model.forward_model(return_source=True)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    monkeypatch.setattr(model.sim_obj, "design_matrix", _refuse_reconstruction)
    monkeypatch.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)
    np.testing.assert_allclose(float(model()), evidence, rtol=1e-6, atol=1e-6)
    cached_image, cached_source = model.forward_model(return_source=True)
    np.testing.assert_allclose(cached_image, image, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cached_source, source, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
def test_dynamic_adaptive_rho_updates_regularization_and_keeps_design_cache(
    monkeypatch, solver,
) -> None:
    """A dynamic rho reuses both cached uniform Q0_sym/logdet and cached design."""
    rho = _dynamic_adaptive_rho(0.0)
    source = _regularized_source("first-order", adaptive_reg_rho=rho)
    model = _dense_model(
        source=source,
        adapt_image=_REFERENCE_ARC,
        dynamic_mass=False,
        solver_type=solver,
    )
    assert model._prepared.regularization is not None
    assert model._prepared.design is not None

    def fixed_reference(rho_value: float, log_lambda: float) -> PixelizedImageProbModel:
        return _dense_model(
            source=_regularized_source(
                "first-order", log_lambda=log_lambda, adaptive_reg_rho=rho_value,
            ),
            adapt_image=_REFERENCE_ARC,
            dynamic_mass=False,
            solver_type=solver,
        )

    pairs = [(0.0, 0.0), (0.0, 0.7), (0.0, 2.0), (0.4, 0.7)]
    references = [fixed_reference(rho_value, lam) for lam, rho_value in pairs]
    uniform = _dense_model(
        source=_regularized_source("first-order", adaptive_reg_rho=0.0),
        dynamic_mass=False,
        solver_type=solver,
    )

    monkeypatch.setattr(model.sim_obj, "design_matrix", _refuse_reconstruction)
    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    monkeypatch.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)

    proposals = jnp.stack([
        _theta_for(model, log_lambda_reg=lam, adaptive_reg_rho=rho_value)
        for lam, rho_value in pairs
    ])
    # Highest matmul precision keeps the batched-vs-eager comparison free of
    # TF32 noise; the models under test are unchanged.
    with jax.default_matmul_precision("highest"):
        evidences = jax.jit(jax.vmap(model))(proposals)
        images, sources = jax.jit(jax.vmap(
            lambda theta: model.forward_model(theta, return_source=True)
        ))(proposals)

    for i, reference in enumerate(references):
        with jax.default_matmul_precision("highest"):
            ref_image, ref_source = reference.forward_model(return_source=True)
            ref_evidence = float(reference())
        np.testing.assert_allclose(
            float(evidences[i]), ref_evidence, rtol=2e-5, atol=2e-5,
        )
        np.testing.assert_allclose(
            np.asarray(images[i]), np.asarray(ref_image), rtol=2e-5, atol=2e-5,
        )
        np.testing.assert_allclose(
            np.asarray(sources[i]), np.asarray(ref_source), rtol=2e-5, atol=2e-5,
        )
        if solver == "cholesky":
            np.testing.assert_allclose(
                float(evidences[i]),
                _normal_equation_evidence(reference, _FIXED_BBOX),
                rtol=2e-5,
                atol=2e-5,
            )

    np.testing.assert_allclose(
        float(evidences[0]), float(uniform()), rtol=2e-5, atol=2e-5,
    )
    with jax.default_matmul_precision("highest"):
        uniform_source = uniform.forward_model(return_source=True)[1]
    np.testing.assert_allclose(
        np.asarray(sources[0]),
        np.asarray(uniform_source),
        rtol=2e-5,
        atol=2e-5,
    )

    assert not np.allclose(sources[0], sources[1], rtol=1e-6, atol=1e-6)
    assert not np.allclose(sources[1], sources[2], rtol=1e-6, atol=1e-6)
    assert abs(float(evidences[1]) - float(evidences[2])) > 1.0e-3


@pytest.mark.unit
def test_pointer_driven_adaptive_rho_skips_the_regularization_cache(monkeypatch) -> None:
    """A pointer-driven dynamic rho still keeps the uniform Q0_sym and design caches."""
    driver = ParamU(
        "adaptive_reg_rho_driver",
        0.0,
        prior_type="uniform",
        prior_settings=[0.0, 3.0],
        limits=[0.0, 3.0],
    )
    driver.to_dynamic()
    source = _regularized_source("first-order")
    del source.adaptive_reg_rho
    source.adaptive_reg_rho = ck.Param(
        "adaptive_reg_rho", lambda _: driver.value, link=(driver,),
    )
    model = _dense_model(
        source=source,
        adapt_image=_REFERENCE_ARC,
        dynamic_mass=False,
    )
    assert model._prepared.regularization is not None
    assert model._prepared.design is not None

    references = [
        _dense_model(
            source=_regularized_source("first-order", adaptive_reg_rho=rho_value),
            adapt_image=_REFERENCE_ARC,
            dynamic_mass=False,
        )
        for rho_value in (0.5, 2.0)
    ]

    monkeypatch.setattr(model.reg_builder, "matrix", _refuse_reconstruction)
    monkeypatch.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)

    proposals = jnp.stack([
        _theta_for(model, log_lambda_reg=0.0, adaptive_reg_rho_driver=value)
        for value in (0.5, 2.0)
    ])
    with jax.default_matmul_precision("highest"):
        evidences = jax.jit(jax.vmap(model))(proposals)
        images, sources = jax.jit(jax.vmap(
            lambda theta: model.forward_model(theta, return_source=True)
        ))(proposals)

    for i, reference in enumerate(references):
        with jax.default_matmul_precision("highest"):
            ref_image, ref_source = reference.forward_model(return_source=True)
            ref_evidence = float(reference())
        np.testing.assert_allclose(
            float(evidences[i]), ref_evidence, rtol=2e-5, atol=2e-5,
        )
        np.testing.assert_allclose(
            np.asarray(images[i]), np.asarray(ref_image), rtol=2e-5, atol=2e-5,
        )
        np.testing.assert_allclose(
            np.asarray(sources[i]), np.asarray(ref_source), rtol=2e-5, atol=2e-5,
        )

    assert not np.allclose(sources[0], sources[1], rtol=1e-6, atol=1e-6)
    assert abs(float(evidences[0]) - float(evidences[1])) > 1.0e-3


@pytest.mark.unit
def test_dense_fixed_grid_adaptive_rho_gradient_matches_finite_difference() -> None:
    """The dense evidence derivative in the rho coordinate matches central differences."""
    rho = _dynamic_adaptive_rho(1.0)
    source = _regularized_source("first-order", adaptive_reg_rho=rho)
    model = _dense_model(
        source=source,
        adapt_image=_REFERENCE_ARC,
        dynamic_mass=False,
        solver_type="cholesky",
    )
    theta = jnp.asarray(model.get_values("flat"))
    names = [p.name for p in model.get_dynamic_params()]
    index = names.index("adaptive_reg_rho")

    # Highest matmul precision keeps the f32 evidence finite difference above
    # the TF32 rounding floor; the model under test is unchanged.
    with jax.default_matmul_precision("highest"):
        gradient = jax.jit(jax.grad(lambda t: model(t)))(theta)
        delta = 1.0e-3
        step = jnp.zeros_like(theta).at[index].set(delta)
        central = (model(theta + step) - model(theta - step)) / (2.0 * delta)

    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_allclose(
        float(gradient[index]), float(central), rtol=0.05, atol=0.03,
    )


@pytest.mark.unit
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
@pytest.mark.parametrize("joint", [False, True])
def test_dense_zspace_congruence_envelopes_and_diagnostics(envelope, solver, joint) -> None:
    """Dense z-space matches physical-s equations, FNNLS, and envelope diagnostics."""
    source = PixelizedSourceModel(
        n=5,
        log_lambda_reg=ParamU("log_lambda_reg", 0.2),
        regularization_type="first-order",
        adaptive_reg_rho=3.0,
        adaptive_reg_envelope=envelope,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    source.log_lambda_reg.to_dynamic()
    lens_light = [_unit_lens_light()] if joint else []
    model = _dense_model(
        source=source,
        lens_light=lens_light,
        adapt_image=_REFERENCE_ARC,
        dynamic_mass=False,
        solver_type=solver,
    )
    theta = jnp.asarray(model.get_values("flat"))
    with jax.default_matmul_precision("highest"):
        result, diag = model.evaluate_with_diagnostics(
            theta, include_effective_dof=True, include_components=True,
        )
    assert diag.valid and diag.evidence_valid
    assert diag.adaptive_reg_envelope == envelope
    d = np.asarray(diag.regularization_scale).ravel()
    assert np.all(d >= 1.0 - 1e-6) and np.all(d <= np.exp(1.5) + 1e-5)

    # Check exact physical normal equations parity: (G + diag(lam*R, eps*I)) [s;a] == rhs
    design = np.asarray(model._prepared.design[0])
    R_phys = np.asarray(model._regularization_matrix(_FIXED_BBOX))
    lam = float(np.exp(0.2))
    G_s = (design / np.asarray(model.noise_1d)[:, None]).T @ (design / np.asarray(model.noise_1d)[:, None])
    b_s = (design / np.asarray(model.noise_1d)[:, None]).T @ (np.asarray(model.data_1d) / np.asarray(model.noise_1d))
    n_s = int(model.sim_obj.n_source_pixels)
    H_s = G_s.copy()
    H_s[:n_s, :n_s] += lam * R_phys
    if joint:
        n_l = int(model.n_lens_light)
        H_s[n_s:, n_s:] += model.eps_reg * np.eye(n_l)
        vec = np.r_[np.asarray(result.source_pixels), np.asarray(result.lens_amplitudes)]
    else:
        vec = np.asarray(result.source_pixels)
    if solver == "cholesky":
        vec_ref = np.linalg.solve(H_s, b_s)
        np.testing.assert_allclose(vec, vec_ref, rtol=5e-4, atol=5e-4)
        if not joint:
            np.testing.assert_allclose(
                float(result.log_evidence),
                _normal_equation_evidence(model, _FIXED_BBOX),
                rtol=2e-5,
                atol=2e-5,
            )
        else:
            resid = (np.asarray(model.data_1d) - design @ vec_ref) / np.asarray(model.noise_1d)
            chi2_ref = float(np.sum(resid ** 2))
            s_ref = vec_ref[:n_s]
            a_ref = vec_ref[n_s:]
            log_prior_ref = (
                n_s * np.log(lam) + np.linalg.slogdet(R_phys)[1] + n_l * np.log(model.eps_reg)
            )
            logz_joint_ref = -0.5 * (
                chi2_ref
                + lam * float(s_ref @ R_phys @ s_ref)
                + model.eps_reg * float(np.sum(a_ref ** 2))
                + float(np.linalg.slogdet(H_s)[1])
                - log_prior_ref
                + float(np.sum(np.log(np.asarray(model.noise_1d) ** 2)))
                + model.data_1d.size * np.log(2.0 * np.pi)
            )
            np.testing.assert_allclose(
                float(result.log_evidence), logz_joint_ref, rtol=5e-5, atol=5e-5,
            )
        # Effective DOF invariant between z-space and s-space
        inv_H = np.linalg.inv(H_s)
        R_full = np.zeros_like(H_s)
        R_full[:n_s, :n_s] = R_phys
        eff_s = float(np.trace(inv_H @ (H_s - lam * R_full)))
        np.testing.assert_allclose(diag.effective_parameters, eff_s, rtol=1e-4, atol=1e-4)
    else:
        assert np.all(vec >= -1e-7)
        grad = H_s @ vec - b_s
        # KKT conditions in float32 (scaled by z-space equilibration)
        assert np.min(grad) >= -1e-3
        np.testing.assert_allclose(vec * grad, 0.0, atol=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
@pytest.mark.parametrize("joint", [False, True])
def test_dense_evaluate_matches_call_and_forward_outputs(solver, joint) -> None:
    """Dense evaluate shares one solve and matches __call__/forward_model."""
    rho = _dynamic_adaptive_rho(0.0)
    lens_light = [_unit_lens_light()] if joint else []
    model = _dense_model(
        source=_regularized_source("first-order", adaptive_reg_rho=rho),
        lens_light=lens_light,
        adapt_image=_REFERENCE_ARC,
        dynamic_mass=False,
        solver_type=solver,
    )
    pairs = [(0.0, 0.0), (0.0, 0.7), (0.4, 2.0)]
    proposals = jnp.stack([
        _theta_for(model, log_lambda_reg=lam, adaptive_reg_rho=rho_value)
        for lam, rho_value in pairs
    ])
    # Highest matmul precision avoids TF32 noise in batched-vs-single checks.
    with jax.default_matmul_precision("highest"):
        results = jax.jit(jax.vmap(model.evaluate))(proposals)
    if results.solver_info is not None:
        assert joint and solver == 'nnls'
        np.testing.assert_array_equal(results.solver_info.converged, [True] * len(pairs))
    else:
        assert not model._joint_requested
    assert results.source_bbox is not None and results.source_bbox[0].shape == (3,)
    for i, (lam, rho_value) in enumerate(pairs):
        theta = _theta_for(model, log_lambda_reg=lam, adaptive_reg_rho=rho_value)
        with jax.default_matmul_precision("highest"):
            expected_evidence = model(theta)
            if joint:
                image_ref, source_ref, lens_ref = model.forward_model(
                    theta, return_source=True, return_components=True,
                )
            else:
                image_ref, source_ref = model.forward_model(
                    theta, return_source=True,
                )
                lens_ref = None
        np.testing.assert_allclose(
            float(results.log_evidence[i]), float(expected_evidence),
            rtol=2e-5, atol=2e-5,
        )
        np.testing.assert_allclose(
            np.asarray(results.model_image[i]), np.asarray(image_ref),
            rtol=2e-5, atol=2e-5,
        )
        np.testing.assert_allclose(
            np.asarray(results.source_pixels[i]), np.asarray(source_ref),
            rtol=2e-5, atol=2e-5,
        )
        if joint:
            np.testing.assert_allclose(
                np.asarray(results.lens_amplitudes[i]), np.asarray(lens_ref),
                rtol=2e-5, atol=2e-5,
            )
        else:
            assert results.lens_amplitudes is None
    assert not np.allclose(
        np.asarray(results.source_pixels[0]),
        np.asarray(results.source_pixels[1]),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.unit
def test_dense_evaluate_applies_position_penalty_once() -> None:
    """evaluate() includes the position penalty exactly once."""
    model = _dense_model(
        source=_regularized_source("zero-order"),
        dynamic_mass=False,
        position_likelihood=dict(
            positions=[[0.2, 0.0], [-0.2, 0.0]],
            threshold_arcsec=0.01,
            min_log_like=-20.0,
        ),
    )
    assert model._has_pos_penalty
    theta = jnp.asarray(model.get_values("flat"))
    with ck.ActiveContext(model):
        model.fill_params(theta)
        penalty = float(model._position_likelihood_penalty_jax())
    assert penalty < 0.0
    with jax.default_matmul_precision("highest"):
        evidence = float(model.evaluate(theta).log_evidence)
    expected = (
        _normal_equation_evidence(model, _FIXED_BBOX) + penalty
    )
    np.testing.assert_allclose(evidence, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
def test_dense_forward_model_skips_determinant_evaluation(monkeypatch, solver) -> None:
    """Reconstruction-only path never evaluates determinants or re-solves."""
    model = _dense_model(
        source=_regularized_source("first-order"),
        dynamic_mass=False,
        solver_type=solver,
        fixed_source_bbox=None,
    )
    theta = jnp.asarray(model.get_values("flat"))
    image_ref, source_ref = model.forward_model(theta, return_source=True)

    def refuse(*args, **kwargs):
        raise AssertionError("forward_model evaluated a determinant")

    monkeypatch.setattr(model, "_evidence_logdet", refuse)
    monkeypatch.setattr(dense_image_model.jnp.linalg, "slogdet", refuse)
    solve = model._solve_source
    calls = []

    def counted_solve(*args, **kwargs):
        calls.append(None)
        return solve(*args, **kwargs)

    monkeypatch.setattr(model, "_solve_source", counted_solve)
    image, source = model.forward_model(theta, return_source=True)
    assert len(calls) == 1
    np.testing.assert_allclose(np.asarray(image), np.asarray(image_ref))
    np.testing.assert_allclose(np.asarray(source), np.asarray(source_ref))


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
def test_dense_evaluate_keeps_nonfinite_solve_penalty(monkeypatch, solver) -> None:
    """A nonfinite solve maps evidence to -1e10 without fabricating diagnostics."""
    model = _dense_model(
        source=_regularized_source("first-order"),
        dynamic_mass=False,
        solver_type=solver,
        fixed_source_bbox=None,
    )
    # Both the scalar profiled path and reconstruction consume this system.
    assemble = model._normal_system

    def bad_system(*args, **kwargs):
        h, b, w = assemble(*args, **kwargs)
        return h, jnp.full_like(b, jnp.nan), w

    monkeypatch.setattr(model, "_normal_system", bad_system)
    theta = jnp.asarray(model.get_values("flat"))
    result = model.evaluate(theta)
    assert float(result.log_evidence) == -1.0e10
    assert float(model(theta)) == -1.0e10
    assert result.solver_info is None
    assert not bool(jnp.all(jnp.isfinite(result.source_pixels)))
    assert not bool(jnp.all(jnp.isfinite(result.model_image)))


def _assert_result_matches_evaluate(model, theta, result) -> None:
    """The diagnostic entry point returns the same result as evaluate()."""
    reference = model.evaluate(theta)
    np.testing.assert_allclose(
        float(result.log_evidence), float(reference.log_evidence), rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        np.asarray(result.model_image), np.asarray(reference.model_image), rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        np.asarray(result.source_pixels), np.asarray(reference.source_pixels), rtol=2e-5, atol=2e-5
    )
    if reference.lens_amplitudes is None:
        assert result.lens_amplitudes is None
    else:
        np.testing.assert_allclose(
            np.asarray(result.lens_amplitudes), np.asarray(reference.lens_amplitudes),
            rtol=2e-5, atol=2e-5,
        )
    for got, expected in zip(result.source_bbox, reference.source_bbox):
        np.testing.assert_allclose(float(got), float(expected), rtol=1e-6, atol=1e-6)
    assert (result.solver_info is None) == (reference.solver_info is None)
    if reference.solver_info is not None:
        np.testing.assert_allclose(result.solver_info, reference.solver_info)


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("fixed_bbox", [True, False])
def test_diagnostics_match_evaluate_and_report_unrequested_none(solver, joint, fixed_bbox) -> None:
    """evaluate_with_diagnostics pairs the evaluate result with basic diagnostics."""
    from TinyLensGpu.ObservationModel import InversionDiagnostics

    lens_light = [_unit_lens_light()] if joint else []
    model = _dense_model(
        source=_regularized_source("first-order"),
        lens_light=lens_light,
        dynamic_mass=False,
        solver_type=solver,
        fixed_source_bbox=_FIXED_BBOX if fixed_bbox else None,
    )
    theta = jnp.asarray(model.get_values("flat"))
    with jax.default_matmul_precision("highest"):
        result, diagnostics = model.evaluate_with_diagnostics(theta)
        _assert_result_matches_evaluate(model, theta, result)

    assert isinstance(diagnostics, InversionDiagnostics)
    assert diagnostics.valid and diagnostics.invalid_reason is None
    if model._joint_requested:
        assert joint and solver == 'nnls' and result.solver_info.converged
    else:
        assert result.solver_info is None
    # Unrequested optional fields stay None
    assert diagnostics.effective_parameters is None
    assert diagnostics.residual_dof is None
    assert diagnostics.reduced_chi2 is None
    assert diagnostics.effective_dof_method is None
    assert diagnostics.effective_dof_reason is None
    assert diagnostics.source_image is None
    assert diagnostics.lens_light_image is None
    assert diagnostics.position is None

    expected_resid = (np.asarray(model.image_data) - np.asarray(result.model_image)) / np.asarray(
        model.noise_map
    )
    np.testing.assert_allclose(
        np.asarray(diagnostics.normalized_residuals), expected_resid, rtol=2e-5, atol=2e-5
    )
    expected_chi2 = float(np.sum(expected_resid[np.asarray(model.unmask)] ** 2))
    np.testing.assert_allclose(diagnostics.chi2, expected_chi2, rtol=2e-5, atol=2e-5)
    n = int(model.source_model.n)
    assert diagnostics.regularization_scale.shape == (n, n)
    np.testing.assert_allclose(np.asarray(diagnostics.regularization_scale), 1.0, rtol=1e-6, atol=1e-6)
    lam = float(np.asarray(jnp.exp(jnp.asarray(model.source_model.log_lambda_reg.value))))
    np.testing.assert_allclose(diagnostics.lambda_reg, lam, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(diagnostics.adaptive_reg_rho, 0.0, atol=1e-7)


@pytest.mark.unit
def test_diagnostics_adaptive_regularization_scale() -> None:
    """Adaptive diagnostics report a nonuniform scale on the source grid."""
    # Adaptive regularization is only supported on a fixed source grid.
    model = _dense_model(
        source=_regularized_source("first-order", adaptive_reg_rho=1.0),
        adapt_image=_REFERENCE_ARC,
        dynamic_mass=False,
    )
    theta = jnp.asarray(model.get_values("flat"))
    result, diagnostics = model.evaluate_with_diagnostics(theta)
    assert diagnostics.valid
    n = int(model.source_model.n)
    scale = np.asarray(diagnostics.regularization_scale)
    assert scale.shape == (n, n)
    assert not np.allclose(scale, 1.0)
    assert np.isfinite(scale).all()
    assert np.ptp(scale) > 0.0


@pytest.mark.unit
def test_diagnostics_include_components_sum_to_model_image() -> None:
    """Requested component images sum to the model on active pixels."""
    model = _dense_model(
        source=_regularized_source("first-order"),
        lens_light=[_unit_lens_light()],
        dynamic_mass=False,
    )
    theta = jnp.asarray(model.get_values("flat"))
    with jax.default_matmul_precision("highest"):
        result, diagnostics = model.evaluate_with_diagnostics(theta, include_components=True)
    active = np.asarray(model.unmask)
    total = np.asarray(diagnostics.source_image) + np.asarray(diagnostics.lens_light_image)
    np.testing.assert_allclose(
        total[active], np.asarray(result.model_image)[active], rtol=2e-5, atol=2e-5
    )
    # Source component matches the public reconstruction helper.
    source_ref, lens_ref, _ = model.reconstruct_component_images(
        result.source_pixels, result.lens_amplitudes
    )
    np.testing.assert_allclose(
        np.asarray(diagnostics.source_image), np.asarray(source_ref), rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        np.asarray(diagnostics.lens_light_image), np.asarray(lens_ref), rtol=2e-5, atol=2e-5
    )


def _dense_effective_dof_reference(model, source_bbox) -> tuple[float, float, float]:
    """Independent NumPy effective-parameter reference at one fixed grid.

    Uses the public simulator design matrix and a fresh regularization
    builder; the physical prior keeps the joint convention where the
    lens-light eps block stays inside the data curvature.
    """
    design, _ = model.sim_obj.design_matrix(source_bbox=source_bbox)
    regularizer = FiniteDifferenceRegularization(
        int(model.source_model.n), model.reg_type
    ).matrix()
    matrix = np.asarray(design, dtype=np.float64)
    precision = np.asarray(regularizer, dtype=np.float64)
    noise = np.asarray(model.noise_1d, dtype=np.float64)
    data = np.asarray(model.data_1d, dtype=np.float64)
    lam = float(np.exp(np.asarray(model.source_model.log_lambda_reg.value)))
    n_source = precision.shape[0]
    n_total = matrix.shape[1]
    weighted = matrix / noise[:, None]
    data_curvature = weighted.T @ weighted
    physical_prior = np.zeros((n_total, n_total))
    physical_prior[:n_source, :n_source] = lam * precision
    physical_prior[n_source:, n_source:] = np.eye(n_total - n_source) * float(model.eps_reg)
    full = data_curvature + physical_prior
    source_only = np.zeros((n_total, n_total))
    source_only[:n_source, :n_source] = precision
    effective = n_total - lam * float(np.trace(np.linalg.solve(full, source_only)))
    dof = data.size - effective
    return effective, dof, lam


@pytest.mark.unit
@pytest.mark.parametrize("solver", ["cholesky", "nnls"])
@pytest.mark.parametrize("joint", [False, True])
def test_diagnostics_effective_dof_matches_independent_reference(solver, joint) -> None:
    """Dense effective-parameter statistics match a NumPy curvature reference."""
    lens_light = [_unit_lens_light()] if joint else []
    model = _dense_model(
        source=_regularized_source("first-order"),
        lens_light=lens_light,
        dynamic_mass=False,
        solver_type=solver,
    )
    theta = jnp.asarray(model.get_values("flat"))
    with jax.default_matmul_precision("highest"):
        result, diagnostics = model.evaluate_with_diagnostics(
            theta, include_effective_dof=True
        )
    assert diagnostics.valid
    assert diagnostics.effective_dof_method == "dense_curvature"
    effective, dof, _ = _dense_effective_dof_reference(model, _FIXED_BBOX)
    # The joint curvature carries the eps=1e-6 lens-light block, so the f32
    # Cholesky factor is much less conditioned than the source-only system.
    rtol = atol = 5e-4 if joint else 2e-5
    np.testing.assert_allclose(
        diagnostics.effective_parameters, effective, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(diagnostics.residual_dof, dof, rtol=rtol, atol=atol)
    expected_reduced = diagnostics.chi2 / dof if dof > 0 else 0.0
    np.testing.assert_allclose(
        diagnostics.reduced_chi2, expected_reduced, rtol=2e-5, atol=2e-5
    )


@pytest.mark.unit
def test_diagnostics_position_likelihood_fields() -> None:
    """Enabled position constraints report penalty and mapped positions."""
    positions = [[0.2, 0.0], [-0.2, 0.0]]
    model = _dense_model(
        source=_regularized_source("zero-order"),
        dynamic_mass=False,
        position_likelihood=dict(
            positions=positions,
            threshold_arcsec=0.01,
            min_log_like=-20.0,
        ),
    )
    theta = jnp.asarray(model.get_values("flat"))
    result, diagnostics = model.evaluate_with_diagnostics(theta)
    assert diagnostics.valid and diagnostics.position is not None
    positions_arr = np.asarray(positions, dtype=np.float32)
    with ck.ActiveContext(model):
        model.fill_params(theta)
        bx, by = model.phys_model.deflection(
            jnp.asarray(positions_arr[:, 0]), jnp.asarray(positions_arr[:, 1])
        )
    dist = np.sqrt(
        (np.asarray(bx)[:, None] - np.asarray(bx)[None, :]) ** 2
        + (np.asarray(by)[:, None] - np.asarray(by)[None, :]) ** 2
    )
    max_sep = float(dist.max())
    penalty = -20.0 * (1.0 - np.exp(-max(0.0, max_sep - 0.01) / 0.01))
    np.testing.assert_allclose(diagnostics.position.penalty, penalty, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        np.asarray(diagnostics.position.image_positions),
        positions_arr,
        rtol=1e-6, atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(diagnostics.position.source_positions),
        np.stack([np.asarray(bx), np.asarray(by)], axis=-1),
        rtol=2e-5, atol=2e-5,
    )
    np.testing.assert_allclose(
        diagnostics.position.max_separation, max_sep, rtol=2e-5, atol=2e-5
    )
    # The penalty is applied to the returned evidence exactly once.
    expected = _normal_equation_evidence(model, _FIXED_BBOX) + penalty
    np.testing.assert_allclose(
        float(result.log_evidence), expected, rtol=2e-5, atol=2e-5
    )


@pytest.mark.unit
def test_diagnostics_uses_one_source_solve(monkeypatch) -> None:
    """One diagnostic request performs exactly one inversion."""
    model = _dense_model(
        source=_regularized_source("first-order"),
        dynamic_mass=False,
    )
    theta = jnp.asarray(model.get_values("flat"))
    solve = model._solve_source
    calls = []

    def counted_solve(*args, **kwargs):
        calls.append(None)
        return solve(*args, **kwargs)

    monkeypatch.setattr(model, "_solve_source", counted_solve)
    result, diagnostics = model.evaluate_with_diagnostics(
        theta, include_effective_dof=True, include_components=True
    )
    assert len(calls) == 1
    assert diagnostics.valid


@pytest.mark.unit
def test_likelihood_paths_do_no_diagnostic_work(monkeypatch) -> None:
    """evaluate/__call__/forward_model never assemble diagnostics."""
    model = _dense_model(
        source=_regularized_source("first-order"),
        dynamic_mass=False,
    )

    def refuse(*args, **kwargs):
        raise AssertionError("likelihood path assembled diagnostics")

    monkeypatch.setattr(dense_image_model, "reconstruction_diagnostics", refuse)
    theta = jnp.asarray(model.get_values("flat"))
    result = model.evaluate(theta)
    assert np.isfinite(float(result.log_evidence))
    assert np.isfinite(float(model(theta)))
    model.forward_model(theta, return_source=True)


@pytest.mark.unit
def test_diagnostics_nonfinite_reconstruction_is_invalid() -> None:
    """A nonfinite observation reports invalid diagnostics without raising."""
    model = _dense_model(
        source=_regularized_source("first-order"),
        dynamic_mass=False,
        fixed_source_bbox=None,
        image_data=jnp.full((10, 10), jnp.nan),
    )
    theta = jnp.asarray(model.get_values("flat"))
    result, diagnostics = model.evaluate_with_diagnostics(
        theta, include_effective_dof=True, include_components=True
    )
    assert float(result.log_evidence) == -1.0e10
    assert result.solver_info is None
    assert not diagnostics.valid
    assert diagnostics.invalid_reason is not None
    assert "nonfinite" in diagnostics.invalid_reason
    assert diagnostics.effective_parameters is None
    assert diagnostics.residual_dof is None
    assert diagnostics.reduced_chi2 is None
    assert diagnostics.effective_dof_method is None
    assert diagnostics.effective_dof_reason == diagnostics.invalid_reason


@pytest.mark.unit
def test_fixed_mass_without_fixed_source_bbox_caches_design_and_regularization(monkeypatch) -> None:
    """Fixed mass caches inferred bbox, design, stencil, brightness and regularization."""
    y_idx, x_idx = jnp.meshgrid(jnp.arange(10), jnp.arange(10), indexing="ij")
    image = 0.02 + 0.30 * jnp.exp(-((x_idx - 6.2) ** 2 + (y_idx - 4.4) ** 2) / 3.0)

    def _adaptive_source():
        rho = ParamU(
            "adaptive_reg_rho", 1.0, prior_type="uniform",
            prior_settings=[0.0, 3.0], limits=[0.0, 3.0],
        )
        rho.to_dynamic()
        return _regularized_source("first-order", adaptive_reg_rho=rho)

    # 1. Source-only + adapt_image + dynamic (log_lambda_reg, adaptive_reg_rho)
    cached = _dense_model(
        fixed_source_bbox=None,
        dynamic_mass=False,
        source=_adaptive_source(),
        image_data=image,
        adapt_image=image,
    )
    cleared = _dense_model(
        fixed_source_bbox=None,
        dynamic_mass=False,
        source=_adaptive_source(),
        image_data=image,
        adapt_image=image,
    )
    cleared._prepared = cleared._prepared._replace(
        regularization=None, design=None, projected_brightness=None, source_stencil=None,
    )
    object.__setattr__(cleared, "_cached_source_bbox", None)
    assert cached._fixed_source_bbox is None
    assert cached._cached_source_bbox is not None
    assert cached._prepared.regularization is not None
    assert cached._prepared.design is not None
    assert cached._prepared.projected_brightness is not None
    assert cached._prepared.source_stencil is not None

    proposals = jnp.asarray([[0.0, 0.5], [1.0, 2.0]])
    expected = jax.jit(jax.vmap(cleared.evaluate))(proposals)

    with monkeypatch.context() as m:
        m.setattr(cached.sim_obj, "design_matrix", _refuse_reconstruction)
        m.setattr(cached.sim_obj, "ray_trace_seed", _refuse_reconstruction)
        m.setattr(cached.reg_builder, "matrix", _refuse_reconstruction)
        m.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)

        actual = jax.jit(jax.vmap(cached.evaluate))(proposals)
        for field in ("log_evidence", "model_image", "source_pixels", "source_bbox"):
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), rtol=1e-5, atol=1e-5)
        assert not jnp.allclose(actual.source_pixels[0], actual.source_pixels[1])

        fwd_img, fwd_src = cached.forward_model(proposals[0], return_source=True)
        np.testing.assert_allclose(fwd_img, actual.model_image[0], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(fwd_src, actual.source_pixels[0], rtol=1e-4, atol=1e-4)

        with ck.ActiveContext(cached):
            cached.fill_params(proposals[0])
            src_img, lens_img, rec_bbox = cached.reconstruct_component_images(
                actual.source_pixels[0], None,
            )
        np.testing.assert_allclose(src_img, actual.model_image[0], rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(lens_img, jnp.zeros_like(image))
        np.testing.assert_allclose(rec_bbox, [v[0] for v in actual.source_bbox], rtol=1e-6, atol=1e-6)

    # 2. Joint with fixed lens_light caches design and matches cache-cleared copy
    joint_fixed = _dense_model(
        fixed_source_bbox=None,
        dynamic_mass=False,
        lens_light=[_unit_lens_light(sigma_dynamic=False)],
        source=_regularized_source("first-order"),
        image_data=image,
    )
    joint_cleared = _dense_model(
        fixed_source_bbox=None,
        dynamic_mass=False,
        lens_light=[_unit_lens_light(sigma_dynamic=False)],
        source=_regularized_source("first-order"),
        image_data=image,
    )
    assert joint_fixed._fixed_source_bbox is None
    assert joint_fixed._cached_source_bbox is not None
    assert joint_fixed._prepared.design is not None
    assert joint_fixed._prepared.regularization is not None
    object.__setattr__(joint_cleared, "_cached_source_bbox", None)
    _assert_cache_agreement(joint_fixed, joint_cleared)

    # 3. Joint with dynamic lens_light (Stage-D pattern) caches regularization & bbox, skips design
    joint_dyn = _dense_model(
        fixed_source_bbox=None,
        dynamic_mass=False,
        lens_light=[_unit_lens_light(sigma_dynamic=True)],
        source=_regularized_source("first-order"),
        image_data=image,
    )
    assert joint_dyn._fixed_source_bbox is None
    assert joint_dyn._cached_source_bbox is not None
    assert joint_dyn._prepared.regularization is not None
    assert joint_dyn._prepared.design is None
    with monkeypatch.context() as m:
        m.setattr(joint_dyn.sim_obj, "ray_trace_seed", _refuse_reconstruction)
        m.setattr(joint_dyn.reg_builder, "matrix", _refuse_reconstruction)
        m.setattr(dense_image_model.jnp.linalg, "slogdet", _refuse_reconstruction)
        dyn_names = [p.name for p in joint_dyn.get_dynamic_params()]
        theta_a = jnp.asarray([0.15 if name == "sigma" else 0.0 for name in dyn_names])
        theta_b = jnp.asarray([0.40 if name == "sigma" else 0.0 for name in dyn_names])
        res_a = joint_dyn.evaluate(theta_a)
        res_b = joint_dyn.evaluate(theta_b)
    assert not jnp.allclose(res_a.model_image, res_b.model_image)
    assert float(res_a.log_evidence) != float(res_b.log_evidence)

    # 4. Nonfinite fixed-mass seed rays skip caching at init and fall back to dynamic behavior
    nan_sie = SIE(theta_E=float("nan"), e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
    for param in (nan_sie.theta_E, nan_sie.e1, nan_sie.e2, nan_sie.center_x, nan_sie.center_y):
        param.to_static()
    nan_model = _dense_model(
        fixed_source_bbox=None,
        lens_mass=[nan_sie],
        source=_regularized_source("first-order"),
        image_data=image,
    )
    assert nan_model._fixed_source_bbox is None
    assert nan_model._cached_source_bbox is None
    assert nan_model._prepared.regularization is None
    nan_ref = _dense_model(
        fixed_source_bbox=None,
        lens_mass=[_dynamic_sie()],
        source=_regularized_source("first-order"),
        image_data=image,
    )
    nan_result = nan_model.evaluate(jnp.asarray(nan_model.get_values("flat")))
    ref_theta = jnp.asarray([
        float("nan") if p.name == "theta_E" else 0.0 for p in nan_ref.get_dynamic_params()
    ])
    ref_result = nan_ref.evaluate(ref_theta)
    assert all(bool(jnp.isnan(v)) for v in nan_result.source_bbox)
    np.testing.assert_allclose(nan_result.log_evidence, ref_result.log_evidence, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(nan_result.model_image, ref_result.model_image)


@pytest.mark.unit
def test_is_concrete_finite_bbox_validates_shape_scalar_finiteness_and_extent() -> None:
    """is_concrete_finite_bbox requires 4 concrete, finite, positive-extent scalars."""
    from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
        is_concrete_finite_bbox,
    )

    assert is_concrete_finite_bbox((-0.2, 0.2, -0.2, 0.2)) is True
    assert is_concrete_finite_bbox(
        (jnp.asarray(-0.2), jnp.asarray(0.2), jnp.asarray(-0.2), jnp.asarray(0.2))
    ) is True

    for bad in (
        None,
        42,
        (),
        (1.0, 2.0),
        (np.array([0.0]), 1.0, 0.0, 1.0),
        (0.0 + 0.0j, 1.0, 0.0, 1.0),
        (float("nan"), 1.0, 0.0, 1.0),
        (0.0, float("inf"), 0.0, 1.0),
        (1e38, 1e38, 1e38, 1e38),
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 1.0, 0.0),
    ):
        assert is_concrete_finite_bbox(bad) is False, f"expected False for {bad!r}"

    seen = []

    def _trace_bbox(x):
        seen.append(is_concrete_finite_bbox((x, 1.0, 0.0, 1.0)))
        return x

    jax.make_jaxpr(_trace_bbox)(jnp.asarray(0.0))
    assert seen == [False]


if __name__ == "__main__":
    pytest.main()
