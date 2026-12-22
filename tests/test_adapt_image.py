"""Public inversion checks for reference-image source adaptation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import convolve2d

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (
    PixelizedImageProbModel,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel
import caskade as ck


class _Translation(ck.Module):
    def __init__(self, shift_x, shift_y):
        super().__init__()
        self.shift_x = shift_x
        self.shift_y = shift_y

    @ck.forward
    def deriv(self, x, y):
        return jnp.full_like(x, self.shift_x.value), jnp.full_like(y, self.shift_y)


def _hermite_kernel(distance, array_module=np):
    """Cardinal cubic kernel for a node at a given distance in grid units."""
    distance = array_module.abs(distance)
    return array_module.where(
        distance < 1,
        1 + (1.5 * distance - 2.5) * distance**2,
        array_module.where(distance < 2, -0.5 * (distance - 1) * (distance - 2)**2, 0),
    )


def _reference_projection(image, mask, reference, psf, dpix, nsub, bbox, n, shift,
                          interpolation="bilinear", *, fit_mask=None):
    """Independently project arc rays and convolve the full source image."""
    if fit_mask is None:
        fit_mask = mask
    xmin, xmax, ymin, ymax = bbox
    positive = np.maximum(reference, 0)
    normalized = np.minimum(positive / max(np.percentile(positive[~mask], 99.5), 1e-10), 1)
    mapping = np.zeros((*image.shape, n**2))
    hermite = interpolation == "cubic_hermite"
    projected = np.zeros_like(mapping)
    nodes = np.arange(n)
    for iy, ix in np.ndindex(image.shape):
        for sy, sx in np.ndindex(nsub, nsub):
            x = dpix * (ix + (sx + 0.5) / nsub - image.shape[1] / 2) - shift[0]
            y = dpix * (iy + (sy + 0.5) / nsub - image.shape[0] / 2) - shift[1]
            gx = (x - xmin) / ((xmax - xmin) / (n - 1))
            gy = (y - ymin) / ((ymax - ymin) / (n - 1))
            if hermite:
                weights = np.outer(_hermite_kernel(gy - nodes), _hermite_kernel(gx - nodes))
            elif 0 <= gx <= n - 1 and 0 <= gy <= n - 1:
                weights = np.outer(np.maximum(0, 1 - abs(gy - nodes)),
                                   np.maximum(0, 1 - abs(gx - nodes)))
            else:
                continue
            if not mask[iy, ix]:
                mapping[iy, ix] += weights.ravel() / nsub**2
                projected[iy, ix] += (weights.ravel()**2 if hermite else weights.ravel()) / nsub**2

    coverage = projected.sum(axis=(0, 1))
    signal = (projected * normalized[..., None]).sum(axis=(0, 1))
    if hermite:
        brightness = signal / (coverage + 1e-4)
    else:
        brightness = np.divide(signal, coverage, out=np.zeros_like(signal), where=coverage > 1e-8)
    design = np.stack(
        [convolve2d(column, psf, mode="same")[~fit_mask] for column in np.moveaxis(mapping, -1, 0)],
        axis=1,
    )
    return brightness, coverage, design


def _expected_scale(brightness, rho, envelope="asinh"):
    u = np.asarray(brightness, dtype=np.float64)
    rho_val = max(float(rho), 0.0)
    if envelope == "asinh":
        omega = 0.08
        u_eff = np.arcsinh(u / omega) / np.arcsinh(1.0 / omega)
        scale = np.exp(0.5 * rho_val * (1.0 - u_eff))
    elif envelope == "pow1":
        scale = 1.0 / (u + (1.0 - u) * np.exp(-0.5 * rho_val))
    else:
        raise ValueError(f"Unsupported envelope: {envelope!r}")
    return np.ones_like(scale) if abs(rho_val) < 1.0e-10 else scale


def _fixture():
    image = np.linspace(0.3, 2, 16).reshape(4, 4)
    noise = np.linspace(0.1, 0.2, 16).reshape(4, 4)
    reference = np.array([
        [1e6, 2, 1, 0],
        [0.2, -4, 8, 0.5],
        [5, 4, 3, 0.1],
        [0.3, 1, 0.5, 2],
    ])
    mask = np.zeros(image.shape, dtype=bool)
    mask[0, 0] = mask[1, 2] = True
    psf = np.array([[0.0, 0.1, 0.0], [0.05, 0.6, 0.2], [0.0, 0.05, 0.0]])
    return image, noise, reference, mask, psf


def _model(model_type, image, noise, psf, rho, shift, *, interpolation="bilinear",
           projection_n=None, envelope="asinh", **kwargs):
    rho_is_pointer = isinstance(rho, ck.Param) and rho.pointer
    source = PixelizedSourceModel(
        n=5, log_lambda_reg=float(np.log(0.7)), regularization_type="zero-order",
        adaptive_reg_projection_n=projection_n, adaptive_reg_envelope=envelope,
        adaptive_reg_rho=0.0 if rho_is_pointer else rho, interpolation=interpolation,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    if rho_is_pointer:
        del source.adaptive_reg_rho
        source.adaptive_reg_rho = rho
    shift_x = shift[0] if isinstance(shift[0], ck.Param) else ParamU("shift_x", shift[0])
    mass = _Translation(shift_x, shift[1])
    physical = PhysicalModel(lens_mass=[mass], source_light=[source])
    model = model_type(image, noise, psf, np.float64(0.2), physical, **kwargs)
    if isinstance(model, PixelizedImageProbModelOperator):
        model.pcg_rtol = 1e-9
    return model


@pytest.mark.unit
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic_hermite"])
@pytest.mark.parametrize("full_fit", [False, True])
def test_masked_adapt_image_matches_independent_inversion(interpolation, full_fit):
    image, noise, reference, mask, psf = _fixture()
    hermite = interpolation == "cubic_hermite"
    limit = np.float64(0.4 if hermite else 0.49)
    bbox = (-limit, limit, -limit, limit)
    shift = (0.4 if hermite else 0.055, -0.065)
    rho = 1.4
    # Widen only the fit to include the 1e6 reference outlier and PSF halo.
    arc_mask = mask
    if full_fit:
        mask = np.zeros_like(arc_mask)
    brightness, coverage, design = _reference_projection(
        image, arc_mask, reference, psf, 0.2, 2, bbox, 5, shift, interpolation,
        fit_mask=mask,
    )
    assert np.any(coverage == 0)
    if hermite:
        assert np.min(design) < -0.02
    scale = _expected_scale(brightness, rho)
    whitened = design / noise[~mask, None]
    prior = 0.7 * np.diag(scale ** 2)
    curvature = whitened.T @ whitened + prior
    source = np.linalg.solve(curvature, whitened.T @ (image[~mask] / noise[~mask]))
    predicted = design @ source
    chi2 = np.sum(((image[~mask] - predicted) / noise[~mask]) ** 2)
    dense_score = -0.5 * (
        chi2 + source @ prior @ source
        + np.linalg.slogdet(curvature)[1] - np.linalg.slogdet(prior)[1]
        + np.log(2 * np.pi * noise[~mask] ** 2).sum()
    )

    with jax.experimental.enable_x64():
        for model_type in (PixelizedImageProbModel, PixelizedImageProbModelOperator):
            model = _model(
                model_type, image, noise, psf, rho, shift, mask=mask, nsub=2,
                arc_mask=arc_mask if full_fit else None,
                fixed_source_bbox=bbox, adapt_image=reference, interpolation=interpolation,
            )
            result, diagnostics = model.evaluate_with_diagnostics(include_components=True)
            assert diagnostics.valid
            assert diagnostics.regularization_scale.dtype == np.float64
            np.testing.assert_allclose(diagnostics.regularization_scale.ravel(), scale, rtol=1e-9)
            np.testing.assert_allclose(result.source_pixels, source, rtol=1e-7, atol=2e-8)
            np.testing.assert_allclose(result.model_image[~mask], predicted, rtol=1e-7)
            np.testing.assert_allclose(diagnostics.source_image, result.model_image, rtol=1e-10)
            np.testing.assert_allclose(diagnostics.chi2, chi2, rtol=1e-7)
            np.testing.assert_allclose(model.evaluate().log_evidence, result.log_evidence)
            forward_image, forward_source = model.forward_model(return_source=True)
            np.testing.assert_allclose(forward_image, result.model_image, rtol=1e-10)
            np.testing.assert_allclose(forward_source, result.source_pixels, rtol=1e-9, atol=1e-12)
            if model_type is PixelizedImageProbModel:
                np.testing.assert_allclose(result.log_evidence, dense_score, rtol=1e-7)


_MODEL_TYPES = (PixelizedImageProbModel, PixelizedImageProbModelOperator)


@pytest.mark.unit
@pytest.mark.parametrize("model_type", _MODEL_TYPES)
def test_adapt_image_validates_reference_and_allows_inferred_grid(model_type):
    image, noise, reference, mask, psf = _fixture()
    shift = (0.055, -0.065)
    bbox = (-0.49, 0.49, -0.49, 0.49)
    rho = ParamU("adaptive_reg_rho", 0.0, prior_settings=[0.0, 3.0], limits=[0.0, 3.0])
    rho.to_dynamic()

    def build(**kwargs):
        return _model(model_type, image, noise, psf, rho, shift, mask=mask, **kwargs)

    for geometry in ({}, {"fixed_source_bbox": bbox}):
        with pytest.raises(ValueError, match="adapt_image"):
            build(**geometry)
    with pytest.raises(ValueError, match="fixed_source_bbox must be square"):
        build(adapt_image=reference, fixed_source_bbox=(-1.0, 1.0, -0.49, 0.49))
    with pytest.raises(ValueError, match="adapt_image must have shape"):
        build(fixed_source_bbox=bbox, adapt_image=reference.ravel())
    for value in (np.nan, np.inf):
        invalid = reference.copy()
        invalid[0, 0] = value  # Masked pixels must still be finite in the input.
        with pytest.raises(ValueError, match="adapt_image values must be finite"):
            build(fixed_source_bbox=bbox, adapt_image=invalid)
    for removed_keyword in ("fixed_reg_template", "fixed_reg_scale"):
        with pytest.raises(TypeError, match=removed_keyword):
            build(fixed_source_bbox=bbox, adapt_image=reference, **{removed_keyword: np.ones(25)})

    inferred = build(adapt_image=reference)
    result, diagnostics = inferred.evaluate_with_diagnostics(jnp.asarray([1.4]))
    assert diagnostics.valid and diagnostics.evidence_valid
    assert np.isfinite(result.log_evidence)
    assert np.ptp(diagnostics.regularization_scale) > 0.0
    np.testing.assert_allclose(result.source_bbox, inferred.infer_source_bbox())

    uniform = _model(model_type, image, noise, psf, 1e-12, shift, mask=mask)
    _, diagnostics = uniform.evaluate_with_diagnostics()
    assert diagnostics.valid
    np.testing.assert_array_equal(diagnostics.regularization_scale, np.ones((5, 5)))


@pytest.mark.unit
@pytest.mark.parametrize("model_type", _MODEL_TYPES)
@pytest.mark.parametrize("reference_value", [-1.0, 0.0])
def test_dark_adapt_image_uses_finite_faint_node_scale(model_type, reference_value):
    image, noise, _, mask, psf = _fixture()
    rho = 1.4
    model = _model(
        model_type, image, noise, psf, rho, (0.055, -0.065), mask=mask,
        fixed_source_bbox=(-0.49, 0.49, -0.49, 0.49),
        adapt_image=np.full_like(image, reference_value),
    )
    _, diagnostics = model.evaluate_with_diagnostics()

    assert diagnostics.valid
    np.testing.assert_allclose(diagnostics.regularization_scale, np.exp(0.5 * rho), rtol=1e-6)


@pytest.mark.unit
def test_bilinear_adapt_image_discards_weak_nonzero_coverage():
    image, noise, reference, _, _ = _fixture()
    mask = np.ones(image.shape, dtype=bool)
    mask[1, 1] = False
    reference[1, 1] = 7.0
    psf = np.ones((1, 1))
    rho = 1.4
    bbox = tuple(np.float64(v) for v in (-0.4, 0.4, -0.4, 0.4))

    with jax.experimental.enable_x64():
        for fractional_x in (0.5e-8, 2e-8):
            shift = (-0.1 - 0.2 * fractional_x, -0.14)
            brightness, coverage, _ = _reference_projection(
                image, mask, reference, psf, 0.2, 1, bbox, 5, shift,
            )
            assert np.any((coverage > 0) & (coverage <= 1e-8))
            assert brightness[2 * 5 + 3] == (0.0 if fractional_x < 1e-8 else 1.0)
            for model_type in _MODEL_TYPES:
                model = _model(
                    model_type, image, noise, psf, rho, shift, mask=mask,
                    fixed_source_bbox=bbox, adapt_image=reference,
                )
                _, diagnostics = model.evaluate_with_diagnostics()
                assert diagnostics.valid
                np.testing.assert_allclose(
                    diagnostics.regularization_scale.ravel(),
                    _expected_scale(brightness, rho), rtol=1e-9,
                )


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_type,vary,interpolation",
    [
        pytest.param(PixelizedImageProbModel, "mass_pointer", "bilinear", id="dense-mass-bilinear"),
        pytest.param(PixelizedImageProbModel, "rho_pointer", "cubic_hermite", id="dense-rho-hermite"),
        pytest.param(PixelizedImageProbModelOperator, "mass_pointer", "cubic_hermite", id="op-mass-hermite"),
        pytest.param(PixelizedImageProbModelOperator, "rho_pointer", "bilinear", id="op-rho-bilinear"),
        pytest.param(PixelizedImageProbModel, "mass_pointer", "cubic_hermite", id="dense-mass-hermite", marks=pytest.mark.slow),
        pytest.param(PixelizedImageProbModel, "rho_pointer", "bilinear", id="dense-rho-bilinear", marks=pytest.mark.slow),
        pytest.param(PixelizedImageProbModelOperator, "mass_pointer", "bilinear", id="op-mass-bilinear", marks=pytest.mark.slow),
        pytest.param(PixelizedImageProbModelOperator, "rho_pointer", "cubic_hermite", id="op-rho-hermite", marks=pytest.mark.slow),
    ],
)
def test_adapt_image_updates_registered_dependencies_across_batches(model_type, vary, interpolation):
    image, noise, reference, mask, psf = _fixture()
    bbox = tuple(np.float64(v) for v in (-0.49, 0.49, -0.49, 0.49))
    shift_y = -0.065
    fixed_shift_x = 0.055
    fixed_rho = 1.4

    with jax.experimental.enable_x64():
        if vary == "mass_pointer":
            proposals = jnp.array([[0.055], [0.097], [0.055]])
            driver = ParamU("shift_driver", fixed_shift_x)
            driver.to_dynamic()
            shift_x = ck.Param("shift_x", lambda _: driver.value, link=(driver,))
            rho = fixed_rho
        else:
            proposals = jnp.array([[0.0], [1.8], [0.0]])
            driver = ParamU("rho_driver", 0.0, prior_settings=[0.0, 3.0], limits=[0.0, 3.0])
            driver.to_dynamic()
            rho = ck.Param("adaptive_reg_rho", lambda _: driver.value, link=(driver,))
            shift_x = fixed_shift_x

        options = dict(
            mask=mask, nsub=2, fixed_source_bbox=bbox, adapt_image=reference,
            interpolation=interpolation,
        )
        model = _model(model_type, image, noise, psf, rho, (shift_x, shift_y), **options)
        assert [parameter.name for parameter in model.get_dynamic_params()] == [driver.name]
        compiled = jax.jit(jax.vmap(model.evaluate))(proposals)
        loglike = make_likelihood(model, vectorized=True)
        np.testing.assert_allclose(loglike(proposals), compiled.log_evidence, rtol=1e-9)

        fixed_0 = None
        for index, proposal in enumerate(proposals):
            if index == 2:
                np.testing.assert_allclose(
                    compiled.source_pixels[2], fixed_0.source_pixels, rtol=1e-7, atol=2e-8,
                )
                np.testing.assert_allclose(
                    compiled.log_evidence[2], fixed_0.log_evidence, rtol=1e-8,
                )
                continue
            value = float(proposal[0])
            current_x = value if vary == "mass_pointer" else fixed_shift_x
            current_rho = value if vary == "rho_pointer" else fixed_rho
            brightness, _, _ = _reference_projection(
                image, mask, reference, psf, 0.2, 2, bbox, 5, (current_x, shift_y),
                interpolation,
            )
            expected_scale = _expected_scale(brightness, current_rho)
            _, diagnostics = model.evaluate_with_diagnostics(proposal)
            assert diagnostics.valid
            recorded = diagnostics.source_record["strengths"]["adaptive_reg_rho"]
            assert recorded["value"] == current_rho
            np.testing.assert_allclose(
                diagnostics.regularization_scale.ravel(), expected_scale, rtol=1e-9,
            )
            fixed = _model(
                model_type, image, noise, psf, current_rho, (current_x, shift_y), **options,
            ).evaluate()
            if index == 0:
                fixed_0 = fixed
            np.testing.assert_allclose(
                compiled.source_pixels[index], fixed.source_pixels, rtol=1e-7, atol=2e-8,
            )
            np.testing.assert_allclose(compiled.log_evidence[index], fixed.log_evidence, rtol=1e-8)
        assert not np.allclose(compiled.source_pixels[0], compiled.source_pixels[1])


@pytest.mark.unit
@pytest.mark.parametrize("column,shifts", [
    (2, (-0.15002, -0.15, -0.14998)),
    (1, (-0.33,)),
], ids=["knot_crossing", "weak_coverage"])
def test_hermite_conditional_prior_derivative(column, shifts):
    image, noise, reference, _, _ = _fixture()
    mask = np.ones(image.shape, dtype=bool)
    mask[1, 1] = False
    reference[1, 1] = 7.0
    psf = np.ones((1, 1))
    bbox = tuple(np.float64(v) for v in (-0.4, 0.4, -0.4, 0.4))
    node = 2 * 5 + column
    rho, shift_y = 1.4, -0.1
    interpolation = "cubic_hermite"

    def expected_energy(shift_x):
        brightness, coverage, _ = _reference_projection(
            image, mask, reference, psf, 0.2, 2, bbox, 5, (shift_x, shift_y), interpolation,
        )
        if column == 1:
            assert 0 < coverage[node] < 1e-4
        return 0.5 * 0.7 * (_expected_scale(brightness[node : node + 1], rho)[0] ** 2)

    with jax.experimental.enable_x64():
        shift_x = ParamU("shift_x", shifts[0])
        shift_x.to_dynamic()
        model = _model(
            PixelizedImageProbModel, image, noise, psf, rho, (shift_x, shift_y),
            mask=mask, nsub=2, fixed_source_bbox=bbox, adapt_image=reference,
            interpolation=interpolation,
        )
        assert model.get_dynamic_params() == (shift_x,)

        def conditional_energy(theta):
            model_image, source = model.forward_model(theta, return_source=True)
            # Recover the diagonal prior precision from the normal equation.
            # The conditional energy uses a fixed unit coefficient at this node.
            dx = (jnp.array([-0.15, -0.05]) - theta[0]) / 0.2 + 2 - column
            dy = jnp.array([-0.25, 0.25])
            response = _hermite_kernel(dx, jnp).mean() * _hermite_kernel(dy, jnp).mean()
            residual = (image[1, 1] - model_image[1, 1]) / noise[1, 1]**2
            return 0.5 * response * residual / source[node]

        value_and_grad = jax.jit(jax.value_and_grad(conditional_energy))
        for shift in shifts:
            value, gradient = value_and_grad(jnp.array([shift], dtype=jnp.float64))
            step = 1e-6
            finite_difference = (
                expected_energy(shift + step) - expected_energy(shift - step)
            ) / (2 * step)
            assert abs(finite_difference) > 1e-5
            np.testing.assert_allclose(value, expected_energy(shift), rtol=2e-10)
            np.testing.assert_allclose(gradient[0], finite_difference, rtol=2e-5, atol=1e-7)


@pytest.mark.unit
def test_dense_invalid_exact_evidence_preserves_reconstruction_and_rejects_gradients():
    with jax.experimental.enable_x64(False):
        data = np.linspace(0.25, 1.0, 16, dtype=np.float32).reshape(4, 4)
        rho = ParamU("adaptive_reg_rho", 1.0, prior_settings=[0.0, 60.0], limits=[0.0, 60.0])
        rho.to_dynamic()
        source = PixelizedSourceModel(
            n=2, log_lambda_reg=-3.0, adaptive_reg_rho=rho,
            regularization_type="first-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        source.log_lambda_reg.to_dynamic()
        model = PixelizedImageProbModel(
            data, np.full_like(data, 0.1), np.ones((1, 1), dtype=np.float32), 0.2,
            PhysicalModel(source_light=[source]), fixed_source_bbox=(-0.4, 0.4, -0.4, 0.4),
            adapt_image=np.zeros_like(data),
            position_likelihood=dict(
                positions=[[-0.2, 0.0], [0.2, 0.0]], threshold_arcsec=0.1,
                min_log_like=-1.0e4,
            ),
        )
        # In z = D s coordinates, Float32 cached uniform Q0_sym remains valid at rho = 40.0.
        values = {"log_lambda_reg": -40.0, "adaptive_reg_rho": 40.0}
        point = jnp.asarray([values[parameter.name] for parameter in model.get_dynamic_params()])
        value_and_grad = jax.jit(jax.value_and_grad(model))
        result, diagnostics = model.evaluate_with_diagnostics(point, include_components=True)
        score, gradient = value_and_grad(point)
        assert diagnostics.valid and diagnostics.evidence_valid
        assert np.isfinite(score) and np.all(np.isfinite(gradient))

        # Overflowed scale (exp(100) = inf in float32) must be rejected cleanly with NaN grads.
        overflow_values = {"log_lambda_reg": -3.0, "adaptive_reg_rho": 200.0}
        overflow_point = jnp.asarray(
            [overflow_values[parameter.name] for parameter in model.get_dynamic_params()]
        )
        ov_res, ov_diag = model.evaluate_with_diagnostics(overflow_point, include_components=True)
        ov_score, ov_grad = value_and_grad(overflow_point)
        assert ov_diag.valid is False and ov_diag.evidence_valid is False
        assert "nonfinite" in ov_diag.invalid_reason
        expected_ov_penalty = float(jnp.asarray(-1.0e10, dtype=jnp.float32) + ov_diag.position.penalty)
        assert ov_score == ov_res.log_evidence == expected_ov_penalty
        assert np.isnan(ov_grad).all()

        # Exact evidence failure with finite scale preserves valid reconstruction.
        import TinyLensGpu.ObservationModel.LensImage.pixelized_image_model as dense_mod

        uncached_model = PixelizedImageProbModel(
            data, np.full_like(data, 0.1), np.ones((1, 1), dtype=np.float32), 0.2,
            PhysicalModel(source_light=[source]), fixed_source_bbox=None,
            adapt_image=np.zeros_like(data),
            position_likelihood=dict(
                positions=[[-0.2, 0.0], [0.2, 0.0]], threshold_arcsec=0.1,
                min_log_like=-1.0e4,
            ),
        )
        uncached_model._prepared = uncached_model._prepared._replace(regularization=None)
        orig_slogdet = dense_mod.jnp.linalg.slogdet
        try:
            dense_mod.jnp.linalg.slogdet = lambda m: (
                jnp.asarray(1.0, dtype=m.dtype),
                jnp.asarray(-jnp.inf, dtype=m.dtype),
            )
            result, diagnostics = uncached_model.evaluate_with_diagnostics(
                point, include_components=True,
            )
            score, gradient = jax.value_and_grad(uncached_model)(point)
            assert len(result) == 6
            assert diagnostics.valid and diagnostics.position.penalty < 0.0
            assert np.isfinite(result.source_pixels).all() and np.any(result.model_image != 0.0)
            assert diagnostics.evidence_logdet == "exact"
            assert diagnostics.evidence_valid is False
            assert "nonfinite" in diagnostics.evidence_invalid_reason
            assert score == result.log_evidence == -1e10
            assert np.isnan(gradient).all()
            np.testing.assert_allclose(uncached_model.forward_model(point), result.model_image, atol=1e-6)
            np.testing.assert_array_equal(diagnostics.source_image, result.model_image)
        finally:
            dense_mod.jnp.linalg.slogdet = orig_slogdet

        valid_point = model.get_values("flat")
        _, diagnostics = model.evaluate_with_diagnostics(valid_point)
        assert diagnostics.evidence_valid and diagnostics.evidence_invalid_reason is None
        valid_score, directional = jax.jvp(model, (valid_point,), (jnp.ones_like(valid_point),))
        assert np.isfinite(valid_score) and np.isfinite(directional)


@pytest.mark.unit
@pytest.mark.parametrize("model_type", _MODEL_TYPES)
def test_uninitialized_rho_requires_reference_and_accepts_inferred_grid(model_type):
    image, noise, reference, mask, psf = _fixture()
    rho = ParamU("adaptive_reg_rho", prior_settings=[0.0, 2.0], limits=[0.0, 2.0])
    assert rho.dynamic and rho.value is None
    bbox = (-0.49, 0.49, -0.49, 0.49)
    shift = (0.055, -0.065)

    def build(**kwargs):
        return _model(model_type, image, noise, psf, rho, shift, mask=mask, **kwargs)

    with pytest.raises(ValueError, match="adapt_image"):
        build(fixed_source_bbox=bbox)
    model = build(adapt_image=reference)
    assert [param.name for param in model.get_dynamic_params()] == ["adaptive_reg_rho"]
    for strength in (0.0, 1.4):
        result, diagnostics = model.evaluate_with_diagnostics(jnp.asarray([strength]))
        assert diagnostics.valid and diagnostics.evidence_valid
        assert np.isfinite(result.log_evidence)
        if strength == 0.0:
            np.testing.assert_array_equal(diagnostics.regularization_scale, np.ones((5, 5)))
        else:
            assert np.ptp(diagnostics.regularization_scale) > 0.0


@pytest.mark.integration
@pytest.mark.parametrize("model_type", _MODEL_TYPES)
def test_adapt_image_uses_mixed_fit_precision(model_type):
    with jax.experimental.enable_x64():
        image, _, reference, mask, psf = _fixture()
        image = image.astype(np.float32)
        # Power-of-two noise keeps whitening exact in both precisions.
        noise = np.full_like(image, 0.5)
        bbox = tuple(np.float64(v) for v in (-0.49, 0.49, -0.49, 0.49))
        shift, rho = (0.055, -0.065), 1.4
        brightness, _, design = _reference_projection(
            image, mask, reference, psf, 0.2, 2, bbox, 5, shift, "cubic_hermite",
        )
        scale = _expected_scale(brightness, rho)
        sigma = noise[~mask].astype(np.float64)
        whitened = design / sigma[:, None]
        expected = np.linalg.solve(
            whitened.T @ whitened + 0.7 * np.diag(scale ** 2),
            whitened.T @ (image[~mask] / sigma),
        )
        model = _model(
            model_type, image, noise, psf, rho, shift, mask=mask, nsub=2,
            fixed_source_bbox=bbox, adapt_image=reference, interpolation="cubic_hermite",
        )
        result, diagnostics = model.evaluate_with_diagnostics()

        assert diagnostics.valid and diagnostics.evidence_valid
        assert result.source_pixels.dtype == diagnostics.regularization_scale.dtype == np.float64
        np.testing.assert_allclose(diagnostics.regularization_scale.ravel(), scale, rtol=1e-9)
        tolerance = 2e-10 if model_type is PixelizedImageProbModel else 2e-7
        np.testing.assert_allclose(result.source_pixels, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.unit
def test_operator_small_grid_uses_single_block_and_larger_uses_gmg():
    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)

    def build(n, **kwargs):
        source = PixelizedSourceModel(
            n=n, log_lambda_reg=float(np.log(0.7)), regularization_type="first-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        phys = PhysicalModel(
            lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
            source_light=[source],
        )
        return PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            **kwargs,
        )

    for n in (3, 5, 6):
        m = build(n, evidence_logdet="block")
        assert m.preconditioner_type == "gmg"
        assert m._use_gmg is False
        assert m._gmg_hierarchy is None
        assert m._needs_blocks is True
        if n == 6:
            res = m.evaluate()
            assert bool(res.solver_info.converged) and np.isfinite(float(res.log_evidence))

    # Explicit small block_size that splits the grid keeps GMG active.
    m_split = build(5, block_size=3)
    assert m_split.preconditioner_type == "gmg"
    assert m_split._use_gmg is True
    assert m_split._gmg_hierarchy is not None

    # Larger grids (> 6) use GMG under default preconditioner_type="gmg".
    m_large = build(8)
    assert m_large.preconditioner_type == "gmg"
    assert m_large._use_gmg is True
    assert m_large._gmg_hierarchy is not None

    m_blk = build(8, preconditioner_type="block")
    assert m_blk.preconditioner_type == "block"
    assert m_blk._use_gmg is False
    assert m_blk._gmg_hierarchy is None


@pytest.mark.unit
@pytest.mark.slow
def test_operator_evidence_floor_validation_eager_and_jit_safe():
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import GaussianEllipse

    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)

    def build_op(*, reg_type="second-order", evidence_logdet="slq", with_lens=False):
        log_lam = ParamU("log_lambda_reg", -2.0)
        log_lam.to_dynamic()
        source = PixelizedSourceModel(
            n=8, log_lambda_reg=log_lam, regularization_type=reg_type,
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        lens_light = []
        if with_lens:
            g = GaussianEllipse(
                flux=1.0, sigma=0.25, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
            )
            for p in (g.flux, g.sigma, g.e1, g.e2, g.center_x, g.center_y):
                p.to_static()
            lens_light = [g]
        phys = PhysicalModel(
            lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
            source_light=[source],
            lens_light=lens_light,
        )
        return PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            evidence_logdet=evidence_logdet,
        )

    valid_model = build_op()
    theta = jnp.asarray([-2.0], dtype=jnp.float32)

    for bad in (
        float("nan"),
        float("inf"),
        float("-inf"),
        jnp.asarray(jnp.nan, dtype=jnp.float32),
        True,
        False,
        np.bool_(True),
        np.asarray(True),
        jnp.asarray(True),
        np.asarray([-100.0], dtype=np.float32),
        jnp.asarray([-100.0], dtype=jnp.float32),
        [-100.0],
        np.asarray([-100.0, -200.0], dtype=np.float32),
        jnp.asarray([-100.0, -200.0], dtype=jnp.float32),
        1.0 + 2.0j,
        "-100.0",
    ):
        with pytest.raises(ValueError, match="evidence_floor must be finite"):
            valid_model.evaluate(theta, evidence_floor=bad)
        with pytest.raises(ValueError, match="evidence_floor must be finite"):
            make_likelihood(valid_model, evidence_floor=bad)

    res_ref = valid_model.evaluate(theta)
    for good_scalar in (
        -1.0e5,
        -100000,
        np.asarray(-1.0e5, dtype=np.float32),
        jnp.asarray(-1.0e5, dtype=jnp.float32),
        np.asarray(-100000, dtype=np.int32),
    ):
        res_good = valid_model.evaluate(theta, evidence_floor=good_scalar)
        assert bool(res_good.solver_info.converged)
        np.testing.assert_allclose(
            float(res_good.log_evidence), float(res_ref.log_evidence), atol=1e-4,
        )
        ll_good = make_likelihood(valid_model, evidence_floor=good_scalar)
        np.testing.assert_allclose(
            float(ll_good(theta)), float(res_ref.log_evidence), atol=1e-4,
        )

    # Traced JAX Array evidence_floor remains JIT-safe.
    eval_traced = jax.jit(lambda th, fl: valid_model.evaluate(th, evidence_floor=fl))
    res_traced = eval_traced(theta, jnp.asarray(-1.0e5, dtype=jnp.float32))
    assert bool(res_traced.solver_info.converged)
    np.testing.assert_allclose(
        float(res_traced.log_evidence), float(res_ref.log_evidence), atol=1e-4,
    )

    # Incompatible models must fail eagerly inside make_likelihood (before any call).
    dense_src = PixelizedSourceModel(
        n=4, log_lambda_reg=ParamU("log_lambda_reg", -2.0), regularization_type="second-order",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    dense_src.log_lambda_reg.to_dynamic()
    dense_model = PixelizedImageProbModel(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        0.2,
        PhysicalModel(
            lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
            source_light=[dense_src],
        ),
        mask=mask,
        fixed_source_bbox=bbox,
    )
    for incompatible in (
        dense_model,
        build_op(evidence_logdet="overlap"),
        build_op(reg_type="first-order"),
        build_op(with_lens=True),
    ):
        with pytest.raises(ValueError, match="evidence_floor requires source-only second-order SLQ"):
            make_likelihood(incompatible, evidence_floor=-100.0)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["source_only", "joint"])
def test_operator_joint_block_evidence_with_gmg_reuses_cross_and_lens_block(monkeypatch, mode):
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light import GaussianEllipse

    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)

    def build(precond_type):
        log_lam = ParamU("log_lambda_reg", -1.5)
        log_lam.to_dynamic()
        source = PixelizedSourceModel(
            n=8, log_lambda_reg=log_lam, regularization_type="first-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        lens_light = []
        for sigma in (0.18, 0.35):
            g = GaussianEllipse(
                flux=1.0, sigma=sigma, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
            )
            for p in (g.flux, g.sigma, g.e1, g.e2, g.center_x, g.center_y):
                p.to_static()
            lens_light.append(g)
        phys = PhysicalModel(
            lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
            source_light=[source],
            lens_light=lens_light,
        )
        model = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            preconditioner_type=precond_type,
            evidence_mode=mode,
            evidence_logdet="block",
        )
        model.pcg_rtol = 1e-7
        return model

    model_gmg = build("gmg")
    model_blk = build("block")
    assert model_gmg._use_gmg is True

    lens_block_calls = []
    orig_lens_block = model_gmg._build_lens_curvature_block

    def spy_lens_block(*args, **kwargs):
        lens_block_calls.append(1)
        return orig_lens_block(*args, **kwargs)

    schur_calls = []
    schur_adjoint_calls = []
    in_schur_build = [False]
    orig_build_schur = model_gmg._build_block_schur_preconditioner
    orig_adjoint = model_gmg.sim_obj.apply_source_data_adjoint

    def spy_build_schur(*args, **kwargs):
        cross_arg = args[3] if len(args) > 3 else kwargs.get("cross")
        lens_block_arg = args[4] if len(args) > 4 else kwargs.get("lens_block")
        schur_calls.append((cross_arg is not None, lens_block_arg is not None))
        in_schur_build[0] = True
        try:
            return orig_build_schur(*args, **kwargs)
        finally:
            in_schur_build[0] = False

    def spy_adjoint(*args, **kwargs):
        if in_schur_build[0]:
            schur_adjoint_calls.append(1)
        return orig_adjoint(*args, **kwargs)

    monkeypatch.setattr(model_gmg, "_build_lens_curvature_block", spy_lens_block)
    monkeypatch.setattr(model_gmg, "_build_block_schur_preconditioner", spy_build_schur)
    monkeypatch.setattr(model_gmg.sim_obj, "apply_source_data_adjoint", spy_adjoint)

    theta = jnp.asarray([-1.5], dtype=jnp.float32)
    res_gmg = model_gmg.evaluate(theta)
    res_blk = model_blk.evaluate(theta)
    assert bool(res_gmg.solver_info.converged) and bool(res_blk.solver_info.converged)
    assert len(lens_block_calls) == 1
    expected_calls = [(False, True)]
    if mode == "joint":
        expected_calls.append((True, True))
    assert schur_calls == expected_calls
    assert len(schur_adjoint_calls) == 1
    np.testing.assert_allclose(
        float(res_gmg.log_evidence), float(res_blk.log_evidence), rtol=1e-4, atol=1e-4,
    )


@pytest.mark.unit
@pytest.mark.slow
def test_operator_wires_slq_prepare_prior_state_and_single_floor_dispatch(monkeypatch):
    from TinyLensGpu.ObservationModel.LensImage._slq_logdet import ProbingSLQLogdet

    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)
    log_lam = ParamU("log_lambda_reg", -4.0)
    log_lam.to_dynamic()
    source = PixelizedSourceModel(
        n=7, log_lambda_reg=log_lam, regularization_type="second-order",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    phys = PhysicalModel(
        lens_mass=[_Translation(ParamU("shift_x", 0.05), -0.06)],
        source_light=[source],
    )

    # 1. Verify prepare_prior_state hook is lazy (skipped in __init__ and forward_model)
    #    and cached on first access/evidence evaluation when available.
    seen_prepare = []
    sentinel = ("prior_state_sentinel", jnp.ones(49, dtype=jnp.float32))

    def fake_prepare_prior_state(self, scale, dtype=None):
        seen_prepare.append((scale, dtype))
        return sentinel

    with monkeypatch.context() as ctx:
        ctx.setattr(ProbingSLQLogdet, "prepare_prior_state", fake_prepare_prior_state, raising=False)
        wired = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            evidence_logdet="slq",
            slq_probing_stride=2,
            slq_lanczos_steps=4,
        )
        assert len(seen_prepare) == 0
        wired.forward_model(jnp.asarray([-4.0], dtype=jnp.float32))
        assert len(seen_prepare) == 0
        assert wired._prepared.slq_prior_diagonal is sentinel
        assert len(seen_prepare) == 1
        assert seen_prepare[0][0] is None
        assert seen_prepare[0][1] == jnp.float32
        # Cached on second access.
        assert wired._prepared.slq_prior_diagonal is sentinel
        assert len(seen_prepare) == 1

    # 2. Verify single-dispatch evidence_floor value & gradient under vmap(value_and_grad).
    model = PixelizedImageProbModelOperator(
        image.astype(np.float32),
        noise.astype(np.float32),
        psf.astype(np.float32),
        0.2,
        phys,
        mask=mask,
        fixed_source_bbox=bbox,
        evidence_logdet="slq",
        slq_probing_stride=2,
        slq_lanczos_steps=4,
    )
    theta_good = jnp.asarray([-4.0], dtype=jnp.float32)
    theta_bad = jnp.asarray([25.0], dtype=jnp.float32)
    val_ref, grad_ref = jax.jit(jax.value_and_grad(model))(theta_good)
    assert np.isfinite(float(val_ref)) and np.all(np.isfinite(np.asarray(grad_ref)))

    floor = float(val_ref) - 5.0
    vg_batch = jax.jit(
        jax.vmap(jax.value_and_grad(lambda th: model(th, evidence_floor=floor)))
    )
    vals, grads = vg_batch(jnp.stack([theta_good, theta_bad]))
    np.testing.assert_allclose(float(vals[0]), float(val_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(grads[0]), np.asarray(grad_ref), rtol=1e-3, atol=1e-3)
    assert float(vals[1]) == -1.0e10
    np.testing.assert_array_equal(np.asarray(grads[1]), 0.0)


@pytest.mark.unit
@pytest.mark.slow
def test_operator_evidence_floor_nan_slq_and_ad_invariants(monkeypatch):
    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)

    def build_model(*, dynamic_mass=False, with_position=False):
        log_lam = ParamU("log_lambda_reg", -4.0)
        log_lam.to_dynamic()
        source = PixelizedSourceModel(
            n=7, log_lambda_reg=log_lam, regularization_type="second-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        shift_x = ParamU("shift_x", 0.05)
        if dynamic_mass:
            shift_x.to_dynamic()
        phys = PhysicalModel(
            lens_mass=[_Translation(shift_x, -0.06)],
            source_light=[source],
        )
        pos_cfg = (
            dict(
                positions=[[-0.2, 0.0], [0.2, 0.0]],
                threshold_arcsec=0.05,
                min_log_like=-1.0e7,
            )
            if with_position
            else None
        )
        return PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            evidence_logdet="slq",
            slq_probing_stride=2,
            slq_lanczos_steps=4,
            position_likelihood=pos_cfg,
        )

    def eval_details(m, th, *, floor):
        with ck.ActiveContext(m):
            m.fill_params(th)
            return m._evaluate(
                compute_evidence=True,
                include_position=True,
                return_details=True,
                evidence_floor=floor,
            )

    model = build_model()
    theta_good = jnp.asarray([-4.0], dtype=jnp.float32)
    theta_pruned = jnp.asarray([25.0], dtype=jnp.float32)
    val_ref, grad_ref = jax.jit(jax.value_and_grad(model))(theta_good)
    assert np.isfinite(float(val_ref)) and np.all(np.isfinite(np.asarray(grad_ref)))
    floor = float(val_ref) - 5.0

    # 1. Valid unpruned vs pruned details.evidence_valid with real SLQ.
    res_ok, det_ok = eval_details(model, theta_good, floor=floor)
    assert bool(res_ok.solver_info.converged)
    assert bool(det_ok.evidence_valid) is True
    np.testing.assert_allclose(float(res_ok.log_evidence), float(val_ref), rtol=1e-4, atol=1e-4)

    res_low, det_low = eval_details(model, theta_pruned, floor=floor)
    assert int(res_low.solver_info.n_iter) == 0
    assert not bool(res_low.solver_info.converged)
    assert not bool(res_low.solver_info.failed)
    assert float(res_low.log_evidence) == -1.0e10
    assert bool(det_low.evidence_valid) is False

    # 2. Monkeypatch SLQ to return NaN and track calls.
    slq_calls = []

    def nan_slq(*args, **kwargs):
        d_lfull = args[5]
        out = jnp.asarray(jnp.nan, dtype=d_lfull.dtype)
        jax.debug.callback(lambda _: slq_calls.append(1), d_lfull[0])
        return out

    with monkeypatch.context() as ctx:
        ctx.setattr(model, "_slq_logdet", nan_slq)
        slq_calls.clear()
        res_nan, det_nan = eval_details(model, theta_good, floor=floor)
        jax.effects_barrier()
        assert bool(res_nan.solver_info.converged)
        assert float(res_nan.log_evidence) == -1.0e10
        assert bool(det_nan.evidence_valid) is False
        assert len(slq_calls) == 1

        slq_calls.clear()
        res_pruned_nan, det_pruned_nan = eval_details(model, theta_pruned, floor=floor)
        jax.effects_barrier()
        assert float(res_pruned_nan.log_evidence) == -1.0e10
        assert bool(det_pruned_nan.evidence_valid) is False
        assert len(slq_calls) == 0

        # Scalar grad and mixed-batch vmap(value_and_grad) under NaN SLQ.
        val_nan_g, grad_nan_g = jax.jit(
            jax.value_and_grad(lambda th: model(th, evidence_floor=floor))
        )(theta_good)
        assert float(val_nan_g) == -1.0e10
        assert np.isnan(np.asarray(grad_nan_g)).all()

        slq_calls.clear()
        vg_nan = jax.jit(
            jax.vmap(jax.value_and_grad(lambda th: model(th, evidence_floor=floor)))
        )
        vals_nan, grads_nan = vg_nan(jnp.stack([theta_good, theta_pruned]))
        jax.effects_barrier()
        assert float(vals_nan[0]) == -1.0e10
        assert np.isnan(np.asarray(grads_nan[0])).all()
        assert float(vals_nan[1]) == -1.0e10
        np.testing.assert_array_equal(np.asarray(grads_nan[1]), 0.0)
        assert len(slq_calls) == 1

    # 3. Unconverged primary solve (pcg_max_iter=0):
    #    - certified_low=True -> log_evidence == -1e10, grad == 0.0 (not NaN), SLQ uncalled.
    #    - certified_low=False -> penalized value and NaN grad.
    unconv_model = build_model()
    unconv_model.pcg_max_iter = 0

    unconv_slq_calls = []
    orig_unconv_slq = unconv_model._slq_logdet

    def spy_unconv_slq(*args, **kwargs):
        out = orig_unconv_slq(*args, **kwargs)
        jax.debug.callback(lambda _: unconv_slq_calls.append(1), out)
        return out

    with monkeypatch.context() as ctx:
        ctx.setattr(unconv_model, "_slq_logdet", spy_unconv_slq)
        res_uc_low, det_uc_low = eval_details(unconv_model, theta_pruned, floor=floor)
        jax.effects_barrier()
        assert not bool(res_uc_low.solver_info.converged)
        assert float(res_uc_low.log_evidence) == -1.0e10
        assert bool(det_uc_low.evidence_valid) is False
        assert len(unconv_slq_calls) == 0

        res_uc_unpruned, det_uc_unpruned = eval_details(unconv_model, theta_good, floor=floor)
        jax.effects_barrier()
        assert not bool(res_uc_unpruned.solver_info.converged)
        assert float(res_uc_unpruned.log_evidence) == -1.0e10
        assert bool(det_uc_unpruned.evidence_valid) is False
        assert len(unconv_slq_calls) == 1

        unconv_slq_calls.clear()
        vg_uc = jax.jit(
            jax.vmap(jax.value_and_grad(lambda th: unconv_model(th, evidence_floor=floor)))
        )
        vals_uc, grads_uc = vg_uc(jnp.stack([theta_good, theta_pruned]))
        jax.effects_barrier()
        assert float(vals_uc[0]) == -1.0e10
        assert np.isnan(np.asarray(grads_uc[0])).all()
        assert float(vals_uc[1]) == -1.0e10
        np.testing.assert_array_equal(np.asarray(grads_uc[1]), 0.0)
        assert len(unconv_slq_calls) == 1

    # 4. Position penalty interaction:
    #    - unpruned + ~converged includes finite position_penalty (matching floor=None).
    #    - unpruned + converged + SLQ=NaN returns -1e10 (without position_penalty).
    #    - pruned + ~converged returns -1e10 (without position_penalty) and 0.0 grad.
    pos_model = build_model(with_position=True)
    with ck.ActiveContext(pos_model):
        pos_pen = float(pos_model._position_likelihood_penalty_jax())
    assert pos_pen < -1.0e6

    with monkeypatch.context() as ctx:
        ctx.setattr(pos_model, "_slq_logdet", nan_slq)
        res_pos_nan, det_pos_nan = eval_details(pos_model, theta_good, floor=floor)
        res_pos_nan_ref, det_pos_nan_ref = eval_details(pos_model, theta_good, floor=None)
        assert bool(res_pos_nan.solver_info.converged)
        assert float(res_pos_nan.log_evidence) == float(res_pos_nan_ref.log_evidence) == -1.0e10
        assert bool(det_pos_nan.evidence_valid) is False
        assert bool(det_pos_nan_ref.evidence_valid) is False

    pos_unconv = build_model(with_position=True)
    pos_unconv.pcg_max_iter = 0
    res_pu_ref, det_pu_ref = eval_details(pos_unconv, theta_good, floor=None)
    res_pu_fl, det_pu_fl = eval_details(pos_unconv, theta_good, floor=floor)
    assert not bool(res_pu_fl.solver_info.converged)
    assert bool(det_pu_fl.evidence_valid) is False
    assert bool(det_pu_ref.evidence_valid) is False
    expected_primary_pen = float(
        jnp.asarray(-1.0e10, dtype=res_pu_ref.log_evidence.dtype)
        + jnp.asarray(pos_pen, dtype=res_pu_ref.log_evidence.dtype)
    )
    assert expected_primary_pen < -1.0e10
    assert float(res_pu_fl.log_evidence) == float(res_pu_ref.log_evidence) == expected_primary_pen

    vg_pu = jax.jit(
        jax.vmap(jax.value_and_grad(lambda th: pos_unconv(th, evidence_floor=floor)))
    )
    vals_pu, grads_pu = vg_pu(jnp.stack([theta_good, theta_pruned]))
    assert float(vals_pu[0]) == expected_primary_pen
    assert np.isnan(np.asarray(grads_pu[0])).all()
    assert float(vals_pu[1]) == -1.0e10
    np.testing.assert_array_equal(np.asarray(grads_pu[1]), 0.0)

    # 5. Dynamic mass + log_lambda mixed batch under vmap(value_and_grad).
    dyn_model = build_model(dynamic_mass=True)
    names = [p.name for p in dyn_model.get_dynamic_params()]
    idx_shift = names.index("shift_x")
    idx_lam = names.index("log_lambda_reg")
    th_dyn_good = np.zeros(2, dtype=np.float32)
    th_dyn_good[idx_shift] = 0.05
    th_dyn_good[idx_lam] = -4.0
    th_dyn_pruned = th_dyn_good.copy()
    th_dyn_pruned[idx_lam] = 25.0
    th_dyn_good = jnp.asarray(th_dyn_good)
    th_dyn_pruned = jnp.asarray(th_dyn_pruned)

    val_dyn_ref, grad_dyn_ref = jax.jit(jax.value_and_grad(dyn_model))(th_dyn_good)
    vg_dyn = jax.jit(
        jax.vmap(jax.value_and_grad(lambda th: dyn_model(th, evidence_floor=floor)))
    )
    vals_dyn, grads_dyn = vg_dyn(jnp.stack([th_dyn_good, th_dyn_pruned]))
    np.testing.assert_allclose(float(vals_dyn[0]), float(val_dyn_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(grads_dyn[0]), np.asarray(grad_dyn_ref), rtol=1e-3, atol=1e-3,
    )
    assert float(vals_dyn[1]) == -1.0e10
    np.testing.assert_array_equal(np.asarray(grads_dyn[1]), 0.0)


@pytest.mark.unit
def test_operator_fixed_mass_gmg_caches_d_diag_and_matches_dynamic_mass(monkeypatch):
    image, noise, _, mask, psf = _fixture()
    bbox = (-0.49, 0.49, -0.49, 0.49)

    def build(*, mass_dynamic: bool, preconditioner_type: str = "gmg"):
        log_lam = ParamU("log_lambda_reg", -2.0)
        log_lam.to_dynamic()
        source = PixelizedSourceModel(
            n=8, log_lambda_reg=log_lam, regularization_type="first-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        shift_x = ParamU("shift_x", 0.05)
        if mass_dynamic:
            shift_x.to_dynamic()
        phys = PhysicalModel(
            lens_mass=[_Translation(shift_x, -0.06)],
            source_light=[source],
        )
        model = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            nsub=2,
            fixed_source_bbox=bbox,
            preconditioner_type=preconditioner_type,
            evidence_logdet="slq",
            slq_probing_stride=2,
            slq_lanczos_steps=4,
        )
        model.pcg_rtol = 1e-7
        return model

    fixed_gmg = build(mass_dynamic=False, preconditioner_type="gmg")
    dynamic_gmg = build(mass_dynamic=True, preconditioner_type="gmg")
    fixed_blk = build(mass_dynamic=False, preconditioner_type="block")

    assert fixed_gmg._use_gmg is True
    assert fixed_gmg._prepared.mapping is not None
    assert len(fixed_gmg._prepared.mapping) == 5
    assert fixed_gmg._prepared.mapping[4] is not None
    assert fixed_gmg._prepared.mapping[4].shape == (8 * 8,)
    assert len(fixed_gmg._mapping_terms()) == 6
    assert dynamic_gmg._prepared.mapping is None
    with ck.ActiveContext(dynamic_gmg):
        assert len(dynamic_gmg._mapping_terms()) == 6
    assert fixed_blk._use_gmg is False
    assert fixed_blk._prepared.mapping is not None
    assert fixed_blk._prepared.mapping[4] is None

    # Verify compute_data_diagonal is called 0 times during evaluation when mass is fixed.
    diag_calls = []

    def forbid_compute_data_diagonal(*args, **kwargs):
        diag_calls.append(1)
        raise AssertionError("compute_data_diagonal must not be called when mass is fixed")

    monkeypatch.setattr(fixed_gmg.sim_obj, "compute_data_diagonal", forbid_compute_data_diagonal)

    lam_batch = jnp.asarray([[-3.0], [-1.0]], dtype=jnp.float32)
    res_fixed = jax.jit(jax.vmap(fixed_gmg.evaluate))(lam_batch)
    res_fixed_diag, diag_fixed = fixed_gmg.evaluate_with_diagnostics(lam_batch[0])
    src_img, lens_img, _ = fixed_gmg.reconstruct_component_images(
        res_fixed_diag.source_pixels, None,
    )
    assert len(diag_calls) == 0
    assert bool(jnp.all(res_fixed.solver_info.converged))
    assert diag_fixed.valid and diag_fixed.evidence_valid
    assert src_img.shape == image.shape and lens_img.shape == image.shape

    # Compare numerically against dynamic-mass GMG at the exact same mass parameter.
    dyn_names = [p.name for p in dynamic_gmg.get_dynamic_params()]
    idx_shift = dyn_names.index("shift_x")
    idx_lam = dyn_names.index("log_lambda_reg")
    dyn_batch = np.zeros((2, 2), dtype=np.float32)
    dyn_batch[:, idx_shift] = 0.05
    dyn_batch[:, idx_lam] = [-3.0, -1.0]
    res_dynamic = jax.jit(jax.vmap(dynamic_gmg.evaluate))(jnp.asarray(dyn_batch))
    assert bool(jnp.all(res_dynamic.solver_info.converged))
    np.testing.assert_allclose(
        np.asarray(res_fixed.log_evidence),
        np.asarray(res_dynamic.log_evidence),
        rtol=1e-5,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(res_fixed.source_pixels),
        np.asarray(res_dynamic.source_pixels),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(res_fixed.model_image),
        np.asarray(res_dynamic.model_image),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "solver_type,envelope",
    [
        pytest.param("pcg", "asinh", id="pcg-asinh"),
        pytest.param("pnpg", "pow1", id="pnpg-pow1"),
        pytest.param("schur_apg", "asinh", id="schur_apg-asinh"),
    ],
)
def test_operator_overflowed_adaptive_scale_rejects_with_penalty_and_nan_grad(
    solver_type, envelope,
):
    """Overflowed/nonfinite scale invalidates operator solve, evidence, and AD gradients."""
    from TinyLensGpu.PhysicalModel import SIE

    with jax.experimental.enable_x64(False):
        image, noise, _, mask, psf = _fixture()
        bbox = (-0.49, 0.49, -0.49, 0.49)
        adapt_image = np.zeros_like(image, dtype=np.float32)
        adapt_image[mask == False] = np.linspace(0.0, 1.0, int(np.sum(~mask)), dtype=np.float32)

        log_lam = ParamU("log_lambda_reg", -3.0)
        log_lam.to_dynamic()
        rho = ParamU("adaptive_reg_rho", 2.0)
        rho.to_dynamic()
        source = PixelizedSourceModel(
            n=6,
            log_lambda_reg=log_lam,
            adaptive_reg_rho=rho,
            adaptive_reg_envelope=envelope,
            regularization_type="second-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        sie = SIE(theta_E=0.35, e1=0.05, e2=0.0, center_x=0.0, center_y=0.0)
        phys = PhysicalModel(lens_mass=[sie], source_light=[source])
        model = PixelizedImageProbModelOperator(
            image.astype(np.float32),
            noise.astype(np.float32),
            psf.astype(np.float32),
            0.2,
            phys,
            mask=mask,
            fixed_source_bbox=bbox,
            adapt_image=adapt_image,
            evidence_logdet="block",
            solver_type=solver_type,
        )
        overflow_point = jnp.asarray([-3.0, 200.0], dtype=jnp.float32)
        res, diag = model.evaluate_with_diagnostics(
            overflow_point, include_components=True, include_effective_dof=True,
        )
        score, grad = jax.jit(jax.value_and_grad(model))(overflow_point)
        assert not bool(res.solver_info.converged)
        assert bool(res.solver_info.failed)
        assert not diag.valid and not diag.evidence_valid
        assert diag.effective_dof_reason == diag.invalid_reason
        np.testing.assert_array_equal(np.asarray(res.source_pixels), 0.0)
        np.testing.assert_array_equal(np.asarray(res.model_image), 0.0)
        np.testing.assert_array_equal(np.asarray(diag.source_image), 0.0)
        assert float(score) == -1.0e10
        assert bool(jnp.all(jnp.isnan(grad)))


@pytest.mark.boundary
def test_projection_resolution_is_a_static_node_count():
    assert PixelizedSourceModel(n=5).adaptive_reg_projection_n == 5
    for invalid in (True, 0, 1, 2.5, "4"):
        with pytest.raises(ValueError, match="adaptive_reg_projection_n"):
            PixelizedSourceModel(n=5, adaptive_reg_projection_n=invalid)


@pytest.mark.integration
@pytest.mark.parametrize("projection_n, interpolation, envelope", [
    (2, "bilinear", "asinh"),
    (5, "bilinear", "pow1"),
    (8, "cubic_hermite", "pow1"),
])
def test_projection_resolution_before_envelope(projection_n, interpolation, envelope):
    from scipy.interpolate import RegularGridInterpolator

    image, noise, reference, mask, psf = _fixture()
    bbox = (-np.float64(0.49), np.float64(0.49)) * 2
    shift = (0.055, -0.065)
    projected, _, _ = _reference_projection(
        image, mask, reference, psf, 0.2, 2, bbox, projection_n, shift, interpolation,
    )
    axis = np.linspace(0, 1, projection_n)
    interpolate = RegularGridInterpolator((axis, axis), projected.reshape((projection_n,) * 2))
    brightness = interpolate(tuple(np.mgrid[0:1:5j, 0:1:5j]))
    expected = _expected_scale(brightness, 1.4, envelope)
    with jax.experimental.enable_x64():
        for backend in _MODEL_TYPES:
            model = _model(
                backend, image, noise, psf, 1.4, shift, mask=mask, nsub=2,
                fixed_source_bbox=bbox, adapt_image=reference, interpolation=interpolation,
                projection_n=projection_n, envelope=envelope,
            )
            result, diagnostics = model.evaluate_with_diagnostics()
            assert result.source_pixels.size == 25
            np.testing.assert_allclose(
                diagnostics.regularization_scale.reshape(5, 5), expected, rtol=1e-9,
            )
