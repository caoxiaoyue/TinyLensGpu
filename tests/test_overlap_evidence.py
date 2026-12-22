"""Independent exact-window references for pixelized operator evidence."""

from itertools import combinations
from math import prod
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls
from scipy.signal import convolve2d

from TinyLensGpu.Inference.build_likelihood import (
    default_vectorized_chunk_size,
    make_likelihood,
)
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
    adaptive_reg_scale,
)
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import (
    GaussianEllipse,
    PhysicalModel,
    PixelizedSourceModel,
    SIE,
    SersicEllipse,
)
from TinyLensGpu.utils.inversion._reg_stencils import make_1d_reg_factor_f64
from TinyLensGpu.utils.inversion.regularization import RegData
from tests.test_adapt_image import _Translation, _reference_projection
from tests.test_pixelized_interpolation_evidence import _evidence, _logdet


@pytest.mark.integration
def test_single_overlap_window_scores_the_complete_small_source():
    with jax.experimental.enable_x64():
        n, dpix, nsub, strength = 2, 0.25, 2, 0.4
        bbox = tuple(np.float64(v) for v in (-0.5, 0.5, -0.5, 0.5))
        y, x = np.indices((5, 5))
        image = 0.3 + 0.07 * np.cos(x + 2 * y)
        noise = 0.06 + 0.004 * x + 0.003 * y
        mask = (x == 2) & (y == 1)
        psf = np.array([[0.0, 0.04, 0.0], [0.09, 0.65, 0.12], [0.06, 0.04, 0.0]])
        _, _, design = _reference_projection(
            image, mask, image, psf, dpix, nsub, bbox, n, (0.0, 0.0),
        )
        # On the smallest grid symmetric second-order combines boundary and inner difference rows.
        difference = make_1d_reg_factor_f64(n, "second-order")
        axis_precision = difference.T @ difference
        prior = strength * (
            np.kron(np.eye(n), axis_precision) + np.kron(axis_precision, np.eye(n))
        )
        data, sigma = image[~mask], noise[~mask]
        white_design = design / sigma[:, None]
        posterior = white_design.T @ white_design + prior
        expected_source = np.linalg.solve(posterior, white_design.T @ (data / sigma))
        prediction = design @ expected_source
        loss = 0.5 * (
            np.sum(((data - prediction) / sigma) ** 2) + expected_source @ prior @ expected_source
        )

        source = PixelizedSourceModel(
            n, log_lambda_reg=np.log(strength), regularization_type="second-order",
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        physical = PhysicalModel(lens_mass=[], source_light=[source])
        options = dict(mask=mask, nsub=nsub, fixed_source_bbox=bbox, block_size=1)
        fit = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, physical, **options, evidence_logdet="overlap",
        )
        default_fit = PixelizedImageProbModelOperator(
            image, noise, psf, dpix, physical, **options,
        )
        fit.pcg_rtol = default_fit.pcg_rtol = 1e-12
        result, diagnostics = fit.evaluate_with_diagnostics()
        default_res, default_diag = default_fit.evaluate_with_diagnostics()

        assert diagnostics.evidence_logdet == "overlap"
        assert default_diag.evidence_logdet == "slq"
        np.testing.assert_allclose(result.source_pixels, default_res.source_pixels, atol=1e-12)
        np.testing.assert_allclose(result.model_image, default_res.model_image, atol=1e-12)
        np.testing.assert_allclose(result.log_evidence, default_res.log_evidence, atol=1e-12)
        assert fit.evidence_block_size == 10
        assert result.solver_info.converged
        np.testing.assert_allclose(result.source_pixels, expected_source, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            result.log_evidence, _evidence(loss, sigma, _logdet(prior), _logdet(posterior)),
            atol=1e-10, rtol=0,
        )


def _finite_difference_prior(scale, order):
    """Build unit-spacing symmetric congruence prior D Q0_sym D (or diag(d^2) at 0th order)."""
    n = scale.shape[0]
    d = scale.ravel()
    if order == 0:
        return np.diag(d * d)
    reg_type = ("zero-order", "first-order", "second-order")[order]
    factor = make_1d_reg_factor_f64(n, reg_type)
    axis_precision = factor.T @ factor
    q0 = np.kron(np.eye(n), axis_precision) + np.kron(axis_precision, np.eye(n))
    return d[:, None] * q0 * d[None, :]


def _reference_overlap_ratio(prior, posterior, n, tile):
    """Apply inclusion-exclusion directly to intersections of maximal windows."""
    nodes = np.arange(n**2).reshape(n, n)
    starts = range(0, n - tile, tile)
    windows = [
        set(nodes[y:y + 2 * tile, x:x + 2 * tile].ravel())
        for y in starts for x in starts
    ]
    ratio = 0.0
    for count in range(1, len(windows) + 1):
        for subset in combinations(windows, count):
            overlap = sorted(set.intersection(*subset))
            if overlap:
                indices = np.ix_(overlap, overlap)
                ratio += (-1)**(count + 1) * (
                    _logdet(posterior[indices]) - _logdet(prior[indices])
                )
    return ratio


@pytest.mark.integration
@pytest.mark.parametrize(
    "order,interpolation,envelope",
    [
        pytest.param(0, "bilinear", "asinh", id="0-bilinear-asinh"),
        pytest.param(1, "cubic_hermite", "pow1", id="1-hermite-pow1"),
        pytest.param(2, "cubic_hermite", "asinh", id="2-hermite-asinh"),
    ],
)
def test_overlap_score_uses_exact_partial_windows_on_the_block_solution(order, interpolation, envelope):
    with jax.experimental.enable_x64():
        n, tile, dpix, nsub, strength, rho = 5, 2, 0.25, 2, 0.4, 1.1
        bbox = tuple(np.float64(v) for v in (-1.5, 1.5, -1.5, 1.5))
        y, x = np.indices((11, 11))
        image = 0.3 + 0.07 * np.cos(x + 2 * y)
        reference = 0.2 + 0.6 * np.cos(x / 3 + 0.7 * y)
        noise = 0.06 + 0.004 * x + 0.003 * y
        # Exercise both cutout edges in y and a cropped FFT canvas in x.
        mask = (x < 3) | (x > 7) | ((x == 4) & (y == 5))
        psf = np.array([[0.0, 0.04, 0.0], [0.09, 0.65, 0.12], [0.06, 0.04, 0.0]])
        brightness, _, design = _reference_projection(
            image, mask, reference, psf, dpix, nsub, bbox, n, (0.0, 0.0), interpolation,
        )
        scale = np.asarray(
            adaptive_reg_scale(
                jnp.asarray(brightness, dtype=jnp.float64), rho, envelope=envelope,
            ),
            dtype=np.float64,
        ).reshape(n, n)
        prior = strength * _finite_difference_prior(scale, order)
        data, sigma = image[~mask], noise[~mask]
        white_design = design / sigma[:, None]
        posterior = white_design.T @ white_design + prior
        ratio = _reference_overlap_ratio(prior, posterior, n, tile)
        assert abs(ratio - (_logdet(posterior) - _logdet(prior))) > 0.01

        def fit(mode):
            source = PixelizedSourceModel(
                n, log_lambda_reg=np.log(strength),
                regularization_type=("zero-order", "first-order", "second-order")[order],
                interpolation=interpolation, adaptive_reg_rho=rho,
                adaptive_reg_envelope=envelope,
                regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
            )
            model = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, PhysicalModel(lens_mass=[], source_light=[source]),
                mask=mask, nsub=nsub, fixed_source_bbox=bbox, adapt_image=reference,
                block_size=3, preconditioner_type="block",
                evidence_logdet=mode, evidence_block_size=tile,
            )
            model.pcg_rtol = 1e-13
            return model.evaluate()

        overlap, block = fit("overlap"), fit("block")
        assert overlap.solver_info.converged and block.solver_info.converged
        np.testing.assert_allclose(overlap.source_pixels, block.source_pixels, atol=1e-12, rtol=0)
        np.testing.assert_allclose(overlap.model_image, block.model_image, atol=1e-12, rtol=0)
        pixels = np.asarray(overlap.source_pixels)
        prediction = design @ pixels
        np.testing.assert_allclose(overlap.model_image[~mask], prediction, atol=1e-12, rtol=0)
        loss = 0.5 * (np.sum(((data - prediction) / sigma) ** 2) + pixels @ prior @ pixels)
        np.testing.assert_allclose(
            overlap.log_evidence, _evidence(loss, sigma, 0, ratio), atol=1e-10, rtol=0,
        )


@pytest.fixture
def overlap_workspace_problem():
    n, tile, size = 11, 3, 13
    y, x = np.indices((size, size))
    image = np.full((size, size), 0.3, dtype=np.float32)
    noise = np.full_like(image, 0.08)
    mask = (x < 3) | (x > 8) | (y < 3) | (y > 9) | ((x == 5) & (y == 5))
    psf = np.array([[0.0, 0.04, 0.0], [0.09, 0.65, 0.12], [0.06, 0.04, 0.0]], dtype=np.float32)
    reference = (0.2 + 0.6 * np.cos(x / 3 + 0.7 * y)).astype(image.dtype)
    shift = ParamU("shift_x", 0.01)
    shift.to_dynamic()
    physical = PhysicalModel(
        lens_mass=[_Translation(shift, 0.0)],
        source_light=[PixelizedSourceModel(
            n, log_lambda_reg=-1.3, adaptive_reg_rho=0.7, interpolation="cubic_hermite",
            regularization_type="second-order", regularization_geometry="pixel",
            adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )],
    )
    model = PixelizedImageProbModelOperator(
        image, noise, psf, 0.125, physical, mask=mask, nsub=2,
        fixed_source_bbox=(-0.625, 0.625, -0.625, 0.625), adapt_image=reference,
        block_size=3, evidence_logdet="overlap", evidence_block_size=tile,
    )
    return model, image, mask, n, tile


def _real_ir_shapes(lowered):
    return {
        tuple(int(axis) for axis in dims.rstrip("x").split("x"))
        for dims in re.findall(r"tensor<((?:[1-9]\d*x)+)(?:f\d+|complex<)", lowered.as_text())
    }


@pytest.mark.integration
@pytest.mark.parametrize("differentiate", [False, True], ids=["score", "score-and-gradient"])
def test_overlap_compiled_score_keeps_only_window_sized_design_panels(
    overlap_workspace_problem, differentiate,
):
    model, image, mask, n, tile = overlap_workspace_problem
    theta = jnp.array([0.013], dtype=jnp.float32)
    evaluate = jax.value_and_grad(model) if differentiate else model
    lowered = jax.jit(evaluate).lower(theta)
    output = lowered.compile()(theta)
    if differentiate:
        score, gradient = output
        assert np.all(np.isfinite(gradient))
    else:
        score = output
    assert np.isfinite(score) and score > -1e10

    # Audit the public score's allocation shapes on the small full-color grid (p == n).
    native, active, source = image.size, int(np.count_nonzero(~mask)), n**2
    render = model.sim_obj.psf_response.n_render
    forbidden = {
        (native, native), (active, active), (source, source),
        tuple(sorted((active, render))),
        tuple(sorted((native, source))),
    }
    forbidden_sizes = {prod(shape) for shape in forbidden}
    shapes = _real_ir_shapes(lowered)
    window = (2 * tile)**2
    n_max_windows = (n // tile - 1) ** 2
    assert max(prod(shape[:-2]) for shape in shapes if shape[-2:] == (window, window)) == n_max_windows
    assert not any(
        prod(shape) in forbidden_sizes
        or any(tuple(sorted(pair)) in forbidden for pair in combinations(shape, 2))
        for shape in shapes
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "chunk_size,n_points,expected_width",
    [
        (None, 11, 8),
        pytest.param(None, 5, 5, marks=pytest.mark.slow),
        pytest.param(1, 5, 1, marks=pytest.mark.slow),
        pytest.param(2, 5, 2, marks=pytest.mark.slow),
        pytest.param(4, 11, 4, marks=pytest.mark.slow),
    ],
)
def test_overlap_sampler_preserves_batch_shape_with_bounded_chunks(
    overlap_workspace_problem, chunk_size, n_points, expected_width,
):
    model, _, _, n, tile = overlap_workspace_problem
    assert default_vectorized_chunk_size(model) == 8
    likelihood = make_likelihood(model, vectorized=True, vectorized_chunk_size=chunk_size)
    points = jnp.linspace(0.007, 0.019, n_points, dtype=jnp.float32)[:, None]
    lowered = jax.jit(likelihood).lower(points)

    # Count how many maximal window curvatures are assembled at once across the chunk.
    window = (2 * tile)**2
    n_max_windows = (n // tile - 1) ** 2
    assert max(
        prod(shape[:-2]) for shape in _real_ir_shapes(lowered) if shape[-2:] == (window, window)
    ) == expected_width * n_max_windows

    actual = np.asarray(lowered.compile()(points))
    expected = [likelihood(point) for point in points]
    assert actual.shape == (n_points,)
    assert all(isinstance(score, float) for score in expected)
    assert np.all(actual > -1e10)
    np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=0)


def _joint_problem(
    order=1,
    solver="pcg",
    mode="overlap",
    *,
    n=3,
    tile=10,
    warm_start=False,
    strength=0.025,
    lens_strength=0.001,
    preconditioner_type="gmg",
):
    size, dpix, nsub = 7, 0.125, 2
    rho = 1.2
    bbox = tuple(np.float64(value) for value in (-0.375, 0.375, -0.375, 0.375))
    y, x = np.indices((size, size))
    mask = ((x == 0) & (y == 0)) | ((x == 3) & (y == 5))
    psf = np.array([[0., 0.04, 0.], [0.09, 0.65, 0.12], [0.06, 0.04, 0.]])
    image = np.zeros_like(x, dtype=np.float64)
    noise = 0.05 + 0.003 * x + 0.002 * y
    reference = 0.2 + 0.6 * np.cos(x / 3 + 0.7 * y)
    brightness, _, source_design = _reference_projection(
        image, mask, reference, psf, dpix, nsub, bbox, n, (0.0, 0.0), "cubic_hermite",
    )
    scale = np.asarray(
        adaptive_reg_scale(jnp.asarray(brightness, dtype=jnp.float64), rho),
        dtype=np.float64,
    ).reshape(n, n)
    source_prior = strength * _finite_difference_prior(scale, order)

    y_sub, x_sub = (np.indices((size * nsub, size * nsub)) + 0.5) * dpix / nsub - size * dpix / 2
    lens_bases, lens_columns = [], []
    for width, cx, cy in ((0.18, 0.015, -0.025), (0.24, -0.035, 0.04)):
        lens = GaussianEllipse(flux=1.0, sigma=width, e1=0., e2=0., center_x=cx, center_y=cy)
        lens.flux.to_static(1.0)
        lens_bases.append(lens)
        profile = np.exp(-((x_sub - cx)**2 + (y_sub - cy)**2) / (2 * width**2))
        native = profile.reshape(size, nsub, size, nsub).mean(axis=(1, 3))
        lens_columns.append(convolve2d(native, psf, mode="same")[~mask] / (2 * np.pi * width**2))

    design = np.column_stack((source_design, *lens_columns))
    prior = np.zeros((design.shape[1], design.shape[1]))
    prior[:n**2, :n**2] = source_prior
    prior[n**2:, n**2:] = lens_strength * np.eye(len(lens_bases))
    source = PixelizedSourceModel(
        n, log_lambda_reg=np.log(strength), adaptive_reg_rho=rho, interpolation="cubic_hermite",
        regularization_type=("zero-order", "first-order", "second-order")[order],
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    initial = position = None
    if warm_start:
        # Construct an observation with a known, nonzero MAP initial point.
        # The primary solve can start converged even with zero iterations.
        initial = np.linspace(0.1, 0.6, n**2)
        white = design / noise[~mask, None]
        gram = white.T @ white
        rhs = (gram + prior) @ np.r_[initial, 0., 0.]
        image[~mask] = noise[~mask] * (white @ np.linalg.solve(gram, rhs))
        source.log_lambda_reg.to_dynamic()
        position = dict(
            positions=[(-0.1, 0.), (0.1, 0.)],
            threshold_arcsec=0.05,
            min_log_like=-100.,
        )
    else:
        image[~mask] = design @ np.r_[np.linspace(-0.3, 0.8, n**2), 0.18, 0.43]
    physical = PhysicalModel(lens_mass=[], source_light=[source], lens_light=lens_bases)
    evidence = {} if mode is None else {"evidence_logdet": mode}
    model = PixelizedImageProbModelOperator(
        image, noise, psf, dpix, physical, mask=mask, nsub=nsub,
        fixed_source_bbox=bbox, adapt_image=reference, block_size=1,
        preconditioner_type=preconditioner_type,
        lens_light_regularization=lens_strength, solver_type=solver, evidence_mode="joint",
        pnpg_max_iter=3000, pnpg_rtol=1e-8, initial_source=initial,
        evidence_block_size=tile, position_likelihood=position, **evidence,
    )
    model.pcg_rtol = 1e-12
    return model, prior, design, image[~mask], noise[~mask], mask


@pytest.mark.integration
@pytest.mark.parametrize(
    "order,n,tile,solver",
    [
        (0, 2, 10, "pcg"),
        pytest.param(1, 3, 10, "pcg", marks=pytest.mark.slow),
        (1, 5, 2, "pcg"),
        (2, 3, 1, "pnpg"),
    ],
)
def test_joint_overlap_scores_physical_curvature_on_the_primary_solution(order, n, tile, solver):
    with jax.experimental.enable_x64():
        model, prior, design, data, sigma, mask = _joint_problem(order, solver, n=n, tile=tile)
        result, diagnostics = model.evaluate_with_diagnostics()
        assert result.solver_info.converged and diagnostics.valid
        assert diagnostics.evidence_valid and diagnostics.evidence_invalid_reason is None
        assert diagnostics.evidence_logdet == "overlap"
        coefficients = np.r_[result.source_pixels, result.lens_amplitudes]
        white = design / sigma[:, None]
        posterior = white.T @ white + prior
        if solver == "pnpg":
            augmented = np.vstack((white, np.linalg.cholesky(prior).T))
            expected_coefficients, _ = nnls(augmented, np.r_[data / sigma, np.zeros(len(prior))])
            assert np.any(coefficients == 0)
        else:
            expected_coefficients = np.linalg.solve(posterior, white.T @ (data / sigma))
        np.testing.assert_allclose(
            coefficients, expected_coefficients, atol=2e-6 if solver == "pnpg" else 1e-9, rtol=0,
        )

        block_model, *_ = _joint_problem(order, solver, "block", n=n, tile=tile)
        block = block_model.evaluate()
        np.testing.assert_allclose(
            coefficients, np.r_[block.source_pixels, block.lens_amplitudes], atol=2e-10, rtol=0,
        )
        prediction = design @ coefficients
        np.testing.assert_allclose(result.model_image[~mask], prediction, atol=1e-10, rtol=0)
        loss = 0.5 * (np.sum(((data - prediction) / sigma) ** 2) + coefficients @ prior @ coefficients)
        if n <= 2 * tile:
            ratio = _logdet(posterior) - _logdet(prior)
        else:
            split = n**2
            source_posterior = posterior[:split, :split]
            cross = posterior[:split, split:]
            schur = posterior[split:, split:] - cross.T @ np.linalg.solve(source_posterior, cross)
            ratio = (
                _reference_overlap_ratio(prior[:split, :split], source_posterior, n, tile)
                + _logdet(schur) - _logdet(prior[split:, split:])
            )
        np.testing.assert_allclose(
            result.log_evidence, _evidence(loss, sigma, 0, ratio), atol=1e-10, rtol=0,
        )


@pytest.mark.unit
def test_joint_overlap_enforces_unit_lens_light_bases_and_positive_regularization():
    size, n = 7, 3
    y, x = np.indices((size, size))
    image = np.full((size, size), 0.2, dtype=np.float32)
    noise = np.full((size, size), 0.05, dtype=np.float32)
    psf = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    bbox = (-0.375, 0.375, -0.375, 0.375)

    def _source():
        return PixelizedSourceModel(
            n=n, log_lambda_reg=-2.0,
            regularization_type="second-order", regularization_geometry="pixel",
            adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )

    sersic_bad_val = SersicEllipse(
        R_sersic=0.3, n_sersic=2.0, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0, Ie=2.0,
    )
    sersic_bad_val.Ie.to_static(2.0)
    with pytest.raises(ValueError, match="must equal 1.0"):
        PixelizedImageProbModelOperator(
            image, noise, psf, 0.125,
            PhysicalModel(lens_mass=[], source_light=[_source()], lens_light=[sersic_bad_val]),
            fixed_source_bbox=bbox, evidence_logdet="overlap",
        )

    gauss_bad_val = GaussianEllipse(
        flux=0.5, sigma=0.2, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0,
    )
    gauss_bad_val.flux.to_static(0.5)
    with pytest.raises(ValueError, match="must equal 1.0"):
        PixelizedImageProbModelOperator(
            image, noise, psf, 0.125,
            PhysicalModel(lens_mass=[], source_light=[_source()], lens_light=[gauss_bad_val]),
            fixed_source_bbox=bbox, evidence_logdet="overlap",
        )

    sersic_dyn = SersicEllipse(
        R_sersic=0.3, n_sersic=2.0, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0, Ie=1.0,
    )
    sersic_dyn.Ie.to_dynamic()
    with pytest.raises(ValueError, match="must be static"):
        PixelizedImageProbModelOperator(
            image, noise, psf, 0.125,
            PhysicalModel(lens_mass=[], source_light=[_source()], lens_light=[sersic_dyn]),
            fixed_source_bbox=bbox, evidence_logdet="overlap",
        )

    for bad_reg in (0.0, -1e-6, float("nan"), float("inf")):
        sersic_ok = SersicEllipse(
            R_sersic=0.3, n_sersic=2.0, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0, Ie=1.0,
        )
        sersic_ok.Ie.to_static(1.0)
        with pytest.raises(ValueError, match="finite and positive"):
            PixelizedImageProbModelOperator(
                image, noise, psf, 0.125,
                PhysicalModel(lens_mass=[], source_light=[_source()], lens_light=[sersic_ok]),
                fixed_source_bbox=bbox, evidence_logdet="overlap",
                lens_light_regularization=bad_reg,
            )


@pytest.mark.integration
def test_joint_overlap_exact_qr_schur_uses_physical_cross_block_under_damped_preconditioner(
    monkeypatch,
):
    with jax.experimental.enable_x64():
        n, tile = 5, 2
        model, prior, design, data, sigma, mask = _joint_problem(
            order=1,
            solver="pcg",
            mode="overlap",
            n=n,
            tile=tile,
            strength=1e-6,
            lens_strength=1e-6,
            preconditioner_type="block",
        )
        model.pcg_max_iter = 4000
        seen_cross = []
        orig_build_schur = model._build_block_schur_preconditioner

        def spy_build_schur(*args, **kwargs):
            precond, physical_cross = orig_build_schur(*args, **kwargs)
            seen_cross.append((np.asarray(precond.cross), np.asarray(physical_cross)))
            return precond, physical_cross

        monkeypatch.setattr(model, "_build_block_schur_preconditioner", spy_build_schur)
        result, diagnostics = model.evaluate_with_diagnostics()
        assert result.solver_info.converged and diagnostics.valid
        assert diagnostics.evidence_valid
        assert len(seen_cross) == 1
        damped_cross, physical_cross = seen_cross[0]
        assert np.max(np.abs(damped_cross)) < 0.99 * np.max(np.abs(physical_cross))

        coefficients = np.r_[result.source_pixels, result.lens_amplitudes]
        white = design / sigma[:, None]
        posterior = white.T @ white + prior
        prediction = design @ coefficients
        loss = 0.5 * (np.sum(((data - prediction) / sigma) ** 2) + coefficients @ prior @ coefficients)
        split = n**2
        source_posterior = posterior[:split, :split]
        cross = posterior[:split, split:]
        schur = posterior[split:, split:] - cross.T @ np.linalg.solve(source_posterior, cross)
        ratio = (
            _reference_overlap_ratio(prior[:split, :split], source_posterior, n, tile)
            + _logdet(schur) - _logdet(prior[split:, split:])
        )
        np.testing.assert_allclose(
            result.log_evidence, _evidence(loss, sigma, 0, ratio), atol=1e-10, rtol=0,
        )


@pytest.mark.integration
def test_joint_operator_default_matches_explicit_slq():
    with jax.experimental.enable_x64():
        default, *_ = _joint_problem(mode=None)
        explicit, *_ = _joint_problem(mode="slq")
        result, diagnostics = default.evaluate_with_diagnostics()
        reference = explicit.evaluate()

        assert diagnostics.valid and diagnostics.evidence_valid
        assert diagnostics.evidence_logdet == "slq"
        for field in ("log_evidence", "model_image", "source_pixels", "lens_amplitudes"):
            np.testing.assert_allclose(
                getattr(result, field), getattr(reference, field), atol=2e-10, rtol=0,
            )


@pytest.mark.integration
def test_joint_overlap_distinguishes_auxiliary_failure_from_primary_failure():
    with jax.experimental.enable_x64():
        model, *_ = _joint_problem(warm_start=True)
        model.pcg_max_iter = 0
        theta = model.get_values("flat")
        result, diagnostics = model.evaluate_with_diagnostics(theta, include_components=True)
        assert result.solver_info.converged and diagnostics.valid
        assert diagnostics.invalid_reason is None
        assert diagnostics.evidence_valid is False
        assert "auxiliary source-curvature solve" in diagnostics.evidence_invalid_reason
        assert result.log_evidence == -1e10
        assert diagnostics.position.penalty < 0
        assert np.any(result.model_image != 0)
        np.testing.assert_allclose(
            result.model_image, diagnostics.source_image + diagnostics.lens_light_image,
            atol=1e-12, rtol=0,
        )
        value_and_grad = jax.jit(jax.value_and_grad(model))
        score, gradient = value_and_grad(theta)
        assert score == -1e10
        assert np.all(np.isnan(gradient))

        result, diagnostics = model.evaluate_with_diagnostics(theta + 0.1)
        assert not result.solver_info.converged and not diagnostics.valid
        assert diagnostics.evidence_valid is False
        assert "primary reconstruction" in diagnostics.evidence_invalid_reason
        assert result.log_evidence == -1e10 + diagnostics.position.penalty
        assert np.all(result.model_image == 0)
        assert np.all(result.source_pixels == 0)
        assert np.all(result.lens_amplitudes == 0)
        score, gradient = value_and_grad(theta + 0.1)
        assert score == result.log_evidence
        assert np.all(np.isnan(gradient))


@pytest.mark.integration
def test_joint_overlap_reconstruction_uses_one_primary_solve_and_skips_score_work(monkeypatch):
    with jax.experimental.enable_x64():
        model, *_ = _joint_problem()
        solve = model._solve_source
        calls = []

        def counted_solve(*args, **kwargs):
            calls.append(None)
            return solve(*args, **kwargs)

        monkeypatch.setattr(model, "_solve_source", counted_solve)
        result, diagnostics = model.evaluate_with_diagnostics(include_components=True)
        assert len(calls) == 1
        assert diagnostics.valid and diagnostics.evidence_valid

        def unexpected(*args, **kwargs):
            raise AssertionError("reconstruction requested score-only work")

        monkeypatch.setattr(model, "_overlap_logdet", unexpected)
        monkeypatch.setattr(model, "_logdet_lens_schur", unexpected)
        image, source, lens = model.forward_model(return_components=True)
        assert len(calls) == 2
        np.testing.assert_allclose(image, result.model_image, atol=2e-10, rtol=0)
        np.testing.assert_allclose(source, result.source_pixels, atol=2e-10, rtol=0)
        np.testing.assert_allclose(lens, result.lens_amplitudes, atol=2e-10, rtol=0)


def _gaussian_psf(dpix: float, sigma_arcsec: float, size: int, *, asymmetric: bool = False) -> np.ndarray:
    ax = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    if asymmetric:
        xx = xx - 0.25 * dpix
        yy = yy + 0.15 * dpix
    psf = np.exp(-0.5 * (xx**2 + yy**2) / sigma_arcsec**2)
    psf /= psf.sum()
    return psf.astype(np.float32)


def _build_chromatic_problem(
    *,
    source_n: int = 27,
    tile: int = 4,
    size: int = 29,
    dpix: float = 0.05,
    nsub: int = 2,
    mask_radius: float = 0.72,
    psf_sigma: float = 0.035,
    psf_size: int = 5,
    asymmetric_psf: bool = True,
    reg_type: str = "first-order",
    interpolation: str = "cubic_hermite",
    adaptive_rho: float = 0.0,
    envelope: str = "asinh",
    dynamic_mass: bool = True,
    dynamic_lambda: bool = True,
    dynamic_rho: bool = False,
    fixed_bbox: tuple[float, float, float, float] | None = (-0.5, 0.5, -0.5, 0.5),
    solver_block_size: int = 10,
    shift_init: float | None = 0.02,
    position_likelihood: dict | None = None,
    lens_light: tuple | list = (),
    lens_light_regularization: float = 1e-3,
    dtype=np.float32,
):
    coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    mask = np.hypot(xx, yy) > mask_radius
    psf = _gaussian_psf(dpix, psf_sigma, psf_size, asymmetric=asymmetric_psf).astype(dtype)
    true_src = np.exp(-0.5 * ((xx - 0.04) ** 2 + (yy + 0.03) ** 2) / 0.18**2)
    image = (0.1 + true_src + 0.03 * np.cos(2.0 * xx - yy)).astype(dtype)
    noise = (0.05 + 0.005 * np.hypot(xx, yy)).astype(dtype)
    reference = (0.2 + true_src).astype(dtype)

    shift_x = ParamU("shift_x", shift_init)
    if dynamic_mass:
        shift_x.to_dynamic()
    else:
        shift_x.to_static(0.02 if shift_init is None else shift_init)
    log_lam = ParamU("log_lambda_reg", -2.5)
    if dynamic_lambda:
        log_lam.to_dynamic()
    else:
        log_lam.to_static(-2.5)
    if dynamic_rho:
        rho_param = ParamU("adaptive_reg_rho", adaptive_rho, prior_settings=[0.0, 3.0], limits=[0.0, 3.0])
        rho_param.to_dynamic()
    else:
        rho_param = adaptive_rho

    source = PixelizedSourceModel(
        source_n,
        log_lambda_reg=log_lam,
        regularization_type=reg_type,
        interpolation=interpolation,
        adaptive_reg_rho=rho_param,
        adaptive_reg_envelope=envelope,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    physical = PhysicalModel(
        lens_mass=[_Translation(shift_x, -0.015)],
        source_light=[source],
        lens_light=list(lens_light),
    )
    return PixelizedImageProbModelOperator(
        image,
        noise,
        psf,
        dtype(dpix),
        physical,
        mask=mask,
        nsub=nsub,
        fixed_source_bbox=(
            None if fixed_bbox is None else tuple(dtype(v) for v in fixed_bbox)
        ),
        adapt_image=reference if (dynamic_rho or adaptive_rho > 0.0) else None,
        block_size=solver_block_size,
        lens_light_regularization=lens_light_regularization,
        position_likelihood=position_likelihood,
        evidence_logdet="overlap",
        evidence_block_size=tile,
    )


@pytest.mark.integration
def test_overlap_regime_selection_and_physics_scaled_calibration():
    # Regime 1: n <= 2 * tile
    m_single = _build_chromatic_problem(source_n=8, tile=4, size=15, mask_radius=0.35)
    assert m_single._overlap_logdet._windows == ()

    # Regime 2: n > 2 * tile and auto-calibrated color_stride >= n -> unmasked full-color
    m_full_color = _build_chromatic_problem(source_n=11, tile=3, size=15, mask_radius=0.35)
    assert m_full_color._overlap_logdet._windows != ()
    assert m_full_color._overlap_logdet._unmasked is True
    assert m_full_color._overlap_logdet._color_stride == 11

    # Regime 3: large grids (40x40 tile=5, 80x80 tile=10 narrow & wide PSFs)
    m_40 = _build_chromatic_problem(
        source_n=40, tile=5, size=25, dpix=0.05, mask_radius=0.55,
        psf_sigma=0.05, psf_size=15, asymmetric_psf=False,
        fixed_bbox=(-0.3, 0.5, -0.3, 0.5), solver_block_size=9,
    )
    m_80_narrow = _build_chromatic_problem(
        source_n=80, tile=10, size=25, dpix=0.05, mask_radius=0.55,
        psf_sigma=0.05, psf_size=15, asymmetric_psf=False,
        fixed_bbox=(-0.3, 0.5, -0.3, 0.5), solver_block_size=7,
    )
    m_80_wide = _build_chromatic_problem(
        source_n=80, tile=10, size=25, dpix=0.05, mask_radius=0.55,
        psf_sigma=0.15, psf_size=15, asymmetric_psf=False,
        fixed_bbox=(-0.3, 0.5, -0.3, 0.5), solver_block_size=7,
    )
    for model, n_src, tile in ((m_40, 40, 5), (m_80_narrow, 80, 10), (m_80_wide, 80, 10)):
        ov = model._overlap_logdet
        assert ov._unmasked is False
        assert ov._color_stride < n_src
        assert ov._color_stride**2 < 0.35 * n_src**2
        assert model.evidence_block_size == tile
        assert ov._tile == tile

    # Physics scaling: finer source grid and wider PSF increase source-cell halo / stride.
    assert m_80_narrow._overlap_logdet._r_out > m_40._overlap_logdet._r_out
    assert m_80_wide._overlap_logdet._r_out > m_80_narrow._overlap_logdet._r_out
    assert m_80_wide._overlap_logdet._color_stride >= m_80_narrow._overlap_logdet._color_stride

    # Inferred bbox models (initialized and uninitialized dynamic mass) auto-calibrate cleanly.
    m_inferred = _build_chromatic_problem(source_n=32, tile=4, fixed_bbox=None, shift_init=0.02)
    assert m_inferred._overlap_logdet._color_stride < 32
    m_uninit = _build_chromatic_problem(source_n=32, tile=4, fixed_bbox=None, shift_init=None)
    assert m_uninit._overlap_logdet._color_stride < 32


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("reg_type,interpolation", [
    ("zero-order", "bilinear"),
    ("first-order", "cubic_hermite"),
    ("second-order", "cubic_hermite"),
])
def test_chromatic_overlap_supports_partial_edge_tiles_priors_and_adaptive_reg(
    reg_type, interpolation,
):
    with jax.experimental.enable_x64():
        # n=27, tile=4 has partial edge tiles across all 4 shape groups and n_fit > 512 -> compact_gemm.
        m_pix = _build_chromatic_problem(
            source_n=27, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type=reg_type, interpolation=interpolation,
            adaptive_rho=0.8, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        ov = m_pix._overlap_logdet
        assert ov._unmasked is False and ov._color_stride < 27
        assert len(ov._windows) == 4
        assert ov._assembly == "compact_gemm"
        m_pix.pcg_max_iter = 2000
        m_pix.pcg_rtol = 1e-11

        res_pix, diag_pix = m_pix.evaluate_with_diagnostics(jnp.asarray([0.5], dtype=jnp.float64))
        assert diag_pix.valid and diag_pix.evidence_valid
        assert np.isfinite(res_pix.log_evidence) and res_pix.log_evidence > -1e10
        # Deterministic across repeated calls
        np.testing.assert_allclose(
            float(m_pix(jnp.asarray([0.5], dtype=jnp.float64))),
            float(res_pix.log_evidence),
            atol=1e-10, rtol=0,
        )

        # Compact GEMM matches masked GEMM exactly in Float64 when unoverflowed.
        m_masked = _build_chromatic_problem(
            source_n=27, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type=reg_type, interpolation=interpolation,
            adaptive_rho=0.8, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        m_masked.pcg_max_iter = 2000
        m_masked.pcg_rtol = 1e-11
        m_masked._overlap_logdet._assembly = "masked_gemm"
        res_masked = m_masked.evaluate(jnp.asarray([0.5], dtype=jnp.float64))
        np.testing.assert_allclose(float(res_pix.log_evidence), float(res_masked.log_evidence), atol=1e-10, rtol=0)

        # Small active fit count (n_fit <= 512) automatically routes to masked_gemm.
        m_small_fit = _build_chromatic_problem(
            source_n=27, tile=4, size=29, mask_radius=0.50, nsub=2,
            reg_type=reg_type, interpolation=interpolation,
            dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        assert m_small_fit.sim_obj.n_active <= 512
        assert m_small_fit._overlap_logdet._assembly == "masked_gemm"
        assert np.isfinite(float(m_small_fit(jnp.asarray([-2.5], dtype=jnp.float64))))


@pytest.mark.integration
def test_chromatic_overlap_tracks_moving_mass_in_jit_and_matches_finite_difference_gradient():
    with jax.experimental.enable_x64():
        model = _build_chromatic_problem(
            source_n=21, tile=3, size=29, mask_radius=0.72, nsub=1,
            reg_type="first-order", interpolation="cubic_hermite",
            dynamic_mass=True, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        assert model._overlap_logdet._unmasked is False
        assert model._overlap_logdet._assembly == "compact_gemm"
        model.pcg_max_iter = 2000
        model.pcg_rtol = 1e-11

        t1 = jnp.asarray([-0.06, -2.5], dtype=jnp.float64)
        t2 = jnp.asarray([0.09, -2.1], dtype=jnp.float64)
        jit_vg = jax.jit(jax.value_and_grad(model))
        s1 = float(jit_vg(t1)[0])
        s2 = float(jit_vg(t2)[0])
        batch_scores = np.asarray(jax.jit(jax.vmap(model))(jnp.stack([t1, t2])))
        np.testing.assert_allclose(batch_scores, [s1, s2], atol=1e-10, rtol=0)

        ref1 = _build_chromatic_problem(
            source_n=21, tile=3, size=29, mask_radius=0.72, nsub=1,
            reg_type="first-order", interpolation="cubic_hermite",
            dynamic_mass=False, dynamic_lambda=False, shift_init=-0.06,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        ref2 = _build_chromatic_problem(
            source_n=21, tile=3, size=29, mask_radius=0.72, nsub=1,
            reg_type="first-order", interpolation="cubic_hermite",
            dynamic_mass=False, dynamic_lambda=False, shift_init=0.09,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        ref1.pcg_max_iter = ref2.pcg_max_iter = 2000
        ref1.pcg_rtol = ref2.pcg_rtol = 1e-11
        ref1.source_model.log_lambda_reg.to_static(-2.5)
        ref2.source_model.log_lambda_reg.to_static(-2.1)
        np.testing.assert_allclose(s1, float(ref1()), atol=1e-10, rtol=0)
        np.testing.assert_allclose(s2, float(ref2()), atol=1e-10, rtol=0)
        assert abs(s1 - s2) > 1e-2

        # Smoothness & analytical gradient parity against central finite differences
        theta = jnp.asarray([0.02, -2.5], dtype=jnp.float64)
        val, grad = jit_vg(theta)
        assert np.isfinite(val) and np.all(np.isfinite(grad))
        eps = 1e-5
        fd = np.array([
            (float(jit_vg(theta.at[i].add(eps))[0]) - float(jit_vg(theta.at[i].add(-eps))[0])) / (2.0 * eps)
            for i in range(2)
        ])
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=5e-4, atol=1e-5)


@pytest.mark.integration
def test_chromatic_overlap_fixed_geometry_caches_window_grams_on_large_grid(monkeypatch):
    envelope = "asinh"
    with jax.experimental.enable_x64():
        cached = _build_chromatic_problem(
            source_n=24, tile=4, size=29, mask_radius=0.72, nsub=1,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, envelope=envelope, dynamic_mass=False, dynamic_lambda=True, dynamic_rho=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        assert cached._overlap_logdet._unmasked is False
        assert cached._overlap_logdet._fixed_grams is not None

        reference = _build_chromatic_problem(
            source_n=24, tile=4, size=29, mask_radius=0.72, nsub=1,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, envelope=envelope, dynamic_mass=False, dynamic_lambda=True, dynamic_rho=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        reference._overlap_logdet._fixed_grams = None

        def unexpected(*args, **kwargs):
            raise AssertionError("fixed_geometry re-assembled chromatic window Grams")

        monkeypatch.setattr(cached._overlap_logdet, "_build_color_map_and_forward", unexpected)
        proposals = jnp.asarray([[3.0, 0.2], [4.0, 1.4]], dtype=jnp.float64)
        actual = jax.jit(jax.vmap(cached.evaluate))(proposals)
        expected = jax.jit(jax.vmap(reference.evaluate))(proposals)
        assert np.all(actual.solver_info.converged)
        np.testing.assert_allclose(actual.log_evidence, expected.log_evidence, atol=1e-10, rtol=0)


@pytest.mark.integration
@pytest.mark.parametrize(
    "fixed_geometry",
    [
        pytest.param(False, id="moving-mass"),
        pytest.param(True, id="fixed-geometry", marks=pytest.mark.slow),
    ],
)
def test_chromatic_overlap_runtime_overflow_marks_evidence_invalid_and_isolates_reconstruction(
    fixed_geometry,
):
    position = dict(
        positions=[(-0.1, 0.0), (0.1, 0.0)],
        threshold_arcsec=0.05,
        min_log_like=-100.0,
    )
    model = _build_chromatic_problem(
        source_n=21, tile=3, size=29, mask_radius=0.72, nsub=1,
        reg_type="first-order", interpolation="cubic_hermite",
        dynamic_mass=not fixed_geometry, dynamic_lambda=True,
        fixed_bbox=(-0.5, 0.5, -0.5, 0.5),
        position_likelihood=position,
        dtype=np.float32,
    )
    model._overlap_logdet._assembly = "compact_gemm"
    model._overlap_logdet._compact_k = 4

    theta = jnp.asarray(
        [4.0] if fixed_geometry else [0.02, 4.0],
        dtype=jnp.float32,
    )
    result, diagnostics = model.evaluate_with_diagnostics(theta, include_components=True)
    assert result.solver_info.converged and diagnostics.valid
    assert diagnostics.invalid_reason is None
    assert diagnostics.evidence_valid is False
    assert "overflow" in diagnostics.evidence_invalid_reason.lower()
    assert result.log_evidence == -1e10
    assert np.isfinite(result.model_image).all() and np.any(result.model_image != 0)
    assert np.isfinite(result.source_pixels).all() and np.any(result.source_pixels != 0)
    fwd_img, fwd_src = model.forward_model(theta, return_source=True)
    np.testing.assert_allclose(result.model_image, fwd_img, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(result.source_pixels, fwd_src, atol=1e-5, rtol=1e-5)

    score, grad = jax.jit(jax.value_and_grad(model))(theta)
    assert score == -1e10
    assert np.all(np.isnan(grad))

    # Combined primary solver failure + overflow prioritizes primary failure and zeroes outputs.
    model.pcg_max_iter = 0
    model.pcg_rtol = 0.0
    fail_res, fail_diag = model.evaluate_with_diagnostics(theta)
    assert not fail_res.solver_info.converged and not fail_diag.valid
    assert fail_diag.evidence_valid is False
    assert "primary reconstruction" in fail_diag.evidence_invalid_reason
    assert np.all(fail_res.model_image == 0)
    assert np.all(fail_res.source_pixels == 0)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True], ids=["source-only", "joint"])
@pytest.mark.parametrize("differentiate", [False, True], ids=["score", "score-and-gradient"])
def test_chromatic_overlap_large_grid_compiled_workspace_bounds(joint, differentiate):
    n, tile, size = 40, 5, 31
    lens_light = []
    if joint:
        g1 = GaussianEllipse(
            flux=1.0,
            sigma=ParamU("sigma_ws", 0.25, limits=[0.05, 1.0]),
            e1=0.05,
            e2=-0.02,
            center_x=0.01,
            center_y=-0.01,
        )
        g1.flux.to_static(1.0)
        g1.sigma.to_dynamic()
        g2 = GaussianEllipse(
            flux=1.0,
            sigma=0.45,
            e1=-0.03,
            e2=0.02,
            center_x=-0.02,
            center_y=0.02,
        )
        g2.flux.to_static(1.0)
        lens_light = [g1, g2]

    model = _build_chromatic_problem(
        source_n=n, tile=tile, size=size, dpix=0.05, mask_radius=0.74,
        psf_sigma=0.05, psf_size=5, nsub=2,
        reg_type="first-order", interpolation="cubic_hermite",
        adaptive_rho=0.6, dynamic_mass=True, dynamic_lambda=True,
        fixed_bbox=(-0.4, 0.4, -0.4, 0.4),
        lens_light=lens_light, lens_light_regularization=1e-3,
        dtype=np.float32,
    )
    ov = model._overlap_logdet
    assert ov._unmasked is False
    assert ov._color_stride < n and ov._color_stride**2 < 0.35 * n**2
    assert ov._assembly == "compact_gemm"

    theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float32)
    evaluate = jax.value_and_grad(model) if differentiate else model
    lowered = jax.jit(evaluate).lower(theta)
    output = lowered.compile()(theta)
    if differentiate:
        score, gradient = output
        assert np.all(np.isfinite(gradient))
    else:
        score = output
    assert np.isfinite(score) and score > -1e10

    response = model.sim_obj.psf_response
    native, active, render, source = size * size, response.n_fit, response.n_render, n * n
    fft_height, fft_width = response.fft_shape
    real_canvas = fft_height * fft_width
    half_spectrum = fft_height * (fft_width // 2 + 1)
    forbidden = {
        (native, native), (active, active), (source, source),
        tuple(sorted((active, render))),
        *(tuple(sorted((dim, source))) for dim in (active, native, render, real_canvas, half_spectrum)),
    }
    if joint:
        lens = model.n_lens_light
        forbidden.update({
            (source + lens, source + lens),
            tuple(sorted((active, source + lens))),
            tuple(sorted((native, source + lens))),
        })
    forbidden_sizes = {prod(shape) for shape in forbidden}
    shapes = _real_ir_shapes(lowered)
    window = (2 * tile) ** 2
    n_max_windows = (n // tile - 1) ** 2
    assert max(prod(shape[:-2]) for shape in shapes if shape[-2:] == (window, window)) == n_max_windows
    assert not any(
        prod(shape) in forbidden_sizes
        or (len(shape) >= 3 and source in shape
            and prod(shape) in (source * real_canvas, source * half_spectrum))
        or any(tuple(sorted(pair)) in forbidden for pair in combinations(shape, 2))
        for shape in shapes
    )


@pytest.mark.integration
def test_chromatic_overlap_forward_model_skips_score_only_work(monkeypatch):
    model = _build_chromatic_problem(
        source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
        reg_type="first-order", interpolation="cubic_hermite",
        dynamic_mass=True, dynamic_lambda=True,
        fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float32,
    )
    assert model._overlap_logdet._unmasked is False
    theta = jnp.asarray([0.02, 4.0], dtype=jnp.float32)
    ref_result = model.evaluate(theta)

    def unexpected(*args, **kwargs):
        raise AssertionError("forward_model requested score-only overlap determinant")

    monkeypatch.setattr(model, "_overlap_logdet", unexpected)
    image, source = model.forward_model(theta, return_source=True)
    np.testing.assert_allclose(image, ref_result.model_image, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(source, ref_result.source_pixels, atol=1e-5, rtol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize(
    "joint",
    [
        pytest.param(False, id="source-only", marks=pytest.mark.slow),
        pytest.param(True, id="joint"),
    ],
)
def test_chromatic_overlap_batched_make_likelihood_parity_and_overrides(joint):
    lens_light = []
    if joint:
        sersic = SersicEllipse(
            R_sersic=ParamU("R_sersic_batch", 0.35, limits=[0.1, 1.5]),
            n_sersic=2.0,
            e1=0.05,
            e2=-0.02,
            center_x=0.01,
            center_y=-0.01,
            Ie=1.0,
        )
        sersic.Ie.to_static(1.0)
        sersic.R_sersic.to_dynamic()
        lens_light = [sersic]

    model = _build_chromatic_problem(
        source_n=21, tile=3, size=29, mask_radius=0.72, nsub=1,
        reg_type="first-order", interpolation="cubic_hermite",
        dynamic_mass=True, dynamic_lambda=True,
        fixed_bbox=(-0.5, 0.5, -0.5, 0.5),
        lens_light=lens_light,
        lens_light_regularization=1e-3,
        dtype=np.float32,
    )
    assert model._overlap_logdet._unmasked is False
    assert model._overlap_logdet._color_stride < 21
    assert model._overlap_logdet._assembly == "compact_gemm"
    assert default_vectorized_chunk_size(model) == 8

    theta0 = np.asarray(model.get_values("flat"), dtype=np.float32)
    scalar_loglike = jax.jit(model)
    ll_default = make_likelihood(model, vectorized=True)
    ll_override = make_likelihood(model, vectorized=True, vectorized_chunk_size=3)

    # n_batch=10 exercises non-divisible remainder chunks for both default (8 -> 8+2)
    # and explicit override (3 -> 3+3+3+1) in a single compiled batch shape.
    n_batch = 10
    offsets = np.linspace(-0.02, 0.02, n_batch, dtype=np.float32)[:, None]
    points = jnp.asarray(theta0[None, :] + offsets, dtype=jnp.float32)
    expected = np.array([float(scalar_loglike(p)) for p in points], dtype=np.float64)
    assert np.all(np.isfinite(expected)) and np.all(expected > -1e10)

    for ll in (ll_default, ll_override):
        actual = np.asarray(ll(points), dtype=np.float64)
        assert actual.shape == (n_batch,)
        assert np.all(np.isfinite(actual)) and np.all(actual > -1e10)
        np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=1e-5)


@pytest.mark.integration
@pytest.mark.slow
def test_chromatic_overlap_large_grid_joint_evaluation_and_fixed_geometry(monkeypatch):
    with jax.experimental.enable_x64():
        def make_lenses(*, dynamic_r: bool):
            sersic = SersicEllipse(
                R_sersic=ParamU("R_sersic_joint", 0.35, limits=[0.1, 1.5]),
                n_sersic=2.0,
                e1=0.05,
                e2=-0.02,
                center_x=0.02,
                center_y=-0.01,
                Ie=1.0,
            )
            sersic.Ie.to_static(1.0)
            if dynamic_r:
                sersic.R_sersic.to_dynamic()
            else:
                sersic.R_sersic.to_static(0.35)
            gauss = GaussianEllipse(
                flux=1.0,
                sigma=0.22,
                e1=-0.04,
                e2=0.03,
                center_x=-0.02,
                center_y=0.015,
            )
            gauss.flux.to_static(1.0)
            return [sersic, gauss]

        model = _build_chromatic_problem(
            source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, dynamic_mass=True, dynamic_lambda=True,
            fixed_bbox=(-0.45, 0.45, -0.45, 0.45),
            lens_light=make_lenses(dynamic_r=True),
            lens_light_regularization=1e-3,
            dtype=np.float64,
        )
        ov = model._overlap_logdet
        assert ov._unmasked is False and ov._color_stride < 28
        assert ov._assembly == "compact_gemm"
        model.pcg_max_iter = 2000
        model.pcg_rtol = 1e-11

        theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float64)
        result, diag = model.evaluate_with_diagnostics(theta, include_components=True)
        assert result.solver_info.converged and diag.valid
        assert diag.evidence_valid and diag.evidence_logdet == "overlap"
        assert np.isfinite(result.log_evidence) and result.log_evidence > -1e10
        assert result.lens_amplitudes.shape == (2,)
        np.testing.assert_allclose(
            result.model_image, diag.source_image + diag.lens_light_image, atol=1e-11, rtol=0,
        )
        np.testing.assert_allclose(
            float(model(theta)), float(result.log_evidence), atol=1e-10, rtol=0,
        )

        # Float64 parity between compact_gemm and masked_gemm on joint ChromaticOverlap
        model_masked = _build_chromatic_problem(
            source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, dynamic_mass=True, dynamic_lambda=True,
            fixed_bbox=(-0.45, 0.45, -0.45, 0.45),
            lens_light=make_lenses(dynamic_r=True),
            lens_light_regularization=1e-3,
            dtype=np.float64,
        )
        model_masked.pcg_max_iter = 2000
        model_masked.pcg_rtol = 1e-11
        model_masked._overlap_logdet._assembly = "masked_gemm"
        res_masked = model_masked.evaluate(theta)
        np.testing.assert_allclose(
            float(result.log_evidence), float(res_masked.log_evidence), atol=1e-10, rtol=0,
        )

        # forward_model skips both _overlap_logdet and _logdet_lens_schur
        def unexpected(*args, **kwargs):
            raise AssertionError("forward_model requested score-only joint evidence work")

        with monkeypatch.context() as mp:
            mp.setattr(model, "_overlap_logdet", unexpected)
            mp.setattr(model, "_logdet_lens_schur", unexpected)
            fwd_img, fwd_src, fwd_lens = model.forward_model(theta, return_components=True)
        np.testing.assert_allclose(fwd_img, result.model_image, atol=1e-10, rtol=0)
        np.testing.assert_allclose(fwd_src, result.source_pixels, atol=1e-10, rtol=0)
        np.testing.assert_allclose(fwd_lens, result.lens_amplitudes, atol=1e-10, rtol=0)

        # Fixed-geometry joint model caches window Grams across dynamic (log_lambda_reg, R_sersic)
        cached = _build_chromatic_problem(
            source_n=24, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.45, 0.45, -0.45, 0.45),
            lens_light=make_lenses(dynamic_r=True),
            lens_light_regularization=1e-3,
            dtype=np.float64,
        )
        reference = _build_chromatic_problem(
            source_n=24, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.45, 0.45, -0.45, 0.45),
            lens_light=make_lenses(dynamic_r=True),
            lens_light_regularization=1e-3,
            dtype=np.float64,
        )
        cached.pcg_max_iter = reference.pcg_max_iter = 2000
        cached.pcg_rtol = reference.pcg_rtol = 1e-11
        assert cached._overlap_logdet._unmasked is False
        assert cached._overlap_logdet._fixed_grams is not None
        reference._overlap_logdet._fixed_grams = None

        monkeypatch.setattr(cached._overlap_logdet, "_build_color_map_and_forward", unexpected)
        proposals = jnp.asarray([[-3.0, 0.25], [-2.0, 0.45]], dtype=jnp.float64)
        actual = jax.jit(jax.vmap(cached.evaluate))(proposals)
        expected = jax.jit(jax.vmap(reference.evaluate))(proposals)
        assert np.all(actual.solver_info.converged)
        assert abs(float(actual.log_evidence[0] - actual.log_evidence[1])) > 1e-1
        np.testing.assert_allclose(actual.log_evidence, expected.log_evidence, atol=1e-10, rtol=0)


@pytest.mark.integration
@pytest.mark.slow
def test_joint_chromatic_overlap_isolates_primary_schur_and_overflow_failures():
    size, source_n, tile = 35, 32, 4
    dpix, nsub = 0.05, 2
    coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    mask = np.hypot(xx, yy) > 0.88
    psf = _gaussian_psf(dpix, 0.035, 5, asymmetric=True)
    true_src = np.exp(-0.5 * ((xx - 0.04) ** 2 + (yy + 0.03) ** 2) / 0.18**2)
    image = (0.1 + true_src + 0.03 * np.cos(2.0 * xx - yy)).astype(np.float32)
    noise = (0.05 + 0.005 * np.hypot(xx, yy)).astype(np.float32)

    theta_e = ParamU("theta_E_iso", 0.30, limits=[0.05, 1.5])
    theta_e.to_dynamic()
    mass = SIE(theta_E=theta_e, e1=0.08, e2=-0.03, center_x=0.01, center_y=-0.01)

    log_lam = ParamU("log_lambda_reg_iso", 4.37, limits=[-6.0, 12.0])
    log_lam.to_dynamic()
    source = PixelizedSourceModel(
        source_n,
        log_lambda_reg=log_lam,
        regularization_type="first-order",
        interpolation="cubic_hermite",
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )

    sersic = SersicEllipse(
        R_sersic=ParamU("R_sersic_iso", 0.35, limits=[0.1, 1.5]),
        n_sersic=2.0,
        e1=0.05,
        e2=-0.02,
        center_x=0.01,
        center_y=-0.01,
        Ie=1.0,
    )
    sersic.Ie.to_static(1.0)
    sersic.R_sersic.to_dynamic()

    position = dict(
        positions=[(-0.1, 0.0), (0.1, 0.0)],
        threshold_arcsec=0.05,
        min_log_like=-100.0,
    )
    physical = PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=[sersic])
    model = PixelizedImageProbModelOperator(
        image,
        noise,
        psf,
        np.float32(dpix),
        physical,
        mask=mask,
        nsub=nsub,
        fixed_source_bbox=tuple(np.float32(v) for v in (-0.50, 0.50, -0.50, 0.50)),
        block_size=4,
        preconditioner_type="block",
        lens_light_regularization=1e-3,
        evidence_mode="joint",
        position_likelihood=position,
        evidence_logdet="overlap",
        evidence_block_size=tile,
    )
    ov = model._overlap_logdet
    assert ov._unmasked is False and ov._color_stride < source_n
    assert ov._assembly == "compact_gemm"
    orig_k = ov._compact_k
    orig_max_iter = model.pcg_max_iter
    orig_rtol = model.pcg_rtol

    theta = jnp.asarray(model.get_values("flat"), dtype=jnp.float32)
    base_res, base_diag = model.evaluate_with_diagnostics(theta, include_components=True)
    assert base_res.solver_info.converged and base_diag.valid and base_diag.evidence_valid
    assert base_diag.position.penalty < 0.0

    # Case A: Forced compact_k overflow only -> evidence invalid, intact primary reconstruction
    ov._compact_k = 4
    ovf_res, ovf_diag = model.evaluate_with_diagnostics(theta, include_components=True)
    assert ovf_res.solver_info.converged and ovf_diag.valid
    assert ovf_diag.invalid_reason is None
    assert ovf_diag.evidence_valid is False
    assert "overflow" in ovf_diag.evidence_invalid_reason.lower()
    assert "auxiliary" not in ovf_diag.evidence_invalid_reason.lower()
    assert ovf_res.log_evidence == -1e10
    assert np.isfinite(ovf_res.model_image).all() and np.any(ovf_res.model_image != 0)
    assert np.isfinite(ovf_res.source_pixels).all() and np.any(ovf_res.source_pixels != 0)
    assert np.isfinite(ovf_res.lens_amplitudes).all() and np.any(ovf_res.lens_amplitudes != 0)
    np.testing.assert_allclose(
        ovf_res.model_image, ovf_diag.source_image + ovf_diag.lens_light_image, atol=1e-5, rtol=1e-5,
    )
    fwd_img, fwd_src, fwd_lens = model.forward_model(theta, return_components=True)
    np.testing.assert_allclose(ovf_res.model_image, fwd_img, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(ovf_res.source_pixels, fwd_src, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(ovf_res.lens_amplitudes, fwd_lens, atol=1e-5, rtol=1e-5)
    score_a, grad_a = jax.jit(jax.value_and_grad(model))(theta)
    assert score_a == -1e10
    assert np.all(np.isnan(grad_a))

    # Case B: Auxiliary Schur solve failure only -> primary valid, Schur failed, NaN grad
    ov._compact_k = orig_k
    model.pcg_rtol = 2e-1
    isolated_iter = None
    for candidate_iter in (1, 2, 3, 4, 5, 6):
        model.pcg_max_iter = candidate_iter
        cand_res, cand_diag = model.evaluate_with_diagnostics(theta, include_components=True)
        if (
            cand_res.solver_info.converged
            and cand_diag.valid
            and cand_diag.evidence_valid is False
            and "auxiliary source-curvature solve" in cand_diag.evidence_invalid_reason
        ):
            isolated_iter = candidate_iter
            schur_res, schur_diag = cand_res, cand_diag
            break
    assert isolated_iter is not None, "Expected loose primary budget to isolate Schur failure"
    assert schur_diag.invalid_reason is None
    assert "overflow" not in schur_diag.evidence_invalid_reason.lower()
    assert schur_res.log_evidence == -1e10
    assert np.isfinite(schur_res.model_image).all() and np.any(schur_res.model_image != 0)
    assert np.isfinite(schur_res.source_pixels).all() and np.any(schur_res.source_pixels != 0)
    assert np.isfinite(schur_res.lens_amplitudes).all() and np.any(schur_res.lens_amplitudes != 0)
    np.testing.assert_allclose(
        schur_res.model_image, schur_diag.source_image + schur_diag.lens_light_image,
        atol=1e-5, rtol=1e-5,
    )
    score_b, grad_b = jax.jit(jax.value_and_grad(model))(theta)
    assert score_b == -1e10
    assert np.all(np.isnan(grad_b))

    # Case C: Combined forced compact_k overflow + auxiliary Schur failure -> both reported, primary intact
    ov._compact_k = 4
    both_res, both_diag = model.evaluate_with_diagnostics(theta, include_components=True)
    assert both_res.solver_info.converged and both_diag.valid
    assert both_diag.evidence_valid is False
    assert "overflow" in both_diag.evidence_invalid_reason.lower()
    assert "auxiliary source-curvature solve" in both_diag.evidence_invalid_reason
    assert both_res.log_evidence == -1e10
    assert np.any(both_res.model_image != 0) and np.any(both_res.lens_amplitudes != 0)
    score_c, grad_c = jax.jit(jax.value_and_grad(model))(theta)
    assert score_c == -1e10
    assert np.all(np.isnan(grad_c))

    # Case D: Primary linear solve failure -> zeroes outputs, preserves primary penalty + position penalty
    ov._compact_k = orig_k
    model.pcg_max_iter = 0
    model.pcg_rtol = 0.0
    fail_res, fail_diag = model.evaluate_with_diagnostics(theta)
    assert not fail_res.solver_info.converged and not fail_diag.valid
    assert fail_diag.evidence_valid is False
    assert "primary reconstruction" in fail_diag.evidence_invalid_reason
    assert fail_res.log_evidence == -1e10 + fail_diag.position.penalty
    assert np.all(fail_res.model_image == 0)
    assert np.all(fail_res.source_pixels == 0)
    assert np.all(fail_res.lens_amplitudes == 0)
    score_d, grad_d = jax.jit(jax.value_and_grad(model))(theta)
    assert score_d == fail_res.log_evidence
    assert np.all(np.isnan(grad_d))

    model.pcg_max_iter = orig_max_iter
    model.pcg_rtol = orig_rtol


@pytest.mark.integration
def test_single_window_overlap_fixed_geometry_caches_gram_across_dynamic_rho(monkeypatch):
    envelope = "pow1"
    with jax.experimental.enable_x64():
        kwargs = dict(
            source_n=5, tile=4, size=13, dpix=0.125, mask_radius=0.6,
            reg_type="second-order", interpolation="cubic_hermite",
            adaptive_rho=0.8, envelope=envelope, dynamic_mass=False, dynamic_lambda=True, dynamic_rho=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        cached = _build_chromatic_problem(**kwargs)
        reference = _build_chromatic_problem(**kwargs)
        assert cached._overlap_logdet._windows == ()
        assert cached._overlap_logdet._fixed_grams is not None
        reference._overlap_logdet._fixed_grams = None

        def unexpected(*args, **kwargs):
            raise AssertionError("fixed_geometry re-built single-window Overlap Gram")

        monkeypatch.setattr(cached._overlap_logdet, "_full_gram", unexpected)
        proposals = jnp.asarray([[-3.0, 0.2], [-2.0, 1.8], [-1.5, 2.7]], dtype=jnp.float64)
        actual = jax.jit(jax.vmap(cached.evaluate))(proposals)
        expected = jax.jit(jax.vmap(reference.evaluate))(proposals)
        assert np.all(actual.solver_info.converged)
        np.testing.assert_allclose(actual.log_evidence, expected.log_evidence, atol=1e-10, rtol=0)


@pytest.mark.integration
@pytest.mark.parametrize("n", [5, 18], ids=["single-window", "grouped"])
def test_overlap_fixed_grams_respect_evaluation_precision(monkeypatch, n):
    with jax.experimental.disable_x64():
        model = _build_chromatic_problem(
            source_n=n, tile=4, size=13, nsub=1, mask_radius=0.18,
            dynamic_mass=False, fixed_bbox=None, dtype=np.float32,
        )
    est = model._overlap_logdet
    mapping = model._prepared.mapping[0]
    bbox = model._cached_source_bbox
    assert est._fixed_grams[0].dtype == jnp.float32
    assert bool(est._windows) == (n == 18)

    gram_dtypes = []
    if not est._windows:
        orig_full_gram = est._full_gram

        def recording_full_gram(*args, **kwargs):
            gram = orig_full_gram(*args, **kwargs)
            gram_dtypes.append(gram.dtype)
            return gram

        monkeypatch.setattr(est, "_full_gram", recording_full_gram)

    with jax.experimental.enable_x64():
        strength = jnp.asarray(1e-8, dtype=jnp.float64)
        actual = est(mapping, bbox, RegData(), strength)
        monkeypatch.setattr(est, "_fixed_grams", None)
        expected = est(mapping, bbox, RegData(), strength)
        assert np.isfinite(expected)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10)
        if not est._windows:
            assert gram_dtypes
            assert all(d == jnp.float64 for d in gram_dtypes)


@pytest.mark.integration
@pytest.mark.parametrize(
    "envelope,source_n,tile",
    [
        pytest.param("asinh", 5, 4, id="asinh-single-window"),
        pytest.param("pow1", 21, 3, id="pow1-chromatic"),
    ],
)
def test_overlap_invalid_scale_returns_nan_without_compaction_overflow(monkeypatch, envelope, source_n, tile):
    with jax.experimental.enable_x64(False):
        coords = (np.arange(29, dtype=np.float64) - 14.0) * 0.05
        xx, yy = np.meshgrid(coords, coords, indexing="xy")
        mask = np.hypot(xx, yy) > 0.72
        psf = _gaussian_psf(0.05, 0.035, 5, asymmetric=True)
        true_src = np.exp(-0.5 * ((xx - 0.04) ** 2 + (yy + 0.03) ** 2) / 0.18**2)
        image = (0.1 + true_src + 0.03 * np.cos(2.0 * xx - yy)).astype(np.float32)
        noise = (0.05 + 0.005 * np.hypot(xx, yy)).astype(np.float32)
        dark_ref = image.copy()
        dark_ref[:, :22] = 0.0

        rho_param = ParamU("adaptive_reg_rho", 0.5, limits=[0.0, 250.0])
        rho_param.to_dynamic()
        log_lam = ParamU("log_lambda_reg", -2.5)
        log_lam.to_dynamic()
        source = PixelizedSourceModel(
            source_n,
            log_lambda_reg=log_lam,
            regularization_type="second-order",
            interpolation="cubic_hermite",
            adaptive_reg_rho=rho_param,
            adaptive_reg_envelope=envelope,
            regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
        )
        shift_x = ParamU("shift_x", 0.02)
        shift_x.to_static(0.02)
        physical = PhysicalModel(lens_mass=[_Translation(shift_x, -0.015)], source_light=[source])
        bbox = tuple(np.float32(v) for v in (-0.5, 0.5, -0.5, 0.5))
        model = PixelizedImageProbModelOperator(
            image, noise, psf, np.float32(0.05), physical,
            mask=mask, nsub=1, fixed_source_bbox=bbox, adapt_image=dark_ref,
            evidence_logdet="overlap", evidence_block_size=tile,
        )
        op_data = model._prepared.mapping[0]
        lam = jnp.asarray(np.exp(-2.5), dtype=jnp.float32)

        for bad_val in (np.inf, 0.0, -1.0):
            bad_scale = jnp.ones((source_n * source_n,), dtype=jnp.float32).at[0].set(np.float32(bad_val))
            ratio, ovf = model._overlap_logdet(
                op_data, model._fixed_source_bbox, RegData(bad_scale, None), lam, return_status=True,
            )
            assert bool(jnp.isnan(ratio))
            assert not bool(ovf)

        # Overflowed adaptive rho invalidates primary + evidence without reporting compaction overflow.
        theta_bad = jnp.asarray([-2.5, 200.0], dtype=jnp.float32)
        res_bad, diag_bad = model.evaluate_with_diagnostics(theta_bad)
        assert not bool(res_bad.solver_info.converged)
        assert not diag_bad.valid and not diag_bad.evidence_valid
        assert "overflow" not in (diag_bad.evidence_invalid_reason or "").lower()

        # Isolated invalid scale inside _overlap_logdet leaves valid reconstruction intact and marks nonfinite.
        theta_ok = jnp.asarray([-2.5, 0.5], dtype=jnp.float32)
        orig_overlap = model._overlap_logdet

        def inject_bad_scale(od, bx, rd, s, *, return_status=False):
            bad_s = jnp.where(jnp.isfinite(rd.scale), jnp.asarray(np.inf, dtype=rd.scale.dtype), rd.scale)
            return orig_overlap(od, bx, RegData(bad_s, None), s, return_status=return_status)

        monkeypatch.setattr(model, "_overlap_logdet", inject_bad_scale)
        res_iso, diag_iso = model.evaluate_with_diagnostics(theta_ok)
        assert bool(res_iso.solver_info.converged) and diag_iso.valid
        assert not diag_iso.evidence_valid
        assert diag_iso.evidence_invalid_reason == "Evidence calculation returned a nonfinite value."
        assert float(res_iso.log_evidence) == -1e10
        assert bool(jnp.any(res_iso.model_image != 0))
        score_iso, grad_iso = jax.jit(jax.value_and_grad(model))(theta_ok)
        assert float(score_iso) == -1e10
        assert bool(jnp.all(jnp.isnan(grad_iso)))


@pytest.mark.unit
def test_overlap_preserves_explicit_float32_under_x64_enabled():
    """Explicit float32 inputs must stay float32 in overlap logdet even when x64 is enabled."""
    with jax.experimental.enable_x64():
        model = _build_chromatic_problem(
            source_n=12, tile=3, size=15, mask_radius=0.35, nsub=1,
            reg_type="first-order", interpolation="bilinear",
            dynamic_mass=True, dynamic_lambda=True,
            fixed_bbox=None, dtype=np.float32,
        )
        theta = jnp.asarray([0.02, 2.0], dtype=jnp.float32)
        res = model.evaluate(theta)
        assert bool(res.solver_info.converged)
        assert res.log_evidence.dtype == jnp.float32
        assert res.source_pixels.dtype == jnp.float32
        assert np.isfinite(float(res.log_evidence))


