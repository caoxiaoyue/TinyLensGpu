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

from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import GaussianEllipse, PhysicalModel, PixelizedSourceModel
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
        # On the smallest grid second order reduces to first-difference and
        # outer zero-order boundary terms along each axis.
        difference = np.array([[-1.0, 1.0], [0.0, 1.0]])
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


def _finite_difference_prior(scale, spacing, order):
    """Form a complete precision by applying every global difference row."""
    n = scale.shape[0]
    if order == 0:
        return np.diag(scale.ravel())
    nodes = np.arange(n**2).reshape(n, n)
    unit = np.eye(n**2)
    differences = []
    weights = []
    for axis_rows in (nodes, nodes.T):
        for row in axis_rows:
            for index in range(n):
                support = row[index:index + order + 1]
                differences.append(np.diff(unit[support], n=len(support) - 1, axis=0)[0])
                weights.append(
                    np.prod(scale.ravel()[support]) ** (1 / len(support))
                    if len(support) > 1 else 1
                )
    differences = np.asarray(differences) / spacing**order
    return differences.T @ (np.asarray(weights)[:, None] * differences)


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
@pytest.mark.parametrize("order,interpolation", [
    (0, "bilinear"), (1, "cubic_hermite"), (2, "cubic_hermite"),
])
def test_overlap_score_uses_exact_partial_windows_on_the_block_solution(order, interpolation):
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
        scale = np.exp(rho * (1 - brightness)).reshape(n, n)
        prior = strength * _finite_difference_prior(scale, 0.75, order)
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
            )
            model = PixelizedImageProbModelOperator(
                image, noise, psf, dpix, PhysicalModel(lens_mass=[], source_light=[source]),
                mask=mask, nsub=nsub, fixed_source_bbox=bbox, adapt_image=reference,
                block_size=3, preconditioner_type="block",
                evidence_logdet=mode, evidence_block_size=tile,
            )
            model.pcg_rtol = 1e-12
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
@pytest.mark.parametrize("chunk_size,width", [(None, 1), (2, 2)])
def test_overlap_sampler_preserves_batch_shape_with_bounded_chunks(
    overlap_workspace_problem, chunk_size, width,
):
    model, _, _, n, tile = overlap_workspace_problem
    likelihood = make_likelihood(model, vectorized=True, vectorized_chunk_size=chunk_size)
    points = jnp.linspace(0.007, 0.019, 5, dtype=jnp.float32)[:, None]
    lowered = jax.jit(likelihood).lower(points)

    # Count how many maximal window curvatures are assembled at once across the chunk.
    window = (2 * tile)**2
    n_max_windows = (n // tile - 1) ** 2
    assert max(
        prod(shape[:-2]) for shape in _real_ir_shapes(lowered) if shape[-2:] == (window, window)
    ) == width * n_max_windows

    actual = np.asarray(lowered.compile()(points))
    expected = [likelihood(point) for point in points]
    assert actual.shape == (5,)
    assert all(isinstance(score, float) for score in expected)
    assert np.all(actual > -1e10)
    np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=0)


def _joint_problem(
    order=1, solver="pcg", mode="overlap", *, n=3, tile=10, warm_start=False,
):
    size, dpix, nsub = 7, 0.125, 2
    strength, rho, lens_strength = 0.025, 1.2, 0.001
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
    source_prior = strength * _finite_difference_prior(
        np.exp(rho * (1 - brightness)).reshape(n, n), 0.75 / (n - 1), order,
    )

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
        lens_light_regularization=lens_strength, solver_type=solver,
        pnpg_max_iter=3000, pnpg_rtol=1e-8, initial_source=initial,
        evidence_block_size=tile, position_likelihood=position, **evidence,
    )
    model.pcg_rtol = 1e-12
    return model, prior, design, image[~mask], noise[~mask], mask


@pytest.mark.integration
@pytest.mark.parametrize(
    "order,n,tile,solver", [(0, 2, 10, "pcg"), (1, 3, 10, "pcg"), (2, 3, 1, "pnpg")],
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
            result.log_evidence, _evidence(loss, sigma, 0, ratio), atol=1e-9, rtol=0,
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
    reg_units: str = "angular",
    interpolation: str = "cubic_hermite",
    adaptive_rho: float = 0.0,
    dynamic_mass: bool = True,
    dynamic_lambda: bool = True,
    dynamic_rho: bool = False,
    fixed_bbox: tuple[float, float, float, float] | None = (-0.5, 0.5, -0.5, 0.5),
    solver_block_size: int = 10,
    shift_init: float | None = 0.02,
    position_likelihood: dict | None = None,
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
        regularization_units=reg_units,
        interpolation=interpolation,
        adaptive_reg_rho=rho_param,
    )
    physical = PhysicalModel(lens_mass=[_Translation(shift_x, -0.015)], source_light=[source])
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
@pytest.mark.parametrize("reg_type,interpolation", [
    ("zero-order", "bilinear"),
    ("first-order", "cubic_hermite"),
    ("second-order", "cubic_hermite"),
])
def test_chromatic_overlap_supports_partial_edge_tiles_priors_units_and_adaptive_reg(
    reg_type, interpolation,
):
    with jax.experimental.enable_x64():
        # n=27, tile=4 has partial edge tiles across all 4 shape groups and n_fit > 512 -> compact_gemm.
        m_ang = _build_chromatic_problem(
            source_n=27, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type=reg_type, reg_units="angular", interpolation=interpolation,
            adaptive_rho=0.8, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        m_pix = _build_chromatic_problem(
            source_n=27, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type=reg_type, reg_units="pixel", interpolation=interpolation,
            adaptive_rho=0.8, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        ov = m_ang._overlap_logdet
        assert ov._unmasked is False and ov._color_stride < 27
        assert len(ov._windows) == 4
        assert ov._assembly == "compact_gemm"
        for m in (m_ang, m_pix):
            m.pcg_max_iter = 2000
            m.pcg_rtol = 1e-11

        res_ang, diag_ang = m_ang.evaluate_with_diagnostics(jnp.asarray([-2.5], dtype=jnp.float64))
        assert diag_ang.valid and diag_ang.evidence_valid
        assert np.isfinite(res_ang.log_evidence) and res_ang.log_evidence > -1e10
        # Deterministic across repeated calls
        np.testing.assert_allclose(
            float(m_ang(jnp.asarray([-2.5], dtype=jnp.float64))),
            float(res_ang.log_evidence),
            atol=1e-10, rtol=0,
        )

        # Angular vs pixel regularization units: R_ang(lam) = R_pix(lam * spacing_factor)
        spacing_factor = float(m_ang.reg_builder._spacing_factor(-0.5, 0.5))
        res_pix = m_pix.evaluate(jnp.asarray([-2.5 + np.log(spacing_factor)], dtype=jnp.float64))
        np.testing.assert_allclose(float(res_ang.log_evidence), float(res_pix.log_evidence), atol=1e-9, rtol=0)

        # Compact GEMM matches masked GEMM exactly in Float64 when unoverflowed.
        m_masked = _build_chromatic_problem(
            source_n=27, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type=reg_type, reg_units="angular", interpolation=interpolation,
            adaptive_rho=0.8, dynamic_mass=False, dynamic_lambda=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        m_masked.pcg_max_iter = 2000
        m_masked.pcg_rtol = 1e-11
        m_masked._overlap_logdet._assembly = "masked_gemm"
        res_masked = m_masked.evaluate(jnp.asarray([-2.5], dtype=jnp.float64))
        np.testing.assert_allclose(float(res_ang.log_evidence), float(res_masked.log_evidence), atol=1e-10, rtol=0)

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
            source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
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
        jit_eval = jax.jit(model)
        s1 = float(jit_eval(t1))
        s2 = float(jit_eval(t2))
        batch_scores = np.asarray(jax.jit(jax.vmap(model))(jnp.stack([t1, t2])))
        np.testing.assert_allclose(batch_scores, [s1, s2], atol=1e-10, rtol=0)

        ref1 = _build_chromatic_problem(
            source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            dynamic_mass=False, dynamic_lambda=False, shift_init=-0.06,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        ref2 = _build_chromatic_problem(
            source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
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
        val, grad = jax.jit(jax.value_and_grad(model))(theta)
        assert np.isfinite(val) and np.all(np.isfinite(grad))
        eps = 1e-5
        fd = np.array([
            (float(jit_eval(theta.at[i].add(eps))) - float(jit_eval(theta.at[i].add(-eps)))) / (2.0 * eps)
            for i in range(2)
        ])
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=5e-4, atol=1e-5)


@pytest.mark.integration
def test_chromatic_overlap_fixed_geometry_caches_window_grams_on_large_grid(monkeypatch):
    with jax.experimental.enable_x64():
        cached = _build_chromatic_problem(
            source_n=24, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, dynamic_mass=False, dynamic_lambda=True, dynamic_rho=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        assert cached._overlap_logdet._unmasked is False
        assert cached._overlap_logdet._fixed_grams is not None

        reference = _build_chromatic_problem(
            source_n=24, tile=4, size=29, mask_radius=0.72, nsub=2,
            reg_type="first-order", interpolation="cubic_hermite",
            adaptive_rho=0.6, dynamic_mass=False, dynamic_lambda=True, dynamic_rho=True,
            fixed_bbox=(-0.5, 0.5, -0.5, 0.5), dtype=np.float64,
        )
        reference._overlap_logdet._fixed_grams = None

        def unexpected(*args, **kwargs):
            raise AssertionError("fixed_geometry re-assembled chromatic window Grams")

        monkeypatch.setattr(cached._overlap_logdet, "_build_color_map_and_forward", unexpected)
        proposals = jnp.asarray([[-3.0, 0.2], [-2.0, 1.4]], dtype=jnp.float64)
        actual = jax.jit(jax.vmap(cached.evaluate))(proposals)
        expected = jax.jit(jax.vmap(reference.evaluate))(proposals)
        assert np.all(actual.solver_info.converged)
        np.testing.assert_allclose(actual.log_evidence, expected.log_evidence, atol=1e-10, rtol=0)


@pytest.mark.integration
@pytest.mark.parametrize("fixed_geometry", [False, True], ids=["moving-mass", "fixed-geometry"])
def test_chromatic_overlap_runtime_overflow_marks_evidence_invalid_and_isolates_reconstruction(
    fixed_geometry,
):
    position = dict(
        positions=[(-0.1, 0.0), (0.1, 0.0)],
        threshold_arcsec=0.05,
        min_log_like=-100.0,
    )
    model = _build_chromatic_problem(
        source_n=28, tile=4, size=29, mask_radius=0.72, nsub=2,
        reg_type="first-order", interpolation="cubic_hermite",
        dynamic_mass=not fixed_geometry, dynamic_lambda=True,
        fixed_bbox=(-0.5, 0.5, -0.5, 0.5),
        position_likelihood=position,
        dtype=np.float32,
    )
    model._overlap_logdet._assembly = "compact_gemm"
    model._overlap_logdet._compact_k = 4

    theta = jnp.asarray(
        [-2.5] if fixed_geometry else [0.02, -2.5],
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
@pytest.mark.parametrize("differentiate", [False, True], ids=["score", "score-and-gradient"])
def test_chromatic_overlap_large_grid_compiled_workspace_bounds(differentiate):
    n, tile, size = 40, 5, 31
    model = _build_chromatic_problem(
        source_n=n, tile=tile, size=size, dpix=0.05, mask_radius=0.74,
        psf_sigma=0.05, psf_size=5, nsub=2,
        reg_type="first-order", interpolation="cubic_hermite",
        adaptive_rho=0.6, dynamic_mass=True, dynamic_lambda=True,
        fixed_bbox=(-0.4, 0.4, -0.4, 0.4), dtype=np.float32,
    )
    ov = model._overlap_logdet
    assert ov._unmasked is False
    assert ov._color_stride < n and ov._color_stride**2 < 0.35 * n**2
    assert ov._assembly == "compact_gemm"

    theta = jnp.asarray([0.02, -2.5], dtype=jnp.float32)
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
    theta = jnp.asarray([0.02, -2.5], dtype=jnp.float32)
    ref_result = model.evaluate(theta)

    def unexpected(*args, **kwargs):
        raise AssertionError("forward_model requested score-only overlap determinant")

    monkeypatch.setattr(model, "_overlap_logdet", unexpected)
    image, source = model.forward_model(theta, return_source=True)
    np.testing.assert_allclose(image, ref_result.model_image, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(source, ref_result.source_pixels, atol=1e-5, rtol=1e-5)
