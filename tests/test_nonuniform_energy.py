"""Physical-brightness prior on the actual MixCDF nodes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.PhysicalModel import PixelizedSourceModel

AXES = np.array([[-2.0, -1.0, 1.0, 4.0], [0.0, 0.5, 1.5, 2.0]])
BOX = (-2.0, 4.0, 0.0, 2.0)
ORDERS = ["zero-order", "first-order", "second-order"]


def source(order, **kwargs):
    return PixelizedSourceModel(
        4,
        log_lambda_reg=0.0,
        source_grid_type="mixture_cdf",
        regularization_geometry="metric_energy",
        regularization_type=order,
        **kwargs
    )


def test_metric_mixcdf_cannot_infer_nodes_from_extent():
    with pytest.raises(ValueError, match="source_axes"):
        source("first-order").regularization(source_bbox=BOX)


@pytest.mark.parametrize(
    "order,expected",
    [
        ("zero-order", 0.5 * 0.25 / 12),
        ("first-order", 0.25 / 1 + 0.5 / 0.5),
        ("second-order", 12 * (0.25 / 1.5 + 0.5 / (0.5**2 * 0.75))),
    ],
)
def test_corner_impulse(order, expected):
    prior = source(order).regularization(source_axes=AXES)
    np.testing.assert_allclose(
        prior.energy_terms(np.eye(16)[0]),
        [expected, 2 * ORDERS.index(order)],
        rtol=1e-6,
    )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_mixcdf_uniform_limit(order, weighting):
    from TinyLensGpu.utils.lensing import MixtureCDFConfig
    from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds

    with jax.experimental.enable_x64():
        ray = jnp.ones(1)
        grid = MixtureCDFConfig(mixing_fraction=0.0).grid(4, BOX, ray, ray, ray)
        settings = dict(adaptive_reg_weighting_scheme=weighting, adaptive_reg_rho=2.0)
        uniform = PixelizedSourceModel(
            4,
            log_lambda_reg=0.0,
            regularization_type=order,
            regularization_geometry="metric_energy",
            **settings
        )
        reference = np.linspace(0.0, 1.0, 16)
        expected = uniform.regularization(
            source_bbox=BOX, projected_brightness=reference
        )
        for geometry in (
            dict(source_grid=grid),
            dict(source_bbox=MixtureCDFBounds(grid)),
        ):
            prior = source(order, **settings).regularization(
                **geometry, projected_brightness=reference
            )
            np.testing.assert_allclose(prior.matrix(), expected.matrix(), rtol=1e-11)


FIELD = np.random.default_rng(19).normal(size=(4, 4))
REFERENCE = np.random.default_rng(27).uniform(size=(4, 4))


def reference_terms(axes, order, weighting):
    """Integrate local interpolating polynomials and sum boundary penalties."""
    d = 1 / (REFERENCE + (1 - REFERENCE) * np.exp(-1))
    values = FIELD * d if weighting == "node" else FIELD
    strengths = np.ones_like(d) if weighting == "node" else d**2
    area = np.prod(np.ptp(axes, axis=1))

    def widths(axis):
        mid = (axis[1:] + axis[:-1]) / 2
        return np.diff(np.r_[axis[0], mid, axis[-1]])

    x, y = axes
    if order == "zero-order":
        return widths(y) @ (values**2 * strengths) @ widths(x) / area, 0.0

    interior = boundary = 0.0
    degree = ORDERS.index(order)
    for axis, transverse, lines, weights in (
        (x, y, values, strengths),
        (y, x, values.T, strengths.T),
    ):
        for width, line, a in zip(widths(transverse), lines, weights):
            for end in (0, -1):
                boundary += line[end] ** 2 * a[end]
                if degree == 2:
                    near = 1 if end == 0 else -2
                    boundary += (line[end] - line[near]) ** 2 * np.sqrt(
                        a[end] * a[near]
                    )
            for i in range(4 - degree):
                nodes = slice(i, i + degree + 1)
                leading = np.polyfit(axis[nodes], line[nodes], degree)[0]
                derivative = leading if degree == 1 else 2 * leading
                measure = (
                    axis[i + 1] - axis[i] if degree == 1 else area * widths(axis)[i + 1]
                )
                weight = np.prod(a[nodes]) ** (1 / (degree + 1))
                interior += width * measure * weight * derivative**2
    return interior, boundary


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_physical_actions_and_moving_nodes(order, weighting):
    with jax.experimental.enable_x64():
        model = source(
            order,
            adaptive_reg_weighting_scheme=weighting,
            adaptive_reg_rho=2.0,
            adaptive_reg_envelope="pow1",
        )

        def bind(axes, reference=REFERENCE):
            return model.regularization(
                source_axes=axes, projected_brightness=reference
            )

        prior = bind(AXES)
        terms = reference_terms(AXES, order, weighting)
        np.testing.assert_allclose(prior.energy_terms(FIELD), terms, rtol=1e-11)
        matrix = np.asarray(prior.matrix())
        np.linalg.cholesky(matrix)
        np.testing.assert_allclose(matrix, matrix.T, rtol=1e-12)
        s = FIELD.ravel()
        np.testing.assert_allclose(prior.matvec_free(s), matrix @ s, rtol=1e-11)
        np.testing.assert_allclose(s @ matrix @ s, sum(terms), rtol=1e-11)

        def energy(axes):
            return jnp.dot(s, bind(axes).matvec_free(s))

        def expected(axes):
            return reference_terms(axes, order, weighting)[0]

        h = 1e-5
        fd = [
            (expected(AXES + v) - expected(AXES - v)) / (2 * h)
            for v in h * np.eye(8).reshape(8, 2, 4)
        ]
        np.testing.assert_allclose(
            jax.jit(jax.grad(energy))(AXES).ravel(), fd, rtol=2e-7, atol=1e-8
        )

        for axes, field, reference in (
            (7.3 * AXES, FIELD, REFERENCE),
            (AXES[::-1], FIELD.T, REFERENCE.T),
            ((-AXES[0, ::-1], AXES[1]), FIELD[:, ::-1], REFERENCE[:, ::-1]),
        ):
            np.testing.assert_allclose(
                bind(axes, reference).energy_terms(field), terms, rtol=1e-11
            )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_pixel_units_ignore_physical_spacing(order, weighting):
    model = PixelizedSourceModel(
        4,
        log_lambda_reg=0.0,
        regularization_type=order,
        source_grid_type="mixture_cdf",
        regularization_geometry="pixel",
        adaptive_reg_weighting_scheme=weighting,
        adaptive_reg_rho=2.0,
    )
    expected = model.regularization(projected_brightness=REFERENCE).matvec_free(FIELD)
    for axes in (AXES, AXES[::-1]):
        prior = model.regularization(source_axes=axes, projected_brightness=REFERENCE)
        np.testing.assert_array_equal(prior.matvec_free(FIELD), expected)


def test_polynomial_fields_on_concentrated_mixcdf_grid():
    with jax.experimental.enable_x64():
        model = source("first-order")
        grid = model.mixture_cdf_config.grid(
            4, BOX, jnp.array([-1.0]), jnp.array([1.3]), jnp.ones(1)
        )
        x, y = np.meshgrid(grid.x_axis, grid.y_axis)
        linear = 2 * x - 3 * y
        gradient = model.regularization(source_grid=grid)
        np.testing.assert_allclose(gradient.energy_terms(linear)[0], 12 * (4 + 9))
        curvature = source("second-order").regularization(source_grid=grid)
        np.testing.assert_allclose(curvature.energy_terms(linear)[0], 0, atol=1e-20)
        # Curvatures 2 and -4 cover the box minus the two end half-cells
        # along the differentiated axis. The mixed term contributes nothing.
        hx, hy = np.diff(grid.x_axis), np.diff(grid.y_axis)
        lx = 6 - (hx[0] + hx[-1]) / 2
        ly = 2 - (hy[0] + hy[-1]) / 2
        quadratic = x * x + 7 * x * y - 2 * y * y
        np.testing.assert_allclose(
            curvature.energy_terms(quadratic)[0],
            12 * (4 * lx * 2 + 16 * ly * 6),
            rtol=1e-11,
        )


@pytest.mark.parametrize(
    "axes",
    [
        AXES[:, :-1],
        AXES[:, ::-1],
        np.ones_like(AXES),
        AXES * np.nan,
    ],
)
def test_invalid_axes(axes):
    with pytest.raises(ValueError, match="source_axes"):
        source("zero-order").regularization(source_axes=axes)


def test_conflicting_geometry_is_rejected():
    with pytest.raises(ValueError, match="source_axes"):
        source("first-order").regularization(source_bbox=BOX, source_axes=AXES)
