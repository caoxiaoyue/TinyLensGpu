"""Independent physical-brightness checks of the uniform source prior."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.PhysicalModel import PixelizedSourceModel


def test_explicit_historical_prior_and_global_strength():
    source = PixelizedSourceModel(
        3, log_lambda_reg=np.log(7.0), strength_prior="historical",
        regularization_geometry="pixel", regularization_type="second-order",
        adaptive_reg_weighting_scheme="node",
    )
    assert source.regularization_geometry == "pixel"
    assert source.regularization_type == "second-order"
    assert source.adaptive_reg_weighting_scheme == "node"
    prior = source.regularization()
    # Constant brightness has only four length-three endpoint anchors.
    np.testing.assert_allclose(prior.quadratic_form_free(jnp.ones(9)), 84.0)


BOX = (-1.0, 3.0, -2.0, 0.5)
REFERENCE = np.random.default_rng(31).permutation(np.linspace(0, 1, 16))
FIELD = np.random.default_rng(12).normal(size=16)


def amplitude(u, rho, envelope):
    if envelope == "pow1":
        return 1 / (u + (1 - u) * np.exp(-rho / 2))
    return np.exp(rho / 2 * (1 - np.arcsinh(u / 0.08) / np.arcsinh(12.5)))


def direct_sums(s, d, box, order, weighting, strength):
    """Accumulate energy and its half-gradient one physical stencil at a time."""
    n = int(np.sqrt(s.size))
    nodes = np.arange(s.size).reshape(n, n)
    hx, hy = (
        np.diff(np.reshape(box, (2, 2))).ravel() / (n - 1)
        if box is not None
        else (1.0, 1.0)
    )
    area = hx * hy * (n - 1) ** 2 if box is not None else 1.0
    action = np.zeros_like(s)
    energy = np.zeros(2)

    def add(indices, coefficients, measure=1.0, boundary=False):
        c = np.array(coefficients, dtype=float)
        if weighting == "node":
            c *= d[indices]
        else:
            measure *= np.prod(d[indices] ** 2) ** (1 / len(indices))
        value = c @ s[indices]
        energy[int(boundary)] += strength * measure * value**2
        action[indices] += strength * measure * value * c

    def width(i, h):
        return h / 2 if box is not None and i in (0, n - 1) else h

    if order == 0:
        for (j, i), k in np.ndenumerate(nodes):
            add([k], [1], width(i, hx) * width(j, hy) / area)
    else:
        for lines, h, transverse in ((nodes, hx, hy), (nodes.T, hy, hx)):
            for j, line in enumerate(lines):
                for end in (line, line[::-1]):
                    add(end[:1], [1], boundary=True)
                    if order == 2:
                        add(end[:2], [-1, 1], boundary=True)
                for i in range(n - order):
                    if order == 1:
                        add(line[i : i + 2], [-1 / h, 1 / h], h * width(j, transverse))
                    else:
                        add(
                            line[i : i + 3],
                            np.array([1, -2, 1]) / h**2,
                            area * h * width(j, transverse),
                        )
    return energy, action


@pytest.mark.parametrize("geometry", ["pixel", "metric_energy"])
@pytest.mark.parametrize("weighting", ["node", "derivative"])
@pytest.mark.parametrize(
    "order,name", list(enumerate(["zero-order", "first-order", "second-order"]))
)
@pytest.mark.parametrize(
    "envelope,rho", [("asinh", 0.0), ("pow1", 12.0), ("asinh", 12.0)]
)
def test_uniform_prior(geometry, weighting, order, name, envelope, rho):
    with jax.experimental.enable_x64():
        source = PixelizedSourceModel(
            4,
            log_lambda_reg=np.log(7.0),
            regularization_type=name,
            regularization_geometry=geometry,
            adaptive_reg_weighting_scheme=weighting,
            adaptive_reg_rho=rho,
            adaptive_reg_envelope=envelope,
        )
        prior = source.regularization(source_bbox=BOX, projected_brightness=REFERENCE)
        d = amplitude(REFERENCE, rho, envelope)
        terms, action = direct_sums(
            FIELD,
            d,
            BOX if geometry == "metric_energy" else None,
            order,
            weighting,
            7.0,
        )
        matrix = np.asarray(prior.matrix())
        np.linalg.cholesky(matrix)
        np.testing.assert_allclose(matrix, matrix.T, rtol=1e-12)
        np.testing.assert_allclose(prior.energy_terms(FIELD), terms, rtol=1e-11)
        np.testing.assert_allclose(
            prior.quadratic_form_free(FIELD), terms.sum(), rtol=1e-11
        )
        np.testing.assert_allclose(matrix @ FIELD, action, rtol=1e-11)
        np.testing.assert_allclose(prior.matvec_free(FIELD), action, rtol=1e-11)
        if order:
            null = np.ones(16) if order == 1 else np.arange(16.0)
            if weighting == "node":
                null /= d
            np.testing.assert_allclose(prior.energy_terms(null)[0], 0, atol=1e-20)


@pytest.mark.parametrize("weighting", ["node", "derivative"])
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
def test_dynamic_strength_scale_and_extent_gradients(weighting, envelope):
    from TinyLensGpu.Inference import ParamU

    with jax.experimental.enable_x64():
        rho = ParamU("adaptive_reg_rho", 2.0, limits=[0.0, 20.0])
        rho.to_dynamic()
        source = PixelizedSourceModel(
            4,
            log_lambda_reg=np.log(7.0),
            regularization_type="second-order",
            regularization_geometry="metric_energy",
            adaptive_reg_weighting_scheme=weighting,
            adaptive_reg_envelope=envelope,
            adaptive_reg_rho=rho,
        )

        def energy(p):
            prior = source.regularization(
                source_bbox=p[:4],
                projected_brightness=jnp.asarray(REFERENCE).at[6].set(p[4]),
                params=p[5:],
            )
            return jnp.dot(FIELD, prior.matvec_free(FIELD))

        def reference(p):
            u = REFERENCE.copy()
            u[6] = p[4]
            d = amplitude(u, p[5], envelope)
            return direct_sums(FIELD, d, p[:4], 2, weighting, 7.0)[0].sum()

        p = np.array([*BOX, REFERENCE[6], 2.0])
        h = 1.0e-5
        fd = [
            (reference(p + v) - reference(p - v)) / (2 * h) for v in h * np.eye(len(p))
        ]
        np.testing.assert_allclose(jax.jit(jax.grad(energy))(p), fd, rtol=2e-7)


@pytest.mark.parametrize(
    "key,value",
    [
        ("regularization_geometry", "angular"),
        ("adaptive_reg_weighting_scheme", "center"),
        ("adaptive_reg_envelope", "linear"),
        ("regularization_type", "third-order"),
        ("adaptive_reg_rho", np.nan),
        ("adaptive_reg_rho", np.inf),
    ],
)
def test_invalid_selection(key, value):
    with pytest.raises(ValueError, match=key):
        PixelizedSourceModel(4, **{key: value})


@pytest.mark.parametrize("reference", [None, np.ones(15), np.full(16, np.inf)])
def test_missing_or_invalid_projection(reference):
    source = PixelizedSourceModel(4, log_lambda_reg=0.0, adaptive_reg_rho=1.0)
    with pytest.raises(ValueError, match="projected_brightness"):
        source.regularization(projected_brightness=reference)


def test_missing_metric_box():
    source = PixelizedSourceModel(
        4, log_lambda_reg=0.0, regularization_geometry="metric_energy"
    )
    with pytest.raises(ValueError, match="source_bbox"):
        source.regularization()


@pytest.mark.parametrize(
    "selection",
    [
        {"regularization_geometry": "metric_energy"},
        {"adaptive_reg_weighting_scheme": "derivative"},
    ],
)
def test_operator_evidence_cannot_silently_substitute_historical_prior(selection):
    from tests.test_dense_source_evidence import model
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        args = (
            "uniform",
            selection.get("regularization_geometry", "pixel"),
            2,
            selection.get("adaptive_reg_weighting_scheme", "node"),
        )
        fit = model(*args, backend=PixelizedImageProbModelOperator, solver_type="pcg")
        fit.pcg_rtol = 1e-10
        theta = jnp.array([0.13])
        np.testing.assert_allclose(fit(theta), model(*args)(theta), rtol=0, atol=1e-8)


@pytest.mark.parametrize("weighting", ["node", "derivative"])
def test_reflection_and_sampled_global_strength(weighting):
    with jax.experimental.enable_x64():
        source = PixelizedSourceModel(
            4,
            log_lambda_reg=0.0,
            regularization_geometry="metric_energy",
            adaptive_reg_weighting_scheme=weighting,
            adaptive_reg_rho=3.0,
        )
        source.log_lambda_reg.to_dynamic()

        def energy(log_strength, field, reference):
            prior = source.regularization(
                source_bbox=BOX,
                projected_brightness=reference,
                params=jnp.array([log_strength]),
            )
            return prior.quadratic_form_free(field)

        unit = energy(0.0, FIELD, REFERENCE)
        for axis in (0, 1):
            values = np.flip(FIELD.reshape(4, 4), axis)
            reference = np.flip(REFERENCE.reshape(4, 4), axis)
            value, derivative = jax.value_and_grad(energy)(
                np.log(1.0e4), values, reference
            )
            np.testing.assert_allclose([value, derivative], 1.0e4 * unit, rtol=1.0e-12)


def test_metric_diagnostics_match_with_and_without_solver_blocks():
    from tests.test_dense_source_evidence import model
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    with jax.experimental.enable_x64():
        statistics = []
        for preconditioner in ("block", "jacobi"):
            fit = model(
                "uniform", "metric_energy", 1, "derivative",
                backend=PixelizedImageProbModelOperator, solver_type="pcg",
                preconditioner_type=preconditioner, block_size=2, evidence_logdet="slq",
            )
            fit.pcg_rtol = 1e-10
            _, info = fit.evaluate_with_diagnostics(
                jnp.array([0.13]), include_effective_dof=True,
            )
            assert info.valid and info.reduced_chi2 is not None
            statistics.append([info.effective_parameters, info.reduced_chi2])
        np.testing.assert_allclose(*statistics, rtol=1e-8)
