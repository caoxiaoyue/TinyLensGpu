"""Independent pixel-unit checks for luminosity-weighted derivative energies."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
    source_template_scale_map,
)


def difference_sum(source, strengths, order):
    if order == "zero-order":
        return np.sum(strengths * source**2)
    total = 0.0
    for lines, weights in ((source, strengths), (source.T, strengths.T)):
        for line, a in zip(lines, weights):
            total += a[0] * line[0] ** 2 + a[-1] * line[-1] ** 2
            edges = (
                range(len(line) - 1) if order == "first-order" else (0, len(line) - 2)
            )
            for i in edges:
                total += np.sqrt(a[i] * a[i + 1]) * (line[i + 1] - line[i]) ** 2
            if order == "second-order":
                for i, curvature in enumerate(np.diff(line, n=2)):
                    total += np.cbrt(np.prod(a[i : i + 3])) * curvature**2
    return total


@pytest.mark.unit
@pytest.mark.parametrize("order", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("n", [2, 5])
def test_weighted_pixel_energy(order, n):
    with jax.experimental.enable_x64():
        prior = FiniteDifferenceRegularization(
            n, order, adaptive_reg_weighting="derivative"
        )
        d = np.linspace(1, 4, n**2).reshape(n, n)
        for s in (np.ones_like(d), np.sin(1.3 * d**2)):
            expected = difference_sum(s, d**2, order)
            for axis in (0, 1):
                source = jnp.asarray(np.flip(s, axis).ravel())
                scale = jnp.asarray(np.flip(d, axis).ravel())
                energy = prior.quadratic_form_free(source, scale=scale)
                np.testing.assert_allclose(energy, expected, rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("order", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
def test_physical_and_scaled_precision(order, envelope):
    n = 4
    prior = FiniteDifferenceRegularization(
        n, order, adaptive_reg_weighting="derivative"
    )
    node = FiniteDifferenceRegularization(n, order, adaptive_reg_weighting="node")
    with jax.experimental.enable_x64():
        template = np.arange(n**2).reshape(n, n)
        s = np.cos(template)
        for rho in (0.0, 3.0):
            scale = source_template_scale_map(
                template,
                n,
                rho,
                envelope=envelope,
                ref_percentile=100,
            )
            u = template / template.max()
            if envelope == "asinh":
                d = np.exp(rho / 2 * (1 - np.arcsinh(u / 0.08) / np.arcsinh(12.5)))
            else:
                d = 1 / (u + (1 - u) * np.exp(-rho / 2))
            expected = difference_sum(s, d**2, order)
            matrix = prior.matrix(scale=scale, dtype=jnp.float64)
            z = (s * d).ravel()
            transformed = matrix / np.outer(d, d)
            np.testing.assert_allclose(z @ transformed @ z, expected, rtol=1e-6)
            if order == "zero-order" or rho == 0:
                np.testing.assert_array_equal(
                    matrix, node.matrix(scale=scale, dtype=jnp.float64)
                )
            action = jax.jit(prior.matvec_free)(jnp.asarray(s.ravel()), scale=scale)
            np.testing.assert_allclose(action, matrix @ s.ravel(), atol=1e-12)
            factor = prior.apply_factor_free(
                jnp.eye(n**2), prior.make_reg_data(scale=scale)
            )
            np.testing.assert_allclose(factor.T @ factor, matrix, atol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("order", ["first-order", "second-order"])
@pytest.mark.parametrize("n", [2, 5])
def test_precision_submatrices_and_normalization(order, n):
    prior = FiniteDifferenceRegularization(
        n, order, adaptive_reg_weighting="derivative"
    )
    with jax.experimental.enable_x64():
        d = jnp.linspace(1, 5, n**2)
        matrix = np.asarray(prior.matrix(scale=d))
        np.testing.assert_array_equal(matrix, matrix.T)
        assert np.linalg.eigvalsh(matrix).min() > 0
        reconstructed = np.diag(np.asarray(prior.diag_R(scale=d))).copy()
        for offset, band in prior.scaled_off_diagonal_bands(
            prior.make_reg_data(scale=d), 1.0
        ):
            upper = np.diag(np.asarray(band[:-offset]), k=offset)
            reconstructed += upper + upper.T
        np.testing.assert_allclose(reconstructed, matrix, atol=1e-12)
        blocks = prior.block_matrices(scale=d, block_size=2)
        grid = np.arange(n**2).reshape(n, n)
        for block, (y, x) in zip(blocks, np.ndindex((n + 1) // 2, (n + 1) // 2)):
            ids = grid[2 * y : 2 * y + 2, 2 * x : 2 * x + 2].ravel()
            np.testing.assert_allclose(block, matrix[np.ix_(ids, ids)], atol=1e-12)
        np.testing.assert_allclose(
            prior.logdet_free(scale=d, exact=True),
            np.linalg.slogdet(matrix)[1],
            rtol=1e-12,
        )


@pytest.mark.unit
@pytest.mark.parametrize("order", ["zero-order", "first-order", "second-order"])
@pytest.mark.parametrize("envelope", ["asinh", "pow1"])
def test_luminosity_strength_gradient_in_both_coordinates(order, envelope):
    n = 3
    prior = FiniteDifferenceRegularization(
        n, order, adaptive_reg_weighting="derivative"
    )
    u = np.arange(n**2).reshape(n, n) / 8
    values = np.cos(7 * u)

    def reference(rho):
        if envelope == "asinh":
            d = np.exp(rho / 2 * (1 - np.arcsinh(u / 0.08) / np.arcsinh(12.5)))
        else:
            d = 1 / (u + (1 - u) * np.exp(-rho / 2))
        return np.array([difference_sum(s, d**2, order) for s in (values, values / d)])

    def energies(rho):
        d = source_template_scale_map(u, n, rho, envelope=envelope, ref_percentile=100)
        s = jnp.asarray(values.ravel())
        return jnp.stack(
            [
                prior.quadratic_form_free(s, scale=d),
                prior.quadratic_form_free(s / d, scale=d),
            ]
        )

    with jax.experimental.enable_x64():
        derivative = jax.jit(jax.jacfwd(energies))
        h = 1e-5
        right = (reference(h) - reference(0)) / h
        central = (reference(2 + h) - reference(2 - h)) / (2 * h)
        np.testing.assert_allclose(derivative(0.0), right, rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(derivative(2.0), central, rtol=2e-5, atol=1e-5)
