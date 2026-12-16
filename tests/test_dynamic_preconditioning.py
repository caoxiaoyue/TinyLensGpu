"""Moving precision preconditioners versus small dense systems."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.inversion.metric_energy import SourceRegularization


def moving_prior(scale):
    return SourceRegularization(
        7,
        "second-order",
        regularization_geometry="metric_energy",
        adaptive_reg_weighting_scheme="derivative",
        source_bbox=None,
        source_axes=(np.linspace(0, 1, 7) ** 1.4, np.linspace(0, 1, 7) ** 1.2),
        scale=scale,
        strength=1.0,
    )


def test_ragged_principal_blocks():
    with jax.experimental.enable_x64():
        for power in (1, 2):
            scale = jnp.linspace(0.4, 1.3, 49) ** power
            prior = moving_prior(scale)
            reference = prior.matrix() / jnp.outer(scale, scale)
            bands = prior.bands(dtype=jnp.float64, inv_scale=1 / scale)
            blocks, indices = bands.principal_blocks(7, 3)
            for block, ids in zip(blocks, indices):
                np.testing.assert_allclose(
                    block, reference[np.ix_(ids, ids)], atol=1e-10
                )


def test_moving_galerkin_actions():
    from TinyLensGpu.utils.gmg_preconditioner import (
        StaticGMGHierarchy,
        apply_gmg,
        build_gmg_preconditioner,
    )

    with jax.experimental.enable_x64():
        hierarchy = StaticGMGHierarchy(7, "second-order", sizes=(7, 4, 2))
        data = jnp.linspace(2, 10, 49)
        for strength in (0.3, 70.0):
            scale = jnp.linspace(0.4, 1.3, 49) ** (1 + strength / 70)
            prior = moving_prior(scale)
            reference = jnp.diag(data) + strength * prior.matrix() / jnp.outer(
                scale, scale
            )
            gmg = build_gmg_preconditioner(
                hierarchy,
                data.reshape(7, 7),
                strength,
                scaled_bands=prior.bands(dtype=jnp.float64, inv_scale=1 / scale),
            )
            for level, p in enumerate(
                hierarchy.arrays_for_dtype(data.dtype)["P1ds"], 1
            ):
                transfer = np.kron(p, p)
                reference = transfer.T @ reference @ transfer
                probe = jnp.linspace(-1, 1, len(reference))
                np.testing.assert_allclose(
                    gmg.level_action(level, probe),
                    reference @ probe,
                    atol=1e-9,
                )
            inverse = jax.vmap(lambda x: apply_gmg(gmg, x))(jnp.eye(49))
            np.testing.assert_allclose(inverse, inverse.T, atol=1e-12)
            assert np.linalg.eigvalsh(inverse).min() > 0


@pytest.mark.parametrize("order", [1, 2, 0])
def test_moving_solutions(order):
    from tests.test_dense_source_evidence import model
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    from TinyLensGpu.Inference import ParamU

    args = "mixture_cdf", "metric_energy", order, "derivative"
    proposals = [
        (0.08, 3.7, 1.0),
        (0.16, 3.7, 1.0),
        (0.16, 3.7, 4.0),
        (0.16, 1e4, 4.0),
        (0.08, 1e4, 4.0),
    ]
    with jax.experimental.enable_x64():
        expected = []
        for gamma, strength, rho in proposals:
            dense = model(*args, n=12, rho=rho, strength=strength)
            expected.append(
                np.asarray(dense.evaluate(jnp.array([gamma])).source_pixels)
            )

    with jax.experimental.disable_x64():
        for kind in ("block", "gmg", "jacobi"):
            weight = ParamU("adaptive_reg_rho", 1.0, limits=[0.0, 10.0])
            weight.to_dynamic()
            fit = model(
                *args,
                n=12,
                rho=weight,
                backend=PixelizedImageProbModelOperator,
                solver_type="pcg",
                preconditioner_type=kind,
                block_size=4,
            )
            fit.source_model.log_lambda_reg.to_dynamic()
            fit.pcg_max_iter = 1500
            if order == 0:
                # Weak area-weighted diagonals amplify residuals in faint pixels.
                fit.pcg_rtol = 1e-7
            solve = jax.jit(fit.reconstruct)
            for (gamma, strength, rho), ref in zip(proposals, expected):
                result = solve(jnp.array([gamma, np.log(strength), rho]))
                info = result.solver_info
                assert info.converged, info
                assert result.source_pixels.dtype == jnp.float32
                error = np.linalg.norm(
                    np.asarray(result.source_pixels) - ref
                ) / np.linalg.norm(ref)
                print(
                    order,
                    kind,
                    gamma,
                    strength,
                    rho,
                    int(info.n_iter),
                    error,
                    flush=True,
                )
                assert error < (1e-3 if order == 2 else 1e-4)


def test_dirichlet_damping_preserves_precision():
    from TinyLensGpu.utils.cg_solver import build_dirichlet_masked_gmg
    from TinyLensGpu.utils.gmg_preconditioner import (
        StaticGMGHierarchy,
        build_gmg_preconditioner,
    )

    with jax.experimental.enable_x64():
        scale = jnp.linspace(0.4, 1.3, 49)
        prior = moving_prior(scale)
        data = jnp.linspace(2, 10, 49)
        gmg = build_gmg_preconditioner(
            StaticGMGHierarchy(7, "second-order", sizes=(7, 4)),
            data.reshape(7, 7),
            5.0,
            scaled_bands=prior.bands(dtype=data.dtype, inv_scale=1 / scale),
        )
        free = jnp.arange(49) % 3 != 0
        damped = build_dirichlet_masked_gmg(gmg, free, 2.0)
        matrix = jnp.diag(data) + 5 * prior.matrix() / jnp.outer(scale, scale)
        probe = jnp.linspace(-1, 1, 49)
        np.testing.assert_allclose(
            gmg.level_action(0, probe), matrix @ probe, atol=1e-10
        )
        np.testing.assert_allclose(damped.diag_flat, matrix.diagonal())
        np.testing.assert_allclose(
            damped.level_action(0, probe),
            matrix @ probe + 2 * (~free) * matrix.diagonal() * probe,
            atol=1e-10,
        )
