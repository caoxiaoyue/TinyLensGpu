"""Spatial block Jacobi must leave the physical source problem unchanged."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.inversion.spatial_blocks import spatial_blocks

from .test_unstructured_pcg import fit, objective


@pytest.mark.parametrize("method", [None, "graph", "mls"])
def test_spatial_blocks_preserve_reconstruction_across_regrouping(method):
    with jax.experimental.enable_x64():
        jacobi = fit(method=method)
        block = fit(method=method, preconditioner_type="block", block_size=9)
        theta = jacobi.get_values()

        def evaluate(model):
            def solve(params):
                result = model.reconstruct(params)
                curvature, _ = model.source_curvature(params)
                source = result.source_pixels
                image = result.model_image[model.unmask]
                energy = source @ curvature.matvec(source) + jnp.sum(
                    model.data_1d * (model.data_1d - 2 * image) / model.noise_1d**2
                )
                return objective(result), (result, energy)

            return jax.jit(jax.value_and_grad(solve, has_aux=True))

        reference, trial = map(evaluate, (jacobi, block))
        # A pair of nodes changes group across this narrow shear interval.
        memberships = []
        for shear in (0.05109, 0.05111):
            params = theta.at[0].set(shear)
            (_, (expected, energy)), grad = reference(params)
            (_, (actual, block_energy)), block_grad = trial(params)
            assert expected.solver_info.converged and actual.solver_info.converged
            groups = spatial_blocks(actual.source_grid.nodes, 9)
            memberships.append(
                np.argsort(np.asarray(groups).ravel())[: len(actual.source_pixels)] // 9
            )
            np.testing.assert_allclose(block_energy, energy, rtol=1e-10)
            np.testing.assert_allclose(
                actual.source_pixels, expected.source_pixels, rtol=1e-5, atol=1e-7
            )
            np.testing.assert_allclose(
                actual.model_image, expected.model_image, atol=1e-7
            )
            assert np.isfinite(grad).all() and np.isfinite(block_grad).all()
            np.testing.assert_allclose(block_grad, grad, rtol=1e-5, atol=1e-8)
            print(method, shear, energy, block_energy, grad, block_grad)
        assert np.any(memberships[0] != memberships[1])


@pytest.mark.parametrize("method", [None, "graph", "mls"])
def test_one_small_block_solves_the_frozen_problem_in_one_step(method):
    # Cover every column in this tiny reference so any omitted within-block
    # PSF, subpixel or prior cross term is visible in the true residual.
    with jax.experimental.enable_x64():
        model = fit(
            method=method,
            frozen=True,
            preconditioner_type="block",
            block_size=56,
        )
        model.pcg_max_iter = 1
        result = jax.jit(model.reconstruct)(model.get_values())
        assert result.solver_info.converged
        assert result.solver_info.n_iter == 1


@pytest.mark.parametrize("size", [0, -1, 2.5, True])
def test_invalid_block_size_is_rejected(size):
    with pytest.raises(ValueError, match="block_size"):
        fit(preconditioner_type="block", block_size=size)
