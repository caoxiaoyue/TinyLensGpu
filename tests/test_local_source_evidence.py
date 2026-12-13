"""Local determinant approximations for proposal-dependent source priors."""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_dense_source_evidence import MASK, NOISE, model, precision
from tests.test_matrix_free_source import operator_model


ARGS = ("mixture_cdf", "metric_energy", 2, "derivative")


def test_overlap_moving_windows():
    with jax.experimental.enable_x64():
        fit = operator_model(*ARGS, evidence_logdet="overlap", evidence_block_size=1)
        fit.pcg_rtol = 1e-11
        theta = jnp.array([0.13])
        score = jax.jit(fit)
        actual = score(theta)
        dense = model(*ARGS)
        result, diag = dense.evaluate_with_diagnostics(theta)
        with ck.ActiveContext(dense):
            dense.fill_params(theta)
            design, _ = dense.sim_obj.design_matrix(source_bbox=result.source_bbox)
        d = np.asarray(diag.regularization_scale).ravel()
        prior = precision(result.source_grid, d, *ARGS[1:], 3.7)
        f = np.asarray(design) / NOISE[~MASK, None]
        posterior = prior + f.T @ f

        def ratio(ids):
            idx = np.ix_(ids, ids)
            return np.linalg.slogdet(posterior[idx])[1] - np.linalg.slogdet(prior[idx])[1]

        # Complete 2x2 windows minus shared strips plus shared corners.
        nodes = np.arange(16).reshape(4, 4)
        local = sum(
            sign * ratio(nodes[y:y+h, x:x+w].ravel())
            for h, w, sign in [(2, 2, 1), (1, 2, -1), (2, 1, -1), (1, 1, 1)]
            for y in range(2-h, 3)
            for x in range(2-w, 3)
        )
        error = 0.5 * (ratio(nodes.ravel()) - local)
        print("Overlap", actual, "dense error", error)
        np.testing.assert_allclose(actual, result.log_evidence + error, atol=1e-8, rtol=0)
