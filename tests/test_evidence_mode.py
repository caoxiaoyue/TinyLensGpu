"""Evidence convention changes the score, never the fitted system."""
from typing import Any

import jax
import jax.experimental as experimental
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from tests.test_dense_source_evidence import model as build_model
from tests.test_operator_joint_positive import ARGS, foreground


def model(*args, **kwargs) -> Any:
    return build_model(*args, **kwargs)


# JAX moved this context manager out of experimental in newer releases.
enable_x64 = getattr(jax, 'enable_x64', None) or getattr(experimental, 'enable_x64')


@pytest.mark.parametrize('backend,solver', [
    (PixelizedImageProbModel, 'cholesky'),
    (PixelizedImageProbModelOperator, 'pcg'),
])
def test_mode_validation_and_no_foreground(backend, solver):
    options = dict(backend=backend, solver_type=solver, gamma=0.13)
    with pytest.raises(ValueError, match='evidence_mode'):
        model(*ARGS, evidence_mode='other', **options)
    with enable_x64():
        default = model(*ARGS, **options)
        assert default.evidence_mode == 'source_only'
        assert (default.eps_reg if solver == 'cholesky' else default.lens_light_regularization) == 1e-3
        other = model(*ARGS, evidence_mode='joint', **options)
        np.testing.assert_allclose(default(), other(), rtol=0, atol=1e-10)


@pytest.mark.parametrize('solver', ['cholesky', 'nnls', 'jaxnnls'])
def test_dense_reconstruction_does_not_depend_on_score(solver):
    with enable_x64():
        def evaluate(mode):
            fit = model(*ARGS, solver_type=solver, gamma=0.13,
                        lens_light=foreground(), evidence_mode=mode)
            result = fit.evaluate()
            np.testing.assert_allclose(result.log_evidence, fit(), atol=1e-8)
            return result

        default, joint = evaluate('source_only'), evaluate('joint')
        assert not np.isclose(default.log_evidence, joint.log_evidence)
        for name in ('source_pixels', 'lens_amplitudes', 'model_image'):
            np.testing.assert_allclose(getattr(default, name), getattr(joint, name), atol=1e-10)


@pytest.mark.parametrize('method', ['slq', 'overlap', 'block'])
def test_source_only_operator_skips_lens_determinant(method, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('foreground determinant requested for source_only')

    with enable_x64():
        options = dict(backend=PixelizedImageProbModelOperator, solver_type='pcg',
                       gamma=0.13, evidence_logdet=method, block_size=4,
                       evidence_block_size=4, preconditioner_type='block')
        default = model(*ARGS, lens_light=foreground(), **options)
        joint = model(*ARGS, lens_light=foreground(), evidence_mode='joint', **options)
        default.pcg_rtol = joint.pcg_rtol = 1e-11
        monkeypatch.setattr(default, '_logdet_lens_schur', unexpected)
        monkeypatch.setattr(default, '_logdet_block_schur', unexpected)
        result, diag = default.evaluate_with_diagnostics()
        other, joint_diag = joint.evaluate_with_diagnostics()
        assert diag.evidence_valid and joint_diag.evidence_valid
        assert diag.evidence_mode == 'source_only' and joint_diag.evidence_mode == 'joint'
        assert diag.lens_light_regularization_energy == 0
        assert joint_diag.lens_light_regularization_energy > 0
        assert not np.isclose(result.log_evidence, other.log_evidence)
        if method == 'block':
            for fit, info in ((result, diag), (other, joint_diag)):
                terms = (info.chi2 + info.source_regularization_energy
                         + info.lens_light_regularization_energy
                         + info.scaled_curvature_logdet - info.scaled_prior_logdet
                         + np.log(2 * np.pi * np.asarray(default.noise_1d)**2).sum())
                np.testing.assert_allclose(-2 * fit.log_evidence, terms, atol=1e-9)
        for name in ('source_pixels', 'lens_amplitudes', 'model_image'):
            np.testing.assert_allclose(getattr(result, name), getattr(other, name), atol=1e-10)
        if method != 'block':
            dense = model(*ARGS, gamma=0.13, lens_light=foreground())
            np.testing.assert_allclose(result.log_evidence, dense(), rtol=0, atol=1e-7)
