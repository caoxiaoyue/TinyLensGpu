"""Unit tests for SamplingConfig default chunk resolution and evidence_floor forwarding."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference.build_likelihood import default_vectorized_chunk_size
from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, SIE
from TinyLensGpu.example_support.sampling import SamplingConfig, run_sampling


def _make_operator_likelihood(*, reg_type: str = "first-order", evidence_logdet: str = "slq"):
    npix, dpix = 10, 0.1
    y, x = np.indices((npix, npix))
    cx = (x - (npix - 1) / 2.0) * dpix
    cy = (y - (npix - 1) / 2.0) * dpix
    r2 = cx**2 + cy**2
    py, px = np.indices((3, 3)) - 1.0
    psf = np.exp(-0.5 * (px**2 + py**2))
    psf = (psf / psf.sum()).astype(np.float32)
    image = np.exp(-0.5 * ((np.sqrt(r2) - 0.3) / 0.1) ** 2).astype(np.float32)
    noise = np.full((npix, npix), 0.05, dtype=np.float32)
    mask = np.sqrt(r2) > 0.45

    theta_e = ParamU(
        "theta_E", 0.3, prior_type="uniform", prior_settings=[0.2, 0.4], limits=[0.2, 0.4],
    )
    theta_e.to_dynamic()
    log_lam = ParamU(
        "log_lambda_reg", -2.0, prior_type="uniform", prior_settings=[-6.0, 2.0], limits=[-6.0, 2.0],
    )
    log_lam.to_dynamic()
    sie = SIE(theta_E=theta_e, e1=0.05, e2=-0.02, center_x=0.0, center_y=0.0)
    src = PixelizedSourceModel(n=7, log_lambda_reg=log_lam, regularization_type=reg_type)
    phys = PhysicalModel(lens_mass=[sie], source_light=[src], lens_light=[])
    return PixelizedImageProbModelOperator(
        image,
        noise,
        psf,
        dpix,
        phys,
        mask=mask,
        fixed_source_bbox=(-0.4, 0.4, -0.4, 0.4),
        evidence_logdet=evidence_logdet,
        slq_probing_stride=2,
        slq_lanczos_steps=4,
    )


class _DummySampler:
    """Minimal Nautilus-compatible stub recording likelihood evaluations."""

    def __init__(self, prior, loglike, *, n_dim, **kwargs):
        self.prior = prior
        self.loglike = loglike
        self.n_dim = n_dim
        self.kwargs = kwargs
        self.log_z = -5.0
        self.eval_batch = None
        self.eval_scores = None

    def run(self, verbose=True, n_eff=10, **kwargs):
        # Unsorted proposals to exercise batch_sort_param ordering and un-sorting.
        self.eval_batch = np.array(
            [
                [0.35, -2.0],
                [0.25, -2.0],
                [0.30, 25.0],
                [0.22, -2.0],
                [0.38, -2.0],
            ],
            dtype=np.float32,
        )
        self.eval_scores = np.asarray(self.loglike(self.eval_batch))

    def posterior(self):
        samples = self.eval_batch.astype(np.float64)
        log_w = np.full(len(samples), -np.log(len(samples)), dtype=np.float64)
        return samples, log_w, self.eval_scores


@pytest.mark.unit
@pytest.mark.slow
def test_run_sampling_uses_model_default_chunk_size_for_batch_sort_param(capsys, monkeypatch):
    """P2.4b: batch_sort_param works when vectorized_chunk_size=None if model supplies a default."""
    import TinyLensGpu.Inference.build_likelihood as build_likelihood_mod

    lkl = _make_operator_likelihood(reg_type="first-order", evidence_logdet="slq")
    assert default_vectorized_chunk_size(lkl) == 4

    received_batches = []
    orig_make_likelihood = build_likelihood_mod.make_likelihood

    def spy_make_likelihood(*args, **kwargs):
        base_ll = orig_make_likelihood(*args, **kwargs)

        def wrapped(params):
            arr = np.asarray(params)
            if arr.ndim == 2:
                received_batches.append(arr.copy())
            return base_ll(params)

        return wrapped

    monkeypatch.setattr(build_likelihood_mod, "make_likelihood", spy_make_likelihood)

    seen_orders = []
    orig_call = lkl.__call__
    created = []

    def factory(prior, loglike, n_dim, **kwargs):
        sampler = _DummySampler(prior, loglike, n_dim=n_dim, **kwargs)
        created.append(sampler)
        return sampler

    def capture_schedule(_prior, loglike, _names):
        batch = np.array(
            [
                [0.35, -2.0],
                [0.25, -2.0],
                [0.30, -2.0],
                [0.22, -2.0],
                [0.38, -2.0],
            ],
            dtype=np.float32,
        )
        scores = np.asarray(loglike(batch))
        direct = np.asarray([float(orig_call(jnp.asarray(row))) for row in batch])
        np.testing.assert_allclose(scores, direct, rtol=1e-4, atol=1e-3)
        seen_orders.append(scores)

    cfg = SamplingConfig(
        n_live=10,
        n_eff=10,
        vectorized=True,
        n_batch=5,
        vectorized_chunk_size=None,
        batch_sort_param="theta_E",
    )
    stage = run_sampling(
        lkl, cfg, tag="test-default-chunk", sampler_factory=factory, before_sample=capture_schedule,
    )
    assert len(seen_orders) == 1
    assert len(created) == 1
    assert len(received_batches) >= 2
    for batch_seen in received_batches:
        assert np.all(np.diff(batch_seen[:, 0]) >= 0.0)
    assert stage.log_z == -5.0
    out = capsys.readouterr().out
    assert "Batch schedule: sort by theta_E, chunk=4" in out

    # Models without a default chunk size (e.g. block evidence) must still reject None chunk size.
    lkl_block = _make_operator_likelihood(reg_type="first-order", evidence_logdet="block")
    assert default_vectorized_chunk_size(lkl_block) is None
    with pytest.raises(ValueError, match="batch_sort_param requires vectorized sampling"):
        run_sampling(lkl_block, cfg, tag="test-block-reject", sampler_factory=factory)

    # Non-vectorized sampling must still reject batch_sort_param even when model has a default chunk.
    cfg_nonvec = SamplingConfig(
        n_live=10,
        n_eff=10,
        vectorized=False,
        n_batch=None,
        vectorized_chunk_size=None,
        batch_sort_param="theta_E",
    )
    with pytest.raises(ValueError, match="batch_sort_param requires vectorized sampling"):
        run_sampling(lkl, cfg_nonvec, tag="test-nonvec-reject", sampler_factory=factory)


@pytest.mark.unit
def test_sampling_config_forwards_evidence_floor_to_make_likelihood():
    """P2.4b: SamplingConfig.evidence_floor is forwarded to make_likelihood and prunes proposals."""
    lkl = _make_operator_likelihood(reg_type="second-order", evidence_logdet="slq")
    ref_val = float(lkl(jnp.asarray([0.30, -2.0], dtype=jnp.float32)))
    assert np.isfinite(ref_val) and ref_val > -1.0e9
    floor = ref_val - 50.0

    created = []

    def factory(prior, loglike, n_dim, **kwargs):
        sampler = _DummySampler(prior, loglike, n_dim=n_dim, **kwargs)
        created.append(sampler)
        return sampler

    cfg_default = SamplingConfig(n_live=10, n_eff=10, vectorized=True, n_batch=5)
    assert cfg_default.evidence_floor is None

    cfg_floor = SamplingConfig(
        n_live=10,
        n_eff=10,
        vectorized=True,
        n_batch=5,
        evidence_floor=floor,
    )
    run_sampling(lkl, cfg_floor, tag="test-floor", sampler_factory=factory)
    assert len(created) == 1
    scores = created[0].eval_scores
    # Row 2 has log_lambda_reg=25.0 -> pruned to -1e10; other rows stay finite unpruned scores.
    assert float(scores[2]) == -1.0e10
    assert np.all(np.isfinite(scores))
    assert float(scores[0]) > -1.0e9

    # Invalid model + evidence_floor fails eagerly inside run_sampling.
    lkl_first = _make_operator_likelihood(reg_type="first-order", evidence_logdet="slq")
    with pytest.raises(ValueError, match="evidence_floor requires source-only second-order SLQ"):
        run_sampling(lkl_first, cfg_floor, tag="test-floor-bad-model", sampler_factory=factory)
