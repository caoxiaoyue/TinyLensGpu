import math
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from TinyLensGpu.Inference.base import AbstractInference
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from .test_joint_model import make_model


class Host(AbstractInference):
    def run(self):
        raise NotImplementedError


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')
def test_compensation_and_invalid_neighbor(monkeypatch):
    m = make_model('mixed', dynamic=True, algorithm='auto')
    t = np.asarray(m.get_values(),dtype='f')
    monkeypatch.setattr(m, '_has_pos_penalty', True)
    monkeypatch.setattr(type(m), '_position_likelihood_penalty_jax', lambda self: jnp.float32(-105.5))
    observed = []
    f = make_likelihood(m,vectorized=True,dtype=jnp.float32,sampling_callback=observed.append)
    score = f(t)
    words = observed.pop()
    assert words.correction != 0
    assert score == math.fsum([float(words.imaging),float(words.correction),-105.5])
    assert jax.jit(f)(t).dtype == jnp.float32
    host = Host(m)
    # Separate compilations re-render the ordinary (nonordered) subgrid.
    host_score = host.likelihood(t)
    assert host_score != float(np.float32(host_score))
    np.testing.assert_allclose(host_score, score, atol=3e-5)
    proposals = np.stack([t,t,t])
    proposals[1,1] = -1
    batch = f(proposals)
    assert batch.dtype == np.float64 and np.isneginf(batch[1])
    np.testing.assert_allclose(batch[[0,2]],score,atol=3e-5)
    np.testing.assert_allclose(batch,host.likelihood(proposals),atol=3e-5)
    np.testing.assert_array_equal(observed[-1].converged,[True,False,True])
