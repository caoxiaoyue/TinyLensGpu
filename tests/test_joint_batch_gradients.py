"""Check scalar versus mapped derivatives of smooth joint likelihoods."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .test_joint_model import make_model


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')
def test_mapped_gradients():
    model = make_model('mixed', algorithm='auto', dynamic=True)
    theta = jnp.asarray(model.get_values(), dtype=jnp.float32)
    proposals = theta + jnp.array([[0., 0.], [.01, .001], [-.01, -.001], [0., 0.]],
                                  dtype=jnp.float32)
    derivative = jax.grad(model)
    scalar = jax.jit(derivative)
    expected = jnp.stack([scalar(t) for t in proposals])
    actual = jax.jit(jax.vmap(derivative))(proposals)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=3e-4)
