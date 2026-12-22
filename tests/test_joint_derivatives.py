"""Differentiate the locally free solution, not the active-set iterations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from .test_joint_model import make_model


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')
@pytest.mark.parametrize('kind',['gaussian','mixed'])
def test_smooth_public_response(kind):
    m = make_model(kind,dynamic=True)
    t = jnp.asarray(m.get_values())
    v = jnp.asarray([.5,.04],dtype=t.dtype)

    def fit(p):
        result = m.evaluate(p)  # type: ignore[call-arg]  # Caskade parameter injection
        return jnp.concatenate([jnp.atleast_1d(result.log_evidence), result.source_pixels,
                                result.lens_amplitudes, result.model_image.ravel()])

    value, dot = jax.jit(lambda p: jax.jvp(fit,(p,),(v,)))(t)
    cot = jnp.cos(jnp.arange(value.size,dtype=t.dtype))
    grad = jax.jit(jax.grad(lambda p: cot @ fit(p)))(t)
    np.testing.assert_allclose(grad@v, dot@cot, rtol=2e-4,atol=2e-5)
    run = jax.jit(fit)
    h = .01
    fd = (run(t+h*v)-run(t-h*v))/(2*h)
    np.testing.assert_allclose(dot[0],fd[0],rtol=.003,atol=.002)
    np.testing.assert_allclose(dot[1:],fd[1:],rtol=.01,atol=2e-4)
