import jax
import jax.numpy as jnp
import numpy as np
import pytest
from TinyLensGpu.Inference.build_likelihood import make_likelihood
from TinyLensGpu.ObservationModel import FastNNLSOptions
from .test_joint_model import make_model


def test_selection_boundaries():
    assert FastNNLSOptions('jax', 2.).algorithm == 'auto'
    with pytest.raises(ValueError,match='CUDA'):
        FastNNLSOptions('jax', algorithm='block_schur')
    auto = FastNNLSOptions()
    forced = FastNNLSOptions(algorithm='block_schur')
    for args in [(jnp.float32,8193,1), (jnp.float32,1,65), (jnp.float32,0,1),
                 (jnp.float32,1,0), (jnp.float64,1,1)]:
        assert not auto.use_joint(*args)
        with pytest.raises(ValueError,match='block_schur'):
            forced.use_joint(*args)
    assert not auto.use_joint(jnp.float32,1,1,structured=False)
    with jax.disable_jit():
        assert not auto.use_joint(jnp.float32,1,1)
    for n in (1,8192):
        for m in (1,64):
            assert auto.use_joint(jnp.float32,n,m) == (jax.default_backend()=='gpu')


def test_auto_public_and_dtype():
    model = make_model('mixed', algorithm='auto', dynamic=True)
    t = jnp.asarray(model.get_values(),jnp.float32)
    result = jax.jit(model.evaluate)(t)
    assert (result.solver_info is not None) == (jax.default_backend()=='gpu')
    np.testing.assert_allclose(jax.jit(model)(t),result.log_evidence,atol=2e-4)
    standard = make_model('mixed',algorithm='standard',dynamic=True)
    assert jax.jit(standard.evaluate)(t).solver_info is None
    with jax.default_device(jax.devices('cpu')[0]):
        cpu = make_model('mixed',algorithm='auto',dynamic=True)
        assert jax.jit(cpu.evaluate)(jnp.asarray(np.asarray(t))).solver_info is None
    if jax.default_backend()=='gpu':
        forced = make_model('mixed',dynamic=True)
        host = np.asarray(t,float)
        with pytest.raises(ValueError,match='float32'):
            make_likelihood(forced)(host)
        assert np.isfinite(make_likelihood(forced,dtype=jnp.float32)(host))


def test_double_proposal_retains_precision():
    from TinyLensGpu.utils.fast_nnls.precision import enable_x64

    with enable_x64():
        auto = make_model('mixed', algorithm='auto', dynamic=True)
        theta = jnp.asarray(auto.get_values(), jnp.float64)
        result = jax.jit(auto.evaluate)(theta)
        assert result.log_evidence.dtype == jnp.float64
        assert np.isfinite(result.log_evidence) and result.solver_info is None
        with pytest.raises(ValueError, match='float32'):
            jax.jit(make_model('mixed', dynamic=True))(theta)
