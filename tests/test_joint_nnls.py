"""CUDA correction and feasibility checks independent of example models."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from . import joint_reference as ref
from TinyLensGpu.utils.fast_nnls.joint import solve

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')


def test_exhausted_initial_budget_requires_audited_correction():
    rng = np.random.default_rng(703)
    design = rng.normal(size=(128, 70)).astype('f')
    data = rng.normal(size=128).astype('f')
    reg = np.eye(65, dtype='f')
    noise = np.ones_like(data)
    h, b, a, _ = ref.normal(design, reg, .01, data, noise)
    x = ref.chol_nnls(h, b)

    @jax.jit
    def run(matrix):
        system = solve.assemble(matrix, jnp.asarray(reg), .01, jnp.asarray(data), jnp.asarray(noise))
        return solve.solve(system, max_steps=0)

    result = jax.device_get(run(design))
    assert result.success and result.retry != 0
    errors = ref.errors(h, b, a, result.x, x, len(reg))
    assert errors['min_x'] >= 0
    for key in ('source', 'gap', 'total', 'kkt'):
        assert abs(errors[key]) <= ref.LIMITS[key]
    assert abs(result.halfdet - ref.halfdet(h)) < ref.LIMITS['halfdet']
