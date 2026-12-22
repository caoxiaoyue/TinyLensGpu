"""Dense source/lens-light NNLS. No CUDA initialization on import."""
from functools import lru_cache
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .. import _cuda_error


class JointInfo(NamedTuple):
    converged: jax.Array
    kkt: jax.Array
    gap: jax.Array
    steps: jax.Array
    retry: jax.Array
    correction: jax.Array

    @property
    def gradient_valid(self):
        return self.converged


@lru_cache(None)
def prepare():
    error = _cuda_error()
    if error:
        raise RuntimeError(f'block_schur requires CUDA: {error}')
    from . import bridge
    return bridge.register()


def fit(design, reg, lam, log_lam, data, noise, eps, prior, norm, low=None):
    from . import bridge, solve
    if any(x.dtype != jnp.float32 for x in (design, reg, data, noise, lam)):
        raise ValueError('block_schur requires float32 model inputs')
    system = solve.assemble(design, reg, lam, data, noise, eps, low=low)
    out = solve.solve(system)
    scalars = jnp.stack([lam, log_lam, eps, prior, out.halfdet, *norm])
    score, correction, _, penalty, half_prior = bridge.score(
        design, reg, data, noise, out.x, scalars, low
    )
    ok = out.success & jnp.isfinite(score) & jnp.isfinite(correction)
    info = JointInfo(ok, out.kkt, out.gap, out.steps, out.retry, correction)
    return out.x, score, info, 2*penalty, 2*half_prior, 2*out.halfdet
