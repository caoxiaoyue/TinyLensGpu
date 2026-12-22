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


def fit(design, reg, lam, log_lam, data, noise, eps, prior, norm, low=None, *, portable=False, paired=False, source_only=False):
    if not portable:
        return _cuda_fit(design, reg, lam, log_lam, data, noise, eps, prior, norm, low, paired, source_only)
    # A GPU-default process may lower this particular function for CPU.
    # Preserve the existing standard JAX solver on that platform only.
    def standard(a, p, strength, log_strength, y, sigma, ld, tail):
        from .. import solver
        n, m = len(p), a.shape[1]-len(p)
        weighted = a / sigma[:, None]
        h = (weighted.T @ weighted).at[:n,:n].add(strength*p)
        h = h.at[n:,n:].add(eps*jnp.eye(m,dtype=a.dtype))
        x, chol, status = solver.solve(h, weighted.T @ (y/sigma), solver.Options(backend='jax'))
        half = jnp.log(jnp.diag(chol)[:n if source_only else n+m]).sum()
        penalty = strength*(x[:n] @ p @ x[:n])
        prior_logdet = ld + n*log_strength
        if not source_only:
            penalty += eps*(x[n:] @ x[n:])
            prior_logdet += m*jnp.log(eps)
        score = norm[0] - half + .5*(prior_logdet-penalty-jnp.sum(((a@x-y)/sigma)**2))
        info = JointInfo(status.converged, status.kkt, status.gap_bound,
                         status.iterations, jnp.int32(0), jnp.zeros_like(score))
        return x, score, info, penalty, prior_logdet, 2*half

    def cuda(a, p, strength, log_strength, y, sigma, ld, tail):
        return _cuda_fit(a, p, strength, log_strength, y, sigma, eps, ld, norm, tail, paired, source_only)

    return jax.lax.platform_dependent(design, reg, lam, log_lam, data, noise, prior, low,
                                      cuda=cuda, default=standard)


def _cuda_fit(design, reg, lam, log_lam, data, noise, eps, prior, norm, low, paired, source_only):
    from . import bridge, solve, derivatives
    inputs = design, reg, lam, log_lam, prior
    design, reg, lam, log_lam, prior = jax.tree.map(jax.lax.stop_gradient, inputs)
    if any(x.dtype != jnp.float32 for x in (design, reg, data, noise, lam)):
        raise ValueError('block_schur requires float32 model inputs')
    system = solve.assemble(design, reg, lam, data, noise, eps, low=low)
    out = solve.solve(system, source_only=source_only)
    score_eps = 0.0 if source_only else eps
    scalars = jnp.stack([lam, log_lam, score_eps, prior, out.halfdet, *norm])
    score, correction, _, penalty, half_prior = bridge.score(
        design, reg, data, noise, out.x, scalars, low
    )
    ok = out.success & jnp.isfinite(score) & jnp.isfinite(correction)
    info = JointInfo(ok, out.kkt, out.gap, out.steps, out.retry, correction)
    x = out.x
    if paired:
        x = derivatives._balance(x, len(reg), derivatives._equal_halves(design, low, len(reg)))
    values = x, score, 2*penalty, 2*half_prior, 2*out.halfdet
    x, score, energy, lp, ld = derivatives.attach(eps, paired, source_only, data, noise, *inputs, low, ok, values)
    return x, score, info, energy, lp, ld
