"""
This module provides a simplified likelihood interface using JAX vmap
for efficient batch processing.
"""

# pyright: reportMissingImports=false

from numbers import Integral
from typing import Callable, Optional, NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from jax import jit


class SamplingWords(NamedTuple):
    imaging: jax.Array
    correction: jax.Array
    position: jax.Array
    converged: jax.Array
    retry: jax.Array

    def combine(self, callback=None):
        if isinstance(self.imaging, jax.core.Tracer):
            score = self.imaging + self.position
            return jnp.where(self.converged & jnp.isfinite(score), score, -jnp.inf)
        words = jax.device_get(self)
        if callback is not None:
            callback(words)
        score = (np.asarray(words.imaging, np.float64) + np.asarray(words.correction, np.float64)
                 + np.asarray(words.position, np.float64))
        return np.where(words.converged & np.isfinite(score), score, -np.inf)


DEFAULT_OVERLAP_CHUNK_SIZE = 8
DEFAULT_SLQ_CHUNK_SIZE = 16
# Cap simultaneous zero-order Golub-Kahan Krylov basis vectors (chunk * n_probes * k_zero)
# in VRAM: default stride=4 (16 probes), steps=12 (k_zero=48) -> 768 vectors/proposal,
# giving chunk=4 (3,072 vectors instead of 12,288 at chunk=16).
DEFAULT_SLQ_ZERO_ORDER_VECTOR_BUDGET = 3072


def _zero_order_slq_chunk_size(likelihood_obj) -> int:
    """Choose a VRAM-safe chunk size for zero-order Golub-Kahan SLQ."""
    stride = getattr(likelihood_obj, "slq_probing_stride", None)
    steps = getattr(likelihood_obj, "slq_lanczos_steps", None)
    stride = 4 if stride is None else max(1, int(stride))
    steps = 12 if steps is None else max(1, int(steps))
    n_source = None
    sim_obj = getattr(likelihood_obj, "sim_obj", None)
    if sim_obj is not None and hasattr(sim_obj, "n_source_pixels"):
        n_source = int(sim_obj.n_source_pixels)
    n_probes = stride * stride
    k_zero = 4 * steps
    if n_source is not None and n_source > 0:
        n_probes = min(n_source, n_probes)
        k_zero = min(n_source, k_zero)
    vectors_per_proposal = max(1, n_probes * k_zero)
    return max(
        1,
        min(
            DEFAULT_SLQ_CHUNK_SIZE,
            DEFAULT_SLQ_ZERO_ORDER_VECTOR_BUDGET // vectors_per_proposal,
        ),
    )


def default_vectorized_chunk_size(likelihood_obj) -> int | None:
    """Return the implicit proposal chunk used for this likelihood."""
    evidence = getattr(likelihood_obj, "evidence_logdet", None)
    if evidence == "overlap":
        return DEFAULT_OVERLAP_CHUNK_SIZE
    if evidence == "slq":
        order = getattr(likelihood_obj, "reg_type", None)
        if order == "first-order":
            # Post-decoupling forward probe vmap saturates GPU compute at chunk=4;
            # larger chunks regress throughput and hit cache cliffs on 128x128 grids.
            return 4
        if order == "second-order":
            # Chunk=2 improves 80x80 and 128x128 throughput without spilling while
            # staying strictly below chunks >= 4 where row-paired CR can trigger
            # bandwidth saturation and register spilling on GPUs such as RTX 5080.
            return 2
        if order == "zero-order":
            return _zero_order_slq_chunk_size(likelihood_obj)
        return DEFAULT_SLQ_CHUNK_SIZE
    return None


def make_likelihood(
    likelihood_obj,
    *,
    vectorized: bool = False,
    dtype: Optional[jnp.dtype] = None,
    vectorized_chunk_size: Optional[int] = None,
    evidence_floor: float | None = None,
    sampling_callback: Optional[Callable] = None,
) -> Callable:
    """
    Create Nautilus-compatible log-likelihood function with JAX vmap.
    
    This function creates a likelihood wrapper that:
    1. Takes parameter arrays (from prior transformation)
    2. Calls the likelihood object with those parameters
    3. Returns log-likelihood values
    4. Uses JAX vmap for efficient batch processing (10-100x speedup)
    
    Parameters
    ----------
    likelihood_obj : ck.Module
        Likelihood object (must be a caskade Module) with __call__ method
        that computes log-likelihood (e.g., an ImageProbModel).
    vectorized : bool, optional
        Whether to support batched evaluation (default: False)
        If True, uses JAX vmap for efficient vectorization.
    dtype : optional
        Explicit input precision, e.g. ``jnp.float32`` for mixed CUDA NNLS.
        Omit to retain the JAX input dtype. This does not change global x64.
    vectorized_chunk_size : int, optional
        Maximum number of samples evaluated by one internal ``vmap``. The
        sampler still submits and receives the original batch as a whole, but
        JAX executes it in chunks via ``lax.map`` to cap accelerator memory.
        Overlap defaults to chunks of 8 proposals (bounded by ChromaticOverlap
        window batching). Second-order SLQ defaults to 2 proposals (avoid
        overriding second-order SLQ to chunks ``>= 4``, which risks row-paired
        CR bandwidth/register-spilling throughput cliffs on GPUs such as RTX
        5080). First-order SLQ defaults to 4 and zero-order SLQ scales its
        chunk size by ``n_probes * k_zero`` (default 4 for ``stride=4,
        lanczos_steps=12``, up to 16 for smaller budgets). Pass an integer to
        override.
    evidence_floor : float, optional
        Absolute lower limit from a calibrated reference for source-only
        second-order SLQ. A proposal can be pruned if its evidence upper
        bound is below this limit. The default evaluates every proposal.
    
    Returns
    -------
    callable
        Log-likelihood function compatible with nested samplers
    
    Notes
    -----
    This implementation uses JAX ``vmap`` directly, or batched ``lax.map``
    when ``vectorized_chunk_size`` is configured:
    - 10-100x faster than Python loops
    - Fully JIT compiled
    - GPU accelerated
    - Requires stateless likelihood computation (use an object whose __call__ is JIT/vmap-safe)
    
    Examples
    --------
    >>> loglike = make_likelihood(prob_model, vectorized=True)
    >>> # Use with Nautilus
    >>> sampler = Sampler(prior, loglike, n_dim=ndim, vectorized=True)
    """

    
    if evidence_floor is not None:
        from TinyLensGpu.ObservationModel.LensImage._evidence_floor import (
            validate_evidence_floor_value,
        )

        evidence_floor = validate_evidence_floor_value(
            evidence_floor, allow_tracer=False,
        )
        validator = getattr(likelihood_obj, "_validate_evidence_floor", None)
        if validator is None:
            raise ValueError(
                "evidence_floor requires source-only second-order SLQ"
            )
        validator(evidence_floor)

    sampling_terms = getattr(likelihood_obj, 'sampling_terms', likelihood_obj)

    @jit
    def loglike_fn(theta):
        """
        Evaluate likelihood object on one parameter vector.

        Parameters
        ----------
        theta : array_like
            Parameter vector in physical space.

        Returns
        -------
        jnp.ndarray | float
            Log-likelihood returned by ``likelihood_obj``.
        """
        if evidence_floor is None:
            return sampling_terms(theta)
        return likelihood_obj(theta, evidence_floor=evidence_floor)
    
    if vectorized_chunk_size is not None:
        if isinstance(vectorized_chunk_size, bool) or not isinstance(
            vectorized_chunk_size, Integral
        ):
            raise TypeError("vectorized_chunk_size must be an integer")
        vectorized_chunk_size = int(vectorized_chunk_size)
        if vectorized_chunk_size <= 0:
            raise ValueError("vectorized_chunk_size must be a positive integer")

    batch_loglike = None
    if vectorized:
        if vectorized_chunk_size is None:
            vectorized_chunk_size = default_vectorized_chunk_size(likelihood_obj)
        if vectorized_chunk_size is None:
            batch_loglike = jit(jax.vmap(loglike_fn))
        elif vectorized_chunk_size == 1:
            batch_loglike = jit(lambda theta: jax.lax.map(loglike_fn, theta))
        else:
            # lax.map with batch_size performs a vmap over bounded chunks and
            # concatenates the results without materialising the full batch's
            # intermediate solver state at once.
            batch_loglike = jit(
                lambda theta: jax.lax.map(
                    loglike_fn, theta, batch_size=vectorized_chunk_size
                )
            )
    
    def loglike(params):
        """
        Evaluate likelihood for one sample or a batch.

        Parameters
        ----------
        params : array_like
            Single sample ``(ndim,)`` or batch ``(batch, ndim)``.

        Returns
        -------
        float | jnp.ndarray
            Scalar for single input, vector of log-likelihoods for batched input.
        """
        options = getattr(likelihood_obj, 'fast_nnls_options', None)
        if (getattr(options, 'algorithm', None) == 'block_schur'
                and getattr(likelihood_obj, 'solver_type', None) == 'nnls'
                and (dtype if dtype is not None else getattr(params, 'dtype', None)) == jnp.float64):
            raise ValueError('block_schur requires float32; explicitly select dtype=jnp.float32')
        theta = jnp.asarray(params, dtype=dtype) if dtype is not None else jnp.asarray(params)

        # Batch evaluation using vmap if requested and input is 2D
        if vectorized and theta.ndim > 1 and batch_loglike is not None:
            result = batch_loglike(theta)
            return result.combine(sampling_callback) if isinstance(result, SamplingWords) else result
        
        # Single evaluation (fallback for 1D or non-vectorized)
        res = loglike_fn(theta)
        if isinstance(res, SamplingWords):
            res = res.combine(sampling_callback)
        return res if isinstance(res, jax.core.Tracer) else float(res)
    
    return loglike
