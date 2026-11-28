"""
This module provides a simplified likelihood interface using JAX vmap
for efficient batch processing.
"""

# pyright: reportMissingImports=false

from numbers import Integral
from typing import Callable, Optional
import jax
import jax.numpy as jnp
import numpy as np
from jax import jit


DEFAULT_OVERLAP_CHUNK_SIZE = 1
DEFAULT_SLQ_CHUNK_SIZE = 16


def default_vectorized_chunk_size(likelihood_obj) -> int | None:
    """Return the implicit proposal chunk used for this likelihood."""
    evidence = getattr(likelihood_obj, "evidence_logdet", None)
    if evidence == "overlap":
        return DEFAULT_OVERLAP_CHUNK_SIZE
    if evidence == "slq":
        order = getattr(likelihood_obj, "reg_type", None)
        if order == "first-order":
            return 4
        if order == "second-order":
            # Limit live factors for the large row-paired source system.
            return 1
        return DEFAULT_SLQ_CHUNK_SIZE
    return None


def make_likelihood(
    likelihood_obj,
    *,
    vectorized: bool = False,
    dtype: Optional[jnp.dtype] = None,
    vectorized_chunk_size: Optional[int] = None,
    evidence_floor: float | None = None,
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
    vectorized_chunk_size : int, optional
        Maximum number of samples evaluated by one internal ``vmap``. The
        sampler still submits and receives the original batch as a whole, but
        JAX executes it in chunks via ``lax.map`` to cap accelerator memory.
        Overlap and second-order SLQ default to chunks of 1 proposal.
        First-order SLQ defaults to 4 and zero-order SLQ to 16. Pass an integer
        to override.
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
        if isinstance(evidence_floor, (bool, np.bool_)):
            raise ValueError("evidence_floor must be finite")
        floor_arr = np.asarray(evidence_floor)
        if floor_arr.ndim != 0 or floor_arr.dtype == np.bool_:
            raise ValueError("evidence_floor must be finite")
        try:
            is_real = bool(
                np.issubdtype(floor_arr.dtype, np.floating)
                or np.issubdtype(floor_arr.dtype, np.integer)
                or jnp.issubdtype(floor_arr.dtype, jnp.floating)
            )
        except TypeError:
            is_real = False
        if not is_real or not bool(np.isfinite(floor_arr)):
            raise ValueError("evidence_floor must be finite")
        evidence_floor = float(floor_arr.item())
        validator = getattr(likelihood_obj, "_validate_evidence_floor", None)
        if validator is None:
            raise ValueError(
                "evidence_floor requires source-only second-order SLQ"
            )
        validator(evidence_floor)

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
            return likelihood_obj(theta)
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
        theta = jnp.asarray(params, dtype=dtype) if dtype is not None else jnp.asarray(params)

        # Batch evaluation using vmap if requested and input is 2D
        if vectorized and theta.ndim > 1 and batch_loglike is not None:
            return batch_loglike(theta)
        
        # Single evaluation (fallback for 1D or non-vectorized)
        res = loglike_fn(theta)
        return float(res)
    
    return loglike
