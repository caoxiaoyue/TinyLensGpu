"""Full parameter-space whitening and endpoint evidence for device L-BFGS."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from scipy.optimize import OptimizeResult

from . import _potential_lbfgs_solver as solver
from ._potential_lbfgs_response import _Response
from .potential_correction_lbfgs import (
    _LBFGSB_OPTIONS,
    _Endpoint,
    _require_factor,
    _scaled_cholesky,
)


class _Reference(NamedTuple):
    gram: jax.Array
    source_precision: jax.Array
    source_logdet: jax.Array
    potential_roughness: jax.Array


class _Transform(NamedTuple):
    first: jax.Array
    second: jax.Array
    coupling: jax.Array
    scale: jax.Array


class _Coordinates(NamedTuple):
    transform: _Transform
    prior: jax.Array
    prior_logdet: jax.Array


@jax.jit
def _coordinates(weights, reference):
    """Factor the *full* undamped reference GN matrix for these strengths."""
    ls, l4, l0 = weights
    rough = reference.potential_roughness
    potential = l4 * rough + l0 * jnp.eye(len(rough), dtype=rough.dtype)
    source = ls * reference.source_precision
    prior = jsp.linalg.block_diag(source, potential)
    logdet_p = _scaled_cholesky(potential).logdet
    logdet = reference.source_logdet + len(source) * jnp.log(ls) + logdet_p
    factor = _scaled_cholesky(reference.gram + prior)
    lower = factor.cholesky

    # Cache two diagonal solves instead of inverting the entire triangular
    # factor. The off-diagonal block is retained for exact back substitution.
    def inverse_transpose(block):
        identity = jnp.eye(len(block), dtype=block.dtype)
        return jsp.linalg.solve_triangular(block.T, identity)

    split = len(lower) // 2
    transform = _Transform(
        inverse_transpose(lower[:split, :split]),
        inverse_transpose(lower[split:, split:]),
        lower[split:, :split],
        factor.scale,
    )
    valid = jnp.isfinite(factor.logdet) & jnp.all(jnp.isfinite(transform.first))
    valid &= jnp.all(jnp.isfinite(transform.second))
    return _Coordinates(transform, prior, logdet), jnp.isfinite(logdet_p), valid


def _apply(z, transform):
    first, second, coupling, scale = transform
    split = len(first)
    right = second @ z[split:]
    left = first @ (z[:split] - coupling.T @ right)
    return jnp.concatenate((left, right)) / scale


@jax.jit
def _endpoint(gram, prior, gradient):
    factor = _scaled_cholesky(gram + prior)
    projected = jsp.linalg.solve_triangular(
        factor.cholesky, gradient / factor.scale, lower=True
    )
    return factor.logdet, 0.5 * jnp.vdot(projected, projected)


class _JaxDenseBackend:
    name = "dense"
    determinant_method = "full_cholesky"

    def __init__(self, problem):
        self.problem = problem
        self.reference = None
        # The Float32 objective can tie at different trial points too
        # early for the device strong Wolfe search. Keep SciPy's original
        # line search for that dtype while accelerating both dense factors.
        device = problem.dtype == jnp.float64
        self.configuration = {
            "dense_solver": "jax",
            "optimizer": "jax_lbfgs" if device else "scipy_lbfgsb",
            "whitening": "reference_full_cholesky",
            "factorization_dtype": "float64",
        }
        if device:
            self.optimizer_options = {
                **_LBFGSB_OPTIONS,
                "initial_maxcor": _LBFGSB_OPTIONS["maxcor"],
                "maxcor": 96,
                "history_growth_threshold": 1e-8,
            }
            self.device_minimize = self._minimize
            self._solve = jax.jit(self._optimize)
        self._value_and_grad = jax.jit(jax.value_and_grad(self._white_objective))

    def prepare_reference(self):
        if self.reference is not None:
            return
        p = self.problem
        self.response = _Response(p)
        native = self.response.reference(p.reference_values)
        source = p.source_regularizer.matrix(dtype=p.dtype)
        rough = p.potential_regularizer.to_dense(1.0, 0.0)
        # A small amplitude prior can disappear next to the roughness term
        # in Float32. Keep the complete curvature and log determinants in
        # Float64 even for a Float32 renderer.
        with jax.experimental.enable_x64(True):
            source = source.astype(jnp.float64)
            factor = _scaled_cholesky(source)
            _require_factor(factor, "Source prior")
            reference = _Reference(
                self.response.gram(native),
                source,
                factor.logdet,
                rough.astype(jnp.float64),
            )
            self.reference = jax.block_until_ready(reference)

    def reference_diagonals(self):
        self.prepare_reference()
        with jax.experimental.enable_x64(True):
            potential = jnp.diag(self.reference.gram)[self.problem.n_source :]
            return potential, jnp.diag(self.reference.potential_roughness)

    def prepare_coordinates(self, strengths):
        with jax.experimental.enable_x64(True):
            coordinates, prior_ok, valid = _coordinates(
                strengths.astype(jnp.float64), self.reference
            )
            if not bool(prior_ok):
                raise FloatingPointError(
                    "Potential prior is not numerically positive definite"
                )
            if not bool(valid):
                raise FloatingPointError(
                    "Reference GN matrix is not numerically positive definite"
                )
            transform = jax.tree_util.tree_map(
                lambda a: a.astype(self.problem.dtype), coordinates.transform
            )
            return coordinates._replace(transform=transform)

    @staticmethod
    def decode(z, strengths, coordinates):
        return _apply(z, coordinates.transform)

    def _white_objective(self, z, strengths, base, transform):
        p = self.problem
        values = base + _apply(z, transform)
        return p._image_objective(values, strengths, self.response.forward(values))

    def value_and_grad(self, z, strengths, base, coordinates):
        return self._value_and_grad(z, strengths, base, coordinates.transform)

    def _optimize(self, strengths, transform, max_iter):
        p = self.problem

        return solver.minimize(
            lambda z: self._value_and_grad(z, strengths, p.initial_values, transform),
            jnp.zeros(p.n_joint, dtype=jnp.float64),
            maxiter=max_iter,
            **self.optimizer_options,
        )

    def _minimize(self, strengths, coordinates, max_iter):
        point, nit, calls, status = jax.device_get(
            self._solve(strengths, coordinates.transform, max_iter)
        )
        return OptimizeResult(
            x=point.x,
            fun=point.value,
            jac=point.gradient,
            nit=nit,
            nfev=calls,
            njev=calls,
            status=status,
            success=status == 0,
            message=solver._MESSAGES[int(status)],
        )

    def endpoint(self, values, gradient, strengths, coordinates):
        # Rebuild at the final fields, using the original renderer and exact
        # marginal CDFs. No reference Jacobian or optimizer history enters H.
        native = self.response.current(values)
        with jax.experimental.enable_x64(True):
            posterior, stationarity = _endpoint(
                self.response.gram(native),
                coordinates.prior,
                gradient.astype(jnp.float64),
            )
            if not bool(jnp.isfinite(posterior)):
                raise FloatingPointError(
                    "Endpoint GN matrix is not numerically positive definite"
                )
            prior = coordinates.prior_logdet
            return _Endpoint(
                prior.astype(values.dtype),
                posterior.astype(values.dtype),
                (posterior - prior).astype(values.dtype),
                float(stationarity),
            )
