"""Separable mixture CDF coordinates for pixelized sources."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._seed_weights import native_seed_weights
from .mapping import UniformSourceGrid, lens_mapping_operator_from


@dataclass(frozen=True)
class MixtureCDFConfig:
    """Static grid design. Bandwidth is measured in kernel intervals."""

    mixing_fraction: float = 0.85
    kernels_per_axis: int = 24
    bandwidth_multiplier: float = 1.2
    snr_threshold: float = 2.0
    power: float = 1.0
    weighting: str = "brightness"

    def __post_init__(self):
        if not 0 <= self.mixing_fraction < 1:
            raise ValueError("mixing_fraction must be in [0, 1)")
        if type(self.kernels_per_axis) is not int or self.kernels_per_axis < 2:
            raise ValueError("kernels_per_axis must be an integer >= 2")
        if self.weighting not in ("uniform", "brightness", "snr"):
            raise ValueError("MixCDF weighting must be uniform, brightness or snr")
        for key in ("bandwidth_multiplier", "power"):
            value = getattr(self, key)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not isfinite(self.snr_threshold):
            raise ValueError("snr_threshold must be finite")

    def seed_weights(self, reference, noise, mask, nsub=1):
        """Split native image-plane weights equally among selected subpixel rays."""
        active = ~np.asarray(mask, dtype=bool)
        if not active.any():
            raise ValueError("source_seed_mask must include at least one seed pixel")
        native = np.zeros(active.shape)
        native[active] = native_seed_weights(self, ~active, reference, noise) / nsub**2
        expanded = np.repeat(np.repeat(native, nsub, axis=0), nsub, axis=1)
        selected = np.repeat(np.repeat(active, nsub, axis=0), nsub, axis=1)
        return jnp.asarray(expanded[selected])

    def grid(self, n, bbox, beta_x, beta_y, weights):
        """Fit smooth marginal densities and invert at equally spaced unit nodes.

        One positive weight suffices. With zero total weight the map is uniform
        on the same extent, so the traced array shapes never depend on signal.
        """
        total = jnp.sum(weights)
        fraction = jnp.where(total > 0, self.mixing_fraction, 0.0)
        normalized = weights / jnp.where(total > 0, total, 1.0)
        k = self.kernels_per_axis
        centers = (jnp.arange(k) + 0.5) / k
        width = self.bandwidth_multiplier / k

        def marginal(beta, lower, upper):
            # Smooth deposition avoids jumps when rays cross kernel centers.
            u = (beta - lower) / (upper - lower)
            logits = -0.5 * ((u[:, None] - centers) * k) ** 2
            mass = normalized @ jax.nn.softmax(logits, axis=-1)
            low = jax.scipy.special.ndtr(-centers / width)
            high = jax.scipy.special.ndtr((1 - centers) / width)
            return MarginalCDF(
                lower, upper, centers, width, low, mass / (high - low), fraction
            )

        x = marginal(beta_x, *bbox[:2])
        y = marginal(beta_y, *bbox[2:])
        unit = jnp.linspace(0.0, 1.0, n)
        return MixtureCDFGrid(x.inverse(unit), y.inverse(unit), x, y)


class MarginalCDF(NamedTuple):
    """Uniform density plus a mixture of Gaussians truncated to the extent."""

    lower: jax.Array
    upper: jax.Array
    centers: jax.Array
    width: float
    low: jax.Array
    coefficients: jax.Array
    fraction: jax.Array

    def valid_axis(self, axis):
        """Require distinct physical nodes spanning the finite map extent."""
        return (
            jnp.all(jnp.isfinite(axis))
            & jnp.all(jnp.diff(axis) > 0)
            & (axis[0] == self.lower)
            & (axis[-1] == self.upper)
            & jnp.isfinite(self.upper - self.lower)
            & (self.upper > self.lower)
        )

    def _cdf(self, u):
        values = jax.scipy.special.ndtr((u[..., None] - self.centers) / self.width)
        adaptive = (values - self.low) @ self.coefficients
        # Continue beyond the box for zero-padded cubic interpolation.
        adaptive = jnp.where(u <= 0, 0.0, jnp.where(u >= 1, 1.0, adaptive))
        return u + self.fraction * (adaptive - u)

    def forward(self, position):
        """Map physical rays to computational coordinates."""
        return self._cdf(
            (jnp.asarray(position) - self.lower) / (self.upper - self.lower)
        )

    def inverse(self, target):
        """Invert on [0, 1] with implicit derivatives of the normalized CDF."""
        target = jnp.asarray(target, dtype=jnp.result_type(target, self.centers))

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) * 0.5
            left = self._cdf(mid) < target
            return jnp.where(left, mid, lo), jnp.where(left, hi, mid)

        def solve(_, initial):
            lo, hi = jax.lax.fori_loop(
                0,
                54 if initial.dtype == jnp.float64 else 26,
                bisect,
                (jnp.zeros_like(initial), jnp.ones_like(initial)),
            )
            return (lo + hi) * 0.5

        # Each quantile is independent, so the Jacobian is diagonal.
        u = jax.lax.custom_root(
            lambda t: self._cdf(t) - target,
            target,
            solve,
            lambda jac, rhs: rhs / jac(jnp.ones_like(rhs)),
        )
        u = jnp.where(self.fraction == 0, target, u)
        physical = self.lower + (self.upper - self.lower) * u
        return jnp.where(
            target == 0, self.lower, jnp.where(target == 1, self.upper, physical)
        )


class MixtureCDFGrid(NamedTuple):
    """Physical axes and the continuous maps used to interpolate rays."""

    x_axis: jax.Array
    y_axis: jax.Array
    x_map: MarginalCDF
    y_map: MarginalCDF

    @property
    def valid(self):
        """Check representability after inversion in the actual device dtype."""
        return self.x_map.valid_axis(self.x_axis) & self.y_map.valid_axis(self.y_axis)

    @property
    def coordinates(self):
        return UniformSourceGrid(self.x_axis, self.y_axis).coordinates

    def stencil(self, beta_x, beta_y, *, interpolation="bilinear", n=None):
        """Apply the existing interpolation family in computational space."""
        rays = jnp.stack(
            (
                self.x_map.forward(jnp.ravel(beta_x)),
                self.y_map.forward(jnp.ravel(beta_y)),
            ),
            axis=1,
        )
        return lens_mapping_operator_from(
            rays,
            0.0,
            1.0,
            0.0,
            1.0,
            self.x_axis.size if n is None else n,
            interpolation=interpolation,
        )


@jax.tree_util.register_pytree_node_class
class MixtureCDFBounds(tuple):
    """Carry the coordinate map without changing the four-bound result API."""

    def __new__(cls, grid, interpolation="bilinear"):
        x, y = grid.x_map, grid.y_map
        bounds = super().__new__(cls, (x.lower, x.upper, y.lower, y.upper))
        bounds.grid = grid
        bounds.interpolation = interpolation
        return bounds

    def tree_flatten(self):
        return (self.grid,), self.interpolation

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, interpolation=aux)

    def __getnewargs__(self):
        return (self.grid, self.interpolation)
