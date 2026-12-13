"""Pixel-unit and source-scale normalized finite differences on a uniform source grid."""

import jax
import jax.numpy as jnp

from ._derivative_weighting import derivative_strengths
from ._reg_stencils import difference_rows_2d
from .regularization import VALID_REGULARIZATION_TYPES


def validate_uniform_prior(regularization_geometry, adaptive_reg_weighting):
    if regularization_geometry not in ("pixel", "metric_energy"):
        raise ValueError(
            f"Unsupported regularization_geometry: {regularization_geometry!r}"
        )
    if adaptive_reg_weighting not in ("node", "derivative"):
        raise ValueError(
            f"Unsupported adaptive_reg_weighting: {adaptive_reg_weighting!r}"
        )


class UniformSourceRegularization:
    """Uniform-grid precision on physical brightness including global strength.

    Source brightness is row-major with x varying fastest. Endpoint anchors
    use index units for both geometries.
    """

    def __init__(
        self,
        n,
        regularization_type,
        *,
        regularization_geometry,
        adaptive_reg_weighting,
        source_bbox,
        scale,
        strength,
    ):
        validate_uniform_prior(regularization_geometry, adaptive_reg_weighting)
        if n < 2:
            raise ValueError("n must be at least 2.")
        if regularization_type not in VALID_REGULARIZATION_TYPES:
            raise ValueError(
                f"Unsupported regularization_type: {regularization_type!r}"
            )
        self.n = n
        self.regularization_type = regularization_type
        self.strength = strength
        self.scale = scale
        self.weighting = adaptive_reg_weighting
        self.source_bbox = None
        if regularization_geometry == "metric_energy":
            self.source_bbox = self._validate_box(source_bbox)

    @staticmethod
    def _validate_box(source_bbox):
        if source_bbox is None:
            raise ValueError("source_bbox must contain xmin, xmax, ymin, ymax.")
        box = jnp.asarray(source_bbox)
        if box.shape != (4,):
            raise ValueError("source_bbox must contain xmin, xmax, ymin, ymax.")
        valid = jnp.all(jnp.isfinite(box)) & jnp.all(box[1::2] > box[::2])
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError("source_bbox must have finite, increasing bounds.")
        return box

    def _rows(self, s):
        u = jnp.asarray(s, dtype=jnp.result_type(s, 1.0)).reshape(self.n, self.n)
        order = self.regularization_type
        d = self.scale
        if d is not None:
            d = d.reshape(u.shape).astype(u.dtype)
            if self.weighting == "node" or order == "zero-order":
                u = u * d

        if order == "zero-order":
            if self.source_bbox is None:
                return (u,), ()
            widths = self._control_widths(u.dtype)
            # Physical spacings cancel against the extent area.
            area = widths[:, None] * widths[None, :] / (self.n - 1) ** 2
            return (u * jnp.sqrt(area),), ()

        rows = difference_rows_2d(u, order)
        if d is not None and self.weighting == "derivative":
            weights = derivative_strengths(d, order)
            rows = tuple(r * jnp.sqrt(w) for r, w in zip(rows, weights))

        if order == "first-order":
            left, dx, right, top, dy, bottom = rows
            anchors = left, right, top, bottom
        else:
            left, dl, dx, dr, right, top, dt, dy, db, bottom = rows
            anchors = left, dl, dr, right, top, dt, db, bottom
        if self.source_bbox is None:
            return (dx, dy), anchors

        widths = self._control_widths(u.dtype)
        xmin, xmax, ymin, ymax = self.source_bbox.astype(u.dtype)
        ratio = (ymax - ymin) / (xmax - xmin)
        if order == "first-order":
            return (
                dx * jnp.sqrt(widths[:, None] * ratio),
                dy * jnp.sqrt(widths[None, :] / ratio),
            ), anchors

        # Lx Ly hx hy / hx^4 = intervals^2 (hy/hx)^2, before
        # transverse endpoint corrections. Anchors stay in index units.
        intervals = self.n - 1
        return (
            dx * (intervals * ratio * jnp.sqrt(widths[:, None])),
            dy * (intervals / ratio * jnp.sqrt(widths[None, :])),
        ), anchors

    def _control_widths(self, dtype):
        return jnp.ones(self.n, dtype=dtype).at[0].set(0.5).at[-1].set(0.5)

    def energy_terms(self, s):
        """Return the integrated interior and symmetric anchor energies separately."""
        interior, boundary = self._rows(s)
        return tuple(
            self.strength * sum(jnp.sum(r * r) for r in rows)
            for rows in (interior, boundary)
        )

    def matvec_free(self, s):
        """Apply the precision to a flattened brightness vector in linear space."""
        s = jnp.asarray(s, dtype=jnp.result_type(s, 1.0)).ravel()
        (action,) = jax.linear_transpose(self._rows, s)(self._rows(s))
        return self.strength * action

    def matrix(self, *, dtype=None):
        """Materialize the dense precision using the same local differences."""
        return jax.vmap(self.matvec_free)(jnp.eye(self.n**2, dtype=dtype))

    def quadratic_form_free(self, s):
        """Return sᵀ R s, excluding the Gaussian half factor."""
        return sum(self.energy_terms(s))


class UniformMetricRegularization(UniformSourceRegularization):
    """Geometry-only precision on (xmin, xmax, ymin, ymax), at unit strength."""

    def __init__(self, n, regularization_type, source_bbox):
        super().__init__(
            n,
            regularization_type,
            regularization_geometry="metric_energy",
            adaptive_reg_weighting="node",
            source_bbox=source_bbox,
            scale=None,
            strength=1.0,
        )
