"""Source-scale normalized finite differences on a uniform source grid."""

import jax
import jax.numpy as jnp

from ._reg_stencils import difference_rows_2d
from .regularization import VALID_REGULARIZATION_TYPES


class UniformMetricRegularization:
    """Geometry-only precision for an n by n grid on (xmin, xmax, ymin, ymax).

    Source brightness is row-major with x varying fastest. All energies
    exclude the global strength and the Gaussian half factor.
    """

    def __init__(self, n, regularization_type, source_bbox):
        if n < 2:
            raise ValueError("n must be at least 2.")
        if regularization_type not in VALID_REGULARIZATION_TYPES:
            raise ValueError(
                f"Unsupported regularization_type: {regularization_type!r}"
            )
        if source_bbox is None:
            raise ValueError("source_bbox must contain xmin, xmax, ymin, ymax.")
        box = jnp.asarray(source_bbox)
        if box.shape != (4,):
            raise ValueError("source_bbox must contain xmin, xmax, ymin, ymax.")
        valid = jnp.all(jnp.isfinite(box)) & jnp.all(box[1::2] > box[::2])
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError("source_bbox must have finite, increasing bounds.")
        self.n = n
        self.regularization_type = regularization_type
        self.source_bbox = box

    def _rows(self, s):
        u = jnp.asarray(s).reshape(self.n, self.n)
        widths = (
            jnp.ones(self.n, dtype=jnp.result_type(u, 1.0))
            .at[0]
            .set(0.5)
            .at[-1]
            .set(0.5)
        )
        intervals = self.n - 1
        if self.regularization_type == "zero-order":
            # Physical spacings cancel against the extent area.
            area = widths[:, None] * widths[None, :] / intervals**2
            return (u * jnp.sqrt(area),), ()

        xmin, xmax, ymin, ymax = self.source_bbox.astype(widths.dtype)
        ratio = (ymax - ymin) / (xmax - xmin)
        rows = difference_rows_2d(u, self.regularization_type)
        if self.regularization_type == "first-order":
            left, dx, right, top, dy, bottom = rows
            return (
                dx * jnp.sqrt(widths[:, None] * ratio),
                dy * jnp.sqrt(widths[None, :] / ratio),
            ), (left, right, top, bottom)

        # Lx Ly hx hy / hx^4 = intervals^2 (hy/hx)^2, before
        # transverse endpoint corrections. Anchors stay in index units.
        left, dl, dxx, dr, right, top, dt, dyy, db, bottom = rows
        return (
            dxx * (intervals * ratio * jnp.sqrt(widths[:, None])),
            dyy * (intervals / ratio * jnp.sqrt(widths[None, :])),
        ), (left, dl, dr, right, top, dt, db, bottom)

    def energy_terms(self, s):
        """Return the integrated interior and symmetric anchor energies separately."""
        interior, boundary = self._rows(s)
        return tuple(sum(jnp.sum(r * r) for r in rows) for rows in (interior, boundary))

    def matvec_free(self, s):
        """Apply the precision to a flattened brightness vector in linear space."""
        s = jnp.asarray(s).ravel()
        (action,) = jax.linear_transpose(self._rows, s)(self._rows(s))
        return action

    def matrix(self, *, dtype=None):
        """Materialize the dense precision using the same local differences."""
        return jax.vmap(self.matvec_free)(jnp.eye(self.n**2, dtype=dtype))
