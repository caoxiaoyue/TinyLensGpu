"""Pixel-unit and source-scale normalized source regularization."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._derivative_weighting import derivative_strengths
from ._reg_stencils import difference_rows_2d, precision_block
from .regularization import VALID_REGULARIZATION_TYPES, map_source_blocks


def area_precision_diagonal(areas):
    """Unit-strength zeroth-order precision for positive physical node areas.

    The diagonal acts by elementwise multiplication. Its sum is one so
    constant brightness has the same energy at every sampling density.
    """
    return areas / jnp.sum(areas)


def validate_source_prior(regularization_geometry, adaptive_reg_weighting_scheme):
    if regularization_geometry not in ("pixel", "metric_energy"):
        raise ValueError(
            f"Unsupported regularization_geometry: {regularization_geometry!r}"
        )
    if adaptive_reg_weighting_scheme not in ("node", "derivative"):
        raise ValueError(
            f"Unsupported adaptive_reg_weighting_scheme: {adaptive_reg_weighting_scheme!r}"
        )


def _control_widths(h):
    padded = jnp.pad(h, (1, 1))
    return (padded[:-1] + padded[1:]) / 2


def _curvature_rows(u, h, widths, transverse, area):
    slopes = jnp.diff(u, axis=1) / h
    # One control width cancels against the integration measure.
    return jnp.diff(slopes, axis=1) * jnp.sqrt(
        area * transverse[:, None] / widths[1:-1]
    )


class PrecisionBands(NamedTuple):
    """Symmetric axial precision. Upper bands omit out-of-grid entries."""

    diagonal: jax.Array
    horizontal: tuple[jax.Array, ...]
    vertical: tuple[jax.Array, ...]

    def flat_bands(self, n):
        """Return padded upper bands indexed by the lower flat node."""
        bands = []
        for step, (h, v) in enumerate(zip(self.horizontal, self.vertical), 1):
            bands.append((step, jnp.pad(h, ((0, 0), (0, step))).ravel()))
            bands.append((step * n, jnp.pad(v, ((0, step), (0, 0))).ravel()))

        return tuple(bands)

    def principal_blocks(self, n, block_size):
        """Partition the precision into principal blocks, including ragged edges."""
        bands = self.flat_bands(n)

        def select(x, xe, y, ye, pixels):
            return precision_block(self.diagonal, bands, pixels)

        return map_source_blocks(n, block_size, select)

    def matvec(self, values):
        result = self.diagonal * values
        for step, (horizontal, vertical) in enumerate(
            zip(self.horizontal, self.vertical), 1
        ):
            n = horizontal.shape[0]
            u = values.reshape(n, n)
            out = result.reshape(n, n)
            out = out.at[:, :-step].add(horizontal * u[:, step:])
            out = out.at[:, step:].add(horizontal * u[:, :-step])
            out = out.at[:-step, :].add(vertical * u[step:, :])
            result = out.at[step:, :].add(vertical * u[:-step, :]).ravel()
        return result


class SourceRegularization:
    """Rectilinear precision on physical brightness including global strength.

    Source brightness is row-major with x varying fastest. Endpoint anchors
    use index units for both geometries.
    """

    def __init__(
        self,
        n,
        regularization_type,
        *,
        regularization_geometry,
        adaptive_reg_weighting_scheme,
        source_bbox,
        source_axes=None,
        scale,
        strength,
    ):
        validate_source_prior(regularization_geometry, adaptive_reg_weighting_scheme)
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
        self.weighting = adaptive_reg_weighting_scheme
        self.intervals = None
        if regularization_geometry == "metric_energy":
            if source_axes is None:
                box = self._validate_box(source_bbox)
                spacing = (box[1::2] - box[::2]) / (n - 1)
                self.intervals = jnp.broadcast_to(spacing[:, None], (2, n - 1))
            else:
                axes = jnp.asarray(source_axes)
                if axes.shape != (2, n) or jnp.iscomplexobj(axes):
                    raise ValueError(
                        "source_axes must contain two real axes of length n."
                    )
                self.intervals = jnp.diff(axes)
                valid = jnp.all(jnp.isfinite(axes)) & jnp.all(self.intervals > 0)
                if not isinstance(valid, jax.core.Tracer) and not bool(valid):
                    raise ValueError(
                        "source_axes must be finite and strictly increasing."
                    )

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

        if self.intervals is not None:
            hx, hy = self.intervals.astype(u.dtype)
            bx, by = _control_widths(hx), _control_widths(hy)
            area = hx.sum() * hy.sum()

        if order == "zero-order":
            if self.intervals is not None:
                u = u * jnp.sqrt(by[:, None] * bx[None, :] / area)
            return (u,), ()

        rows = difference_rows_2d(u, order)
        if self.intervals is not None:
            # Integrate only the interior rows. Anchors retain index units.
            if order == "first-order":
                left, dx, right, top, dy, bottom = rows
                dx = dx * jnp.sqrt(by[:, None] / hx)
                dy = dy * jnp.sqrt(bx / hy[:, None])
                rows = left, dx, right, top, dy, bottom
            else:
                left, dl, _, dr, right, top, dt, _, db, bottom = rows
                dx = _curvature_rows(u, hx, bx, by, area)
                dy = _curvature_rows(u.T, hy, by, bx, area).T
                rows = left, dl, dx, dr, right, top, dt, dy, db, bottom

        if d is not None and self.weighting == "derivative":
            weights = derivative_strengths(d, order)
            rows = tuple(r * jnp.sqrt(w) for r, w in zip(rows, weights))

        if order == "first-order":
            left, dx, right, top, dy, bottom = rows
            anchors = left, right, top, bottom
        else:
            left, dl, dx, dr, right, top, dt, dy, db, bottom = rows
            anchors = left, dl, dr, right, top, dt, db, bottom
        return (dx, dy), anchors

    def apply_factor_free(self, s):
        """Return penalty rows whose squared norm is the physical energy."""
        interior, anchors = self._rows(s)
        rows = jnp.concatenate([row.ravel() for row in interior + anchors])
        return jnp.sqrt(self.strength) * rows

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

    def bands(self, *, dtype, inv_scale=None):
        """Recover all nonzero diagonals in constant probes and linear space.

        Each row couples only axial neighbours up to two steps away. For
        second order, x + 4y mod 11 assigns distinct colours to the centre
        and offsets ±1, ±2, ±4, ±8. First order needs only five colours.
        """
        def apply(v):
            if inv_scale is None:
                return self.matvec_free(v)
            return inv_scale * self.matvec_free(inv_scale * v)

        radius = {"zero-order": 0, "first-order": 1, "second-order": 2}[
            self.regularization_type
        ]
        if radius == 0:
            return PrecisionBands(apply(jnp.ones(self.n**2, dtype)), (), ())
        stride, count = (2, 5) if radius == 1 else (4, 11)
        y, x = jnp.indices((self.n, self.n))
        colours = (x + stride * y) % count
        probes = jax.nn.one_hot(colours.ravel(), count, dtype=dtype).T
        responses = jax.vmap(apply)(probes)

        def band(dx, dy):
            rows = slice(0, self.n - dy)
            cols = slice(0, self.n - dx)
            nodes = (y * self.n + x)[rows, cols]
            return responses[colours[dy:, dx:], nodes]

        steps = range(1, radius + 1)
        return PrecisionBands(
            band(0, 0).ravel(),
            tuple(band(i, 0) for i in steps),
            tuple(band(0, i) for i in steps),
        )

    def matrix(self, *, dtype=None):
        """Materialize the dense precision using the same local differences."""
        return jax.vmap(self.matvec_free)(jnp.eye(self.n**2, dtype=dtype))

    def quadratic_form_free(self, s):
        """Return sᵀ R s, excluding the Gaussian half factor."""
        return sum(self.energy_terms(s))


class UniformMetricRegularization(SourceRegularization):
    """Geometry-only precision on (xmin, xmax, ymin, ymax), at unit strength."""

    def __init__(self, n, regularization_type, source_bbox):
        super().__init__(
            n,
            regularization_type,
            regularization_geometry="metric_energy",
            adaptive_reg_weighting_scheme="node",
            source_bbox=source_bbox,
            scale=None,
            strength=1.0,
        )
