"""Source geometry shared by dense and matrix-free ray tracing."""

import jax
import jax.numpy as jnp
import numpy as np

from ...utils.lensing.mapping import UniformSourceGrid, infer_source_bbox
from ...utils.lensing.mixture_cdf import MarginalCDF, MixtureCDFBounds, MixtureCDFGrid
from ...utils.lensing.unstructured import (
    SparseWendlandMapping, UnstructuredBounds, UnstructuredGrid,
)
from ._anchor_placement import automatic_anchors


class SourceGridBuilder:
    """Reuse a reference map or prepare seeds to trace at the current mass."""

    def __init__(self, source, sim_config):
        self.regularization_type = source.regularization_type
        self.anchors = None
        self.fixed = None
        grid = sim_config.fixed_source_grid
        self.config = getattr(source, "unstructured_config", None)
        if self.config is not None and source.n_nodes == 1 and (
            not isinstance(grid, UnstructuredGrid) or grid.areas is None
        ):
            raise ValueError("n_nodes=1 requires a fixed_source_grid with an explicit area")
        if sim_config.image_plane_anchors is not None:
            if self.config is None:
                raise ValueError("image_plane_anchors require an unstructured source")
            if grid is not None:
                raise ValueError("image_plane_anchors conflict with fixed_source_grid")
            if sim_config.source_bbox_padding or sim_config.source_bbox_outlier_frac:
                raise ValueError("Bounding box options cannot change image_plane_anchors")
            anchors = jnp.asarray(sim_config.image_plane_anchors)
            if (
                anchors.shape != (source.n_nodes, 2)
                or jnp.iscomplexobj(anchors)
                or not jnp.all(jnp.isfinite(anchors))
            ):
                raise ValueError("image_plane_anchors require finite real (n_nodes, 2) coordinates")
            self.anchors = anchors.astype(jnp.result_type(anchors, 1.0))
            return
        if self.config is not None:
            if grid is None:
                if sim_config.source_bbox_padding or sim_config.source_bbox_outlier_frac:
                    raise ValueError("Bounding box options cannot change automatic anchors")
                if sim_config.source_seed_mask.shape != sim_config.mask.shape:
                    raise ValueError("source_seed_mask shape must match mask")
                anchors = automatic_anchors(
                    sim_config, source.n_nodes, self.config,
                )
                self.anchors = jnp.asarray(anchors)
                return
            if not isinstance(grid, UnstructuredGrid):
                raise ValueError("fixed_source_grid requires an UnstructuredGrid")
            nodes = jnp.asarray(grid.nodes)
            if nodes.shape != (source.n_nodes, 2) or jnp.iscomplexobj(nodes):
                raise ValueError("fixed_source_grid requires real nodes of shape (n_nodes, 2)")
            areas = None if grid.areas is None else jnp.asarray(grid.areas)
            if areas is not None and (areas.shape != (source.n_nodes,) or jnp.iscomplexobj(areas)):
                raise ValueError("fixed_source_grid requires one real area per node")
            dtype = jnp.result_type(nodes, 1.0)
            grid = UnstructuredGrid(nodes.astype(dtype), areas).with_areas(source.unstructured_config)
            if not grid.valid:
                if areas is None and jnp.all(jnp.isfinite(nodes)):
                    stats = grid.regularization_diagnostics(self.config)
                    for kind in ("candidate", "active"):
                        if stats[f"reg_{kind}_overflow"]:
                            raise ValueError(
                                f"fixed_source_grid regularization {kind} overflow. "
                                "Increase max_reg_neighbors."
                            )
                raise ValueError("fixed_source_grid requires finite coordinates and positive finite areas")
            if sim_config.source_bbox_padding or sim_config.source_bbox_outlier_frac:
                raise ValueError("Bounding box options cannot change fixed unstructured nodes")
            self.fixed = UnstructuredBounds.from_grid(grid)
            return
        self.n = int(source.n)
        self.config = getattr(source, "mixture_cdf_config", None)
        if grid is not None:
            if self.config is None or not isinstance(grid, MixtureCDFGrid):
                raise ValueError(
                    "fixed_source_grid requires a MixtureCDFGrid and mixture_cdf source"
                )
            grid = jax.tree_util.tree_map(jnp.asarray, grid)
            for axis, marginal in (
                (grid.x_axis, grid.x_map),
                (grid.y_axis, grid.y_map),
            ):
                self._validate_axis(axis, marginal)
            self.fixed = MixtureCDFBounds(grid)
        elif self.config is not None:
            self.weights = self.config.seed_weights(
                sim_config.adapt_image,
                sim_config.noise_map,
                sim_config.source_seed_mask,
                sim_config.nsub,
            )

    def _validate_axis(self, axis, marginal):
        if (
            not isinstance(marginal, MarginalCDF)
            or any(v is None or not np.all(np.isfinite(v)) for v in marginal)
            or marginal.centers.ndim != 1
            or marginal.centers.size < 2
            or marginal.low.shape != marginal.centers.shape
            or marginal.coefficients.shape != marginal.centers.shape
            or any(
                v.ndim
                for v in (
                    marginal.lower,
                    marginal.upper,
                    marginal.width,
                    marginal.fraction,
                )
            )
            or marginal.width <= 0
            or not 0 <= marginal.fraction < 1
            or np.any(np.asarray(marginal.coefficients) < 0)
            or np.shape(axis) != (self.n,)
            or not marginal.valid_axis(axis)
        ):
            raise ValueError(
                "fixed_source_grid requires complete maps and increasing axes of length n"
            )
        # Compare in physical coordinates. Near an isolated offset seed a
        # single ulp in position can be appreciable in unit coordinates.
        expected = marginal.inverse(jnp.linspace(0.0, 1.0, self.n))
        tolerance = 16 * jnp.finfo(expected.dtype).eps * np.max(np.abs(axis))
        if not np.allclose(axis, expected, atol=tolerance, rtol=0):
            raise ValueError("fixed_source_grid axes must match their coordinate maps")

    def trace_seed(self, deflection, x, y):
        """Explicit and automatic anchors supersede the square-grid seed pixels."""
        if self.anchors is not None:
            x, y = self.anchors[:, 0], self.anchors[:, 1]
        return deflection(x=x, y=y)

    def diagnostics(self, bbox, trace_seed, deflection, render_coords, required):
        """Report ray and prior capacity separately, even when KDE failed."""
        mapping = self(bbox, trace_seed)
        x, y = render_coords
        beta = deflection(x=x, y=y)
        stats = mapping.diagnostics(*beta, required=required)
        if self.regularization_type == "first-order" or self.fixed is None:
            reg = mapping.grid.regularization_diagnostics(mapping.config)
            stats.update(reg)
            stats["valid"] &= ~(reg["reg_candidate_overflow"] | reg["reg_active_overflow"])
        return stats

    def fixed_bounds(self, bbox):
        if self.config is None:
            return bbox
        if bbox is not None:
            if self.anchors is not None:
                raise ValueError("fixed_source_bbox conflicts with image_plane_anchors")
            if isinstance(self.fixed, UnstructuredBounds):
                raise ValueError("fixed_source_bbox conflicts with fixed unstructured nodes")
            raise ValueError(
                "fixed_source_bbox cannot specify a fixed mixture_cdf grid"
            )
        return self.fixed

    def infer_bbox(self, x, y, *, padding, outlier_frac):
        if self.fixed is not None:
            return self.fixed
        if self.anchors is not None:
            grid = UnstructuredGrid(jnp.stack((x, y), axis=-1))
            return UnstructuredBounds.from_grid(grid.with_areas(self.config))
        bbox = infer_source_bbox(x, y, padding=padding, outlier_frac=outlier_frac)
        if self.config is None:
            return bbox
        # An isolated offset seed can have a nominal span of only a few
        # float32 ulps. Allow room for n nodes even at peak kernel density.
        xmin, xmax, ymin, ymax = bbox
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        scale = jnp.maximum(jnp.abs(cx), jnp.abs(cy))
        peak = 1 + self.config.kernels_per_axis / self.config.bandwidth_multiplier
        radius = jnp.finfo(xmin.dtype).eps * scale * self.n * peak
        return (
            jnp.minimum(xmin, cx - radius),
            jnp.maximum(xmax, cx + radius),
            jnp.minimum(ymin, cy - radius),
            jnp.maximum(ymax, cy + radius),
        )

    def with_geometry(self, bbox, x, y):
        """Retain the fitted map for interpolation and reconstruction outputs."""
        if self.fixed is not None:
            return self.fixed
        if self.config is None or self.anchors is not None:
            return bbox
        return MixtureCDFBounds(self.config.grid(self.n, bbox, x, y, self.weights))

    def __call__(self, bbox, trace_seed):
        if self.anchors is not None:
            if not isinstance(bbox, UnstructuredBounds):
                raise ValueError("A source_bbox alone cannot replace projected image_plane_anchors")
            return SparseWendlandMapping(bbox.grid, self.config)
        if isinstance(self.fixed, UnstructuredBounds):
            return SparseWendlandMapping(self.fixed.grid, self.config)
        if self.config is None:
            return UniformSourceGrid.from_bbox(self.n, bbox)
        if self.fixed is not None:
            return self.fixed.grid
        if isinstance(bbox, MixtureCDFBounds):
            return bbox.grid
        return self.config.grid(self.n, bbox, *trace_seed(), self.weights)
