"""Source geometry shared by dense and matrix-free ray tracing."""

import jax.numpy as jnp

from ...utils.lensing.mapping import UniformSourceGrid, infer_source_bbox
from ...utils.lensing.mixture_cdf import MixtureCDFBounds


class SourceGridBuilder:
    """Prepare native seed weights once and trace them at the current mass."""

    def __init__(self, source, sim_config):
        self.n = int(source.n)
        self.config = getattr(source, "mixture_cdf_config", None)
        if self.config is not None:
            self.weights = self.config.seed_weights(
                sim_config.adapt_image,
                sim_config.noise_map,
                sim_config.source_seed_mask,
                sim_config.nsub,
            )

    def infer_bbox(self, x, y, *, padding, outlier_frac):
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
        if self.config is None:
            return bbox
        return MixtureCDFBounds(self.config.grid(self.n, bbox, x, y, self.weights))

    def __call__(self, bbox, trace_seed):
        if self.config is None:
            return UniformSourceGrid.from_bbox(self.n, bbox)
        if isinstance(bbox, MixtureCDFBounds):
            return bbox.grid
        return self.config.grid(self.n, bbox, *trace_seed(), self.weights)
