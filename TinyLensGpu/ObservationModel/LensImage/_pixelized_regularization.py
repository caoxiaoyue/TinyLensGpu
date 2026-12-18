"""Shared source regularization preparation and projection."""

import math

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.utils.lensing.mapping import UniformSourceGrid
from TinyLensGpu.utils.inversion.graph_energy import graph_precision
from TinyLensGpu.utils.inversion.metric_energy import (
    PrecisionBands, SourceRegularization, area_precision_diagonal,
)
from TinyLensGpu.utils.inversion.mls_energy import mls_precision
from TinyLensGpu.utils.inversion.regularization import _source_template_scale_from_normalized


ADAPT_REFERENCE_PERCENTILE = 99.5
ADAPT_REFERENCE_FLOOR = 1e-10
BILINEAR_COVERAGE_THRESHOLD = 1e-8
HERMITE_COVERAGE_OFFSET = 1e-4


def source_grid_valid(bbox):
    grid = getattr(bbox, "grid", None)
    return True if grid is None else grid.valid


def scattered_prior(source, grid, scale, *, dtype=None):
    """Physical unit precision before any solver coordinate transform."""
    if source.regularization_type == "zero-order":
        areas = grid.areas if dtype is None else grid.areas.astype(dtype)
        return PrecisionBands(area_precision_diagonal(areas), (), ())
    config = source.unstructured_config
    build = {"mls": mls_precision, "graph": graph_precision}[config.first_order_method]
    return build(grid, config, scale=scale)


def unit_source_prior(source, bbox, scale):
    """Bind the physical precision to the current source coordinates."""
    grid = getattr(bbox, "grid", None)
    return SourceRegularization(
        source.n, source.regularization_type,
        regularization_geometry=source.regularization_geometry,
        adaptive_reg_weighting_scheme=source.adaptive_reg_weighting_scheme,
        source_bbox=bbox,
        source_axes=None if grid is None else (grid.x_axis, grid.y_axis),
        scale=scale, strength=1.0,
    )


def is_fixed(value):
    """Include transitive parameter and registered pointer dependencies."""
    if not isinstance(value, (ck.Module, ck.Param)):
        return True
    params = (p for p in value.topological_ordering() if isinstance(p, ck.Param))
    return all(not p.dynamic and (not p.pointer or bool(p.children)) for p in params)


def is_concrete_finite_bbox(bbox) -> bool:
    """Return True when ``bbox`` has four concrete, finite, positive-extent scalar bounds."""
    if bbox is None:
        return False
    try:
        bounds = tuple(bbox)
    except TypeError:
        return False
    if len(bounds) != 4 or any(isinstance(v, jax.core.Tracer) for v in bounds):
        return False
    vals = []
    for v in bounds:
        arr = np.asarray(v)
        if arr.ndim != 0 or np.iscomplexobj(arr):
            return False
        try:
            f = float(arr)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(f):
            return False
        vals.append(f)
    return vals[1] > vals[0] and vals[3] > vals[2]


def _param_value(value):
    return value.value if hasattr(value, "value") else value


def adaptive_reg_enabled(rho):
    """Whether adaptive regularization is active for the given rho.

    A rho with dynamic or unresolved dependencies enables adaptation, even
    when its current value is zero. A fixed rho — including a pointer whose
    registered dependencies are all fixed — enables adaptation only when its
    magnitude is at least ``1e-10``.
    """
    if not is_fixed(rho):
        return True
    try:
        return abs(float(_param_value(rho))) >= 1.0e-10
    except TypeError:
        return True


def adaptive_reg_scale(projected_brightness, rho, envelope: str = "asinh"):
    """Evaluate the proposal amplitude factor ``d_i`` (``None`` = uniform prior)."""
    if projected_brightness is None:
        return None
    return _source_template_scale_from_normalized(
        projected_brightness, _param_value(rho), envelope=envelope,
    )


def safe_inv_scale(scale):
    """Return ``(w, scale_valid)`` with ``w = 1 / scale`` guarded against invalid values."""
    if scale is None:
        return None, jnp.asarray(True)
    scale_arr = jnp.asarray(scale)
    scale_ok = jnp.isfinite(scale_arr) & (scale_arr > 0.0)
    safe_scale = jnp.where(scale_ok, scale_arr, jnp.ones_like(scale_arr))
    inv_scale = jnp.where(scale_ok, 1.0 / safe_scale, jnp.zeros_like(scale_arr))
    return inv_scale, jnp.all(scale_ok)


def prepare_adapt_image(adapt_image, image_data, noise_map, simulator, rho, fixed_source_bbox):
    """Normalize on native arc pixels, retaining fitted-ray order for projection."""
    enabled = adaptive_reg_enabled(rho)
    if adapt_image is None:
        if enabled:
            raise ValueError("adaptive regularization requires adapt_image.")
        return None

    reference = jnp.asarray(adapt_image)
    if reference.ndim != 2 or reference.shape != image_data.shape:
        raise ValueError(f"adapt_image must have shape {image_data.shape}, got {reference.shape}.")
    if jnp.issubdtype(reference.dtype, jnp.complexfloating):
        raise ValueError("adapt_image values must be real.")
    fit_dtype = jnp.result_type(
        image_data.dtype, noise_map.dtype, simulator.psf_kernel.dtype,
        simulator.image_x_active_sub.dtype, simulator.image_y_active_sub.dtype,
        *(bound.dtype for bound in (fixed_source_bbox or ())), jnp.float32,
    )
    reference = reference.astype(fit_dtype)
    if not bool(np.asarray(jnp.all(jnp.isfinite(reference)))):
        raise ValueError("adapt_image values must be finite.")
    if not enabled:
        return None
    positive = jnp.maximum(reference.ravel()[simulator.flat_indices], 0.0)
    if positive.size:
        in_arc = simulator.arc_active_mask.ravel()[simulator.flat_indices]
        reference_brightness = jnp.maximum(
            jnp.percentile(positive[in_arc], ADAPT_REFERENCE_PERCENTILE),
            ADAPT_REFERENCE_FLOOR,
        )
        positive = jnp.clip(positive / reference_brightness, 0.0, 1.0)
    return simulator.psf_response.expand_fit_values(positive)


def project_adapt_image(simulator, ray_brightness, bbox, weights, indices):
    """Project fitted rays, then sample brightness at the source nodes."""
    source = simulator.source_model
    n = source.n
    size = getattr(source, "adaptive_reg_projection_n", n)
    interpolation = getattr(source, "interpolation", "bilinear")
    response = simulator.psf_response
    if size == n:
        weights, indices = response.fit_stencil(weights, indices)
        return _project_rays(
            ray_brightness, weights, indices, source.n_nodes if n is None else n**2,
            simulator.nsub, interpolation=interpolation,
        )

    beta_x, beta_y = simulator.phys_model.deflection(
        x=simulator.image_x_active_sub, y=simulator.image_y_active_sub,
    )
    if n is None:
        # Retain fitted rays outside the node extent. A collapsed axis
        # samples a single coordinate, even for coincident fixed nodes.
        def bounds(nodes, rays):
            points = jnp.concatenate((nodes, rays.ravel()))
            lower, upper = points.min(), points.max()
            return lower, jnp.where(upper > lower, upper, lower + 1)

        x, y = bbox.grid.nodes.T
        extent = (*bounds(x, beta_x), *bounds(y, beta_y))
        grid = UniformSourceGrid.from_bbox(size, extent)
        interpolation = "bilinear"
    else:
        grid = simulator.grid_builder(bbox, simulator.ray_trace_seed)
    weights, indices, _ = grid.stencil(
        beta_x, beta_y, interpolation=interpolation, n=size,
    )
    allowed = simulator.arc_active_mask.ravel()[simulator.flat_indices]
    weights = jnp.where(response.expand_fit_values(allowed)[:, None], weights, 0.0)

    brightness = _project_rays(
        ray_brightness, weights, indices, size**2, simulator.nsub, interpolation=interpolation,
    )
    if n is None:
        sample_weights, sample_indices, _ = grid.stencil(x, y)
        return (sample_weights * brightness[sample_indices]).sum(axis=1)

    # Both grids include the endpoints of the same computational interval.
    axis = jnp.linspace(0, size - 1, n, dtype=brightness.dtype)
    return jax.scipy.ndimage.map_coordinates(
        brightness.reshape(size, size), jnp.meshgrid(axis, axis, indexing="ij"),
        order=1, mode="nearest",
    ).ravel()


def _project_rays(ray_brightness, weights, indices, n_source, nsub, *, interpolation):
    """Project the reference before the signed imaging stencil is integrated.

    For Hermite and Wendland stencils, square each ray's weights and
    use an offset to smooth the transition to uncovered nodes.
    """
    signed = interpolation in ("cubic_hermite", "wendland")
    ray_weights = weights.astype(jnp.result_type(weights, ray_brightness))
    if signed:
        ray_weights = jnp.square(ray_weights)
    ray_weights = ray_weights / nsub**2
    zeros = jnp.zeros(n_source, dtype=ray_weights.dtype)
    coverage = zeros.at[indices].add(ray_weights)
    signal = zeros.at[indices].add(ray_weights * ray_brightness[:, None])
    if signed:
        return signal / (coverage + HERMITE_COVERAGE_OFFSET)
    covered = coverage > BILINEAR_COVERAGE_THRESHOLD
    return jnp.where(covered, signal / jnp.where(covered, coverage, 1.0), 0.0)


def require_historical_prior(source):
    """Prevent image backends from silently ignoring source prior choices."""
    if source.regularization_geometry != "pixel":
        raise ValueError("This path requires regularization_geometry='pixel'. Use Jacobi PCG for metric reconstruction.")
    if source.adaptive_reg_weighting_scheme != "node":
        raise ValueError("This path requires adaptive_reg_weighting_scheme='node'. Use Jacobi PCG for derivative weighting.")
