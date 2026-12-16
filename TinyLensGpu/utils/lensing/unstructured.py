"""Scattered source-plane geometry."""

import math
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name


@dataclass(frozen=True)
class UnstructuredConfig:
    """Scattered grid settings for dynamic and fixed dense or operator fits.

    The mapping uses bandwidth_scale times sqrt(mean area)
    as its base radius. A Wendland density below 0.25 within 1.2 base
    radii smoothly expands support by up to 18%. Raw kernel sums at or
    below 1e-7 indicate inadequate coverage. For nodes without areas,
    the KDE radius is reg_bandwidth_scale times centered RMS radius
    divided by sqrt(N).
    max_neighbors and max_reg_neighbors bound active interpolation and
    KDE/regularization nodes respectively. Each search allows four times as many bin
    candidates per query, with chunk_size queries processed together.
    Automatic placement initializes image-plane anchors once using seed.
    Uniform samples equal image areas. The other modes mix a fraction
    mixing_fraction of normalized pixel weights with uniform sampling.
    Brightness uses the positive reference raised to power. SNR first
    divides by noise and subtracts snr_threshold, then clips at zero and
    applies power. Custom uses source_seed_weights directly. Zero total
    weight restores uniform sampling.
    For first-order metric energy set first_order_method to "mls" or "graph".
    The dimensionless first_order_damping multiplies normalized zeroth-order
    energy. Its provisional value requires calibration.
    """

    weighting: str = "brightness"
    mixing_fraction: float = 0.8
    power: float = 1.0
    snr_threshold: float = 2.0
    seed: int = 0
    mls_order: int = 1
    bandwidth_scale: float = 3.0
    reg_bandwidth_scale: float = 8.0
    max_neighbors: int = 64
    max_reg_neighbors: int = 64
    chunk_size: int = 1024
    first_order_method: str | None = None
    first_order_damping: float = 1e-3

    def __post_init__(self):
        if self.first_order_method not in (None, "graph", "mls"):
            raise ValueError("Unknown first_order_method")
        damping = self.first_order_damping
        if isinstance(damping, bool) or not math.isfinite(damping) or damping <= 0:
            raise ValueError("first_order_damping must be finite and positive")
        if self.weighting not in ("uniform", "brightness", "snr", "custom"):
            raise ValueError("Unknown unstructured weighting")
        if not 0 <= self.mixing_fraction <= 1 or not math.isfinite(self.snr_threshold):
            raise ValueError("Invalid mixing_fraction or snr_threshold")
        for name in ("power", "bandwidth_scale", "reg_bandwidth_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "mls_order",
            "seed",
            "max_neighbors",
            "max_reg_neighbors",
            "chunk_size",
        ):
            value = getattr(self, name)
            minimum = 0 if name in ("mls_order", "seed") else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.mls_order > 1:
            raise ValueError("mls_order must be 0 or 1")


class UnstructuredGrid(NamedTuple):
    """Ordered (x, y) nodes with physical areas on reconstructed grids."""

    nodes: jax.Array
    areas: jax.Array | None = None

    def with_areas(self, config: UnstructuredConfig):
        """Use supplied areas or reciprocal Wendland number density.

        The two-dimensional kernel integrates to π radius² / 7. Include
        self and all coincidences so even isolated nodes have positive
        measure and duplicate locations share their local weight. The
        estimate assumes no known domain boundary and can overestimate
        edge areas. A collapsed cloud has no physical scale.
        """
        if self.areas is not None:
            return self
        radius = self.regularization_radius(config)
        density, overflow = _local_queries(
            self.nodes,
            self.nodes,
            radius,
            config.max_reg_neighbors,
            config.chunk_size,
            lambda delta, kernel, indices: kernel.sum(axis=1),
        )
        areas = jnp.pi * radius**2 / (7 * jnp.where(overflow, 1, density))
        return self._replace(areas=jnp.where(overflow, jnp.nan, areas))

    def regularization_radius(self, config):
        """Shared physical support for KDE and regularization stencils."""
        centered = self.nodes - self.nodes.mean(axis=0)
        squared_extent = jnp.sum(centered**2)
        if self.areas is not None:
            # A collapsed cloud can still have an externally supplied scale.
            squared_extent = jnp.where(
                squared_extent == 0, jnp.sum(self.areas), squared_extent
            )
        spacing = jnp.sqrt(squared_extent) / self.nodes.shape[0]
        return config.reg_bandwidth_scale * spacing

    def regularization_diagnostics(self, config):
        """Count KDE and first-order neighbors without assembling prior rows."""
        width = config.max_reg_neighbors
        candidates, active = _local_queries(
            self.nodes, self.nodes, self.regularization_radius(config),
            width, config.chunk_size, evaluate=None,
        )
        return {
            "reg_candidate_overflow": jnp.any(candidates > 4 * width),
            "reg_active_overflow": jnp.any(active > width),
            "max_reg_candidates": jnp.max(candidates),
            "max_reg_neighbors": jnp.max(active),
        }

    @property
    def valid(self):
        return jnp.all(jnp.isfinite(self.nodes)) & jnp.all(
            jnp.isfinite(self.areas) & (self.areas > 0)
        )

    @property
    def coordinates(self) -> jax.Array:
        """Physical coordinate pairs in source coefficient order."""
        return self.nodes


@jax.tree_util.register_pytree_node_class
class UnstructuredBounds(tuple):
    """Carry native geometry through the four-bound result interface."""

    def __new__(cls, extent, grid, config=UnstructuredConfig()):
        bounds = super().__new__(cls, extent)
        bounds.grid = grid
        bounds.config = config
        return bounds

    @classmethod
    def from_grid(cls, grid: UnstructuredGrid, config=UnstructuredConfig()):
        x, y = grid.nodes[:, 0], grid.nodes[:, 1]
        return cls((jnp.min(x), jnp.max(x), jnp.min(y), jnp.max(y)), grid, config)

    def tree_flatten(self):
        return (tuple(self), self.grid), self.config

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, config=aux)

    def __getnewargs__(self):
        return (tuple(self), self.grid, self.config)


def _wendland(distance_squared, radius):
    # Avoid the singular derivative of sqrt at a coincident ray and node.
    q2 = distance_squared / radius**2
    q = jnp.sqrt(jnp.where(q2 == 0, 1, q2))
    return jnp.where(q2 == 0, 1, jnp.maximum(1 - q, 0) ** 4 * (4 * q + 1))


# Dimensionless thresholds shared by native queries and forward rendering.
# A single vanishing tail should not become a unit weight in higher precision.
_MIN_NORMALIZATION = 1e-7
_DENSITY_ENVELOPE = 1.2


def _adaptive_radius(distance2, present, base):
    # The density includes nodes outside the eventual MLS support. The cubic
    # deficit joins the well-sampled regime with two continuous derivatives.
    envelope = _wendland(distance2, _DENSITY_ENVELOPE * base)
    density = jnp.where(present, envelope, 0).sum(axis=1, keepdims=True)
    deficit = jnp.maximum(1 - density / 0.25, 0)
    return base * (1 + 0.18 * deficit**3), density


@dataclass(frozen=True)
class FixedWendlandMapping:
    """Small dense reference with support in units of mean node spacing."""

    grid: UnstructuredGrid
    config: UnstructuredConfig

    @jax.default_matmul_precision("highest")
    def stencil(self, x, y, *, interpolation):
        rays = jnp.stack((x, y), axis=-1)
        delta = rays[:, None, :] - self.grid.nodes
        radius = self.config.bandwidth_scale * jnp.sqrt(jnp.mean(self.grid.areas))
        distance2 = jnp.sum(delta**2, axis=-1)
        radius, _ = _adaptive_radius(distance2, True, radius)
        kernel = _wendland(distance2, radius)
        weights, valid = _mls(delta, radius, kernel, self.config.mls_order)
        indices = jnp.broadcast_to(jnp.arange(kernel.shape[1]), kernel.shape)
        return weights, indices, valid[:, 0]


@jax.default_matmul_precision("highest")
def _mls(delta, radius, kernel, order):
    total = kernel.sum(axis=1, keepdims=True)
    valid = total > _MIN_NORMALIZATION
    weights = kernel / jnp.where(valid, total, 1)
    if order == 1:
        # Centering eliminates the free intercept from the normal equations.
        offsets = delta / radius[..., None]
        mean = jnp.sum(weights[..., None] * offsets, axis=1, keepdims=True)
        centered = offsets - mean
        weighted = weights[..., None] * centered
        covariance = jnp.swapaxes(centered, 1, 2) @ weighted
        # Penalize only dimensionless slopes, including for rank-one clouds.
        ridge = 1e-7 * jnp.eye(2, dtype=weights.dtype)
        correction = jnp.linalg.solve(covariance + ridge, jnp.swapaxes(mean, 1, 2))
        adjustment = (weighted @ correction)[..., 0]
        # Remove roundoff in the zero-sum correction near collinearity.
        weights = weights * (1 + adjustment.sum(axis=1, keepdims=True)) - adjustment
        # Fused FP32 reductions can round the two corrections differently.
        weights /= jnp.where(valid, weights.sum(axis=1, keepdims=True), 1)
    weights = jnp.where(valid, weights, jnp.nan)
    return weights, valid


def _row_spans(cells, queries):
    """Binary search three rows of three cells without packing coordinates."""
    x, y = queries.T
    rows = y[:, None] + jnp.arange(-1, 2)
    left = jnp.stack((x - 1, x + 2), axis=-1)[:, None, :]

    # Lexicographic lower bounds for both ends of each half-open span.
    def bisect(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        cell = cells[mid]
        before = (cell[..., 1] < rows[..., None]) | (
            (cell[..., 1] == rows[..., None]) & (cell[..., 0] < left)
        )
        return jnp.where(before & (lo < hi), mid + 1, lo), jnp.where(before, hi, mid)

    lo = jnp.zeros((len(x), 3, 2), dtype=jnp.int32)
    ends, _ = jax.lax.fori_loop(
        0, len(cells).bit_length(), bisect, (lo, lo + len(cells))
    )
    return ends[..., 0], ends[..., 1] - ends[..., 0]


def _local_queries(nodes, rays, radius, width, chunk_size, evaluate, *, adaptive=False):
    """Search one chunk at a time, rematerializing candidates in reverse mode."""
    nodes = jnp.asarray(nodes)
    n = len(nodes)
    width = min(width, n)
    capacity = min(4 * width, n)

    search_radius = _DENSITY_ENVELOPE * radius if adaptive else radius

    def bins(points):
        # Saturate extreme cells before integer conversion. This may add
        # candidates but cannot wrap a cell or lose a neighboring node.
        return jnp.clip(jnp.floor(points / search_radius), -(2**30), 2**30).astype(
            jnp.int32
        )

    cells = bins(nodes)
    permutation = jnp.lexsort(cells.T).astype(jnp.int32)
    cells = cells[permutation]

    @partial(
        jax.checkpoint,
        policy=jax.checkpoint_policies.save_only_these_names("regularization_indices"),
    )
    def query(points):
        starts, lengths = _row_spans(cells, bins(points))
        ends = jnp.cumsum(lengths, axis=1, dtype=jnp.int32)
        slot = jnp.arange(capacity, dtype=jnp.int32)[None, :]
        # Concatenate the three spans inside the bounded candidate buffer.
        offset = starts + lengths - ends
        position = slot + jnp.where(
            slot < ends[:, :1],
            offset[:, :1],
            jnp.where(slot < ends[:, 1:2], offset[:, 1:2], offset[:, 2:]),
        )
        ids = permutation[position]
        distance2 = jnp.sum((points[:, None] - nodes[ids]) ** 2, axis=-1)
        present = slot < ends[:, 2:]
        support = radius
        if adaptive:
            support, density = _adaptive_radius(distance2, present, radius)
        inside = present & (distance2 < support**2)
        candidates = ends[:, 2]
        candidate_overflow = candidates > capacity
        # A partial density estimate cannot determine active membership.
        count = jnp.where(candidate_overflow, 0, inside.sum(axis=1))
        if evaluate is None:
            return candidates, count
        overflow = candidate_overflow | (count > width)
        # Keep original coefficient order across changes in bin membership.
        selected = -jax.lax.top_k(jnp.where(inside, -ids, -n), width)[0]
        # Recomputing a boundary comparison in reverse mode can round the
        # radius differently and permute cotangents onto the wrong nodes.
        if not adaptive:
            selected = checkpoint_name(selected, "regularization_indices")
        active = (selected < n) & ~overflow[:, None]
        indices = jnp.where(active, selected, 0)
        delta = jnp.where(active[..., None], points[:, None] - nodes[indices], 0)
        kernel = jnp.where(active, _wendland(jnp.sum(delta**2, axis=-1), support), 0)
        if adaptive:
            return evaluate(delta, kernel, indices, support, density), (candidates, count)
        return evaluate(delta, kernel, indices), overflow

    chunk = min(chunk_size, max(1, len(rays)))
    padded = jnp.pad(rays, ((0, -len(rays) % chunk), (0, 0)))
    result = jax.lax.map(query, padded.reshape(-1, chunk, 2))
    return jax.tree_util.tree_map(
        lambda a: a.reshape((-1, *a.shape[2:]))[: len(rays)], result
    )


@dataclass(frozen=True)
class SparseWendlandMapping:
    """Fixed-width local MLS tables for gather and transpose scatter."""

    grid: UnstructuredGrid
    config: UnstructuredConfig

    def stencil(self, x, y, *, interpolation):
        stencil, _ = self.stencil_with_overflow(x, y)
        return stencil

    def stencil_with_overflow(self, x, y):
        """Return the usual stencil plus a per-ray capacity failure flag."""
        stencil, (candidates, count) = self._query(x, y, None)
        width = self.config.max_neighbors
        return stencil, (candidates > 4 * width) | (count > width)

    def diagnostics(self, x, y, required=None):
        """Summarize required rays without retaining an MLS table or fitting slopes.

        Neighbor statistics count active nodes only for complete candidate sets.
        Overflowing rays are excluded from the insufficient coverage count.
        """
        total, (candidates, count) = self._query(x, y, None, normalization_only=True)
        if required is None:
            required = jnp.ones_like(total, dtype=bool)
        width = self.config.max_neighbors
        # A failed KDE leaves no interpolation radius to diagnose.
        checkable = required & self.grid.valid
        candidate = checkable & (candidates > 4 * width)
        active = checkable & (count > width)
        uncovered = checkable & ~candidate & ~active & ~(total > _MIN_NORMALIZATION)
        complete = checkable & ~candidate
        areas = jnp.asarray(self.grid.areas)
        return {
            "n_nodes": jnp.asarray(len(areas)),
            "min_area": areas.min(),
            "max_area": areas.max(),
            "mean_area": areas.mean(),
            "total_area": areas.sum(),
            "mean_neighbors": jnp.where(complete, count, 0).sum()
            / jnp.maximum(complete.sum(), 1),
            "valid": self.grid.valid & ~jnp.any(candidate | active | uncovered),
            "required_rays": required.sum(),
            "uncovered_rays": uncovered.sum(),
            "candidate_overflow": candidate.any(),
            "active_overflow": active.any(),
            "max_candidates": jnp.max(jnp.where(checkable, candidates, 0), initial=0),
            "max_neighbors": jnp.max(jnp.where(checkable, count, 0), initial=0),
        }

    def diagnostic_maps(self, x, y):
        """Inspect local support without fitting slopes or sampling brightness."""
        fields, (candidates, count) = self._query(x, y, None, maps=True)
        total, area_sum, support, density = fields
        width = self.config.max_neighbors
        candidate = candidates > 4 * width
        active = count > width
        covered = self.grid.valid & ~candidate & ~active & (total > _MIN_NORMALIZATION)
        return {
            "density": jnp.where(candidate, jnp.nan, density),
            "support_radius": jnp.where(candidate, jnp.nan, support),
            "area": jnp.where(covered, area_sum / jnp.where(covered, total, 1), jnp.nan),
            "neighbors": jnp.where(candidate, -1, count),
            "candidates": candidates,
            "candidate_overflow": candidate,
            "active_overflow": active,
            "coverage": covered,
        }

    def sample(self, x, y, pixels):
        """Gather within chunks to avoid retaining whole-raster stencils."""
        samples, _ = self._query(x, y, jnp.asarray(pixels))
        return samples

    def _query(self, x, y, pixels, *, normalization_only=False, maps=False):
        config = self.config
        radius = config.bandwidth_scale * jnp.sqrt(jnp.mean(self.grid.areas))

        def interpolate(delta, kernel, indices, support, density):
            if maps:
                area_sum = (kernel * jnp.asarray(self.grid.areas)[indices]).sum(axis=1)
                return kernel.sum(axis=1), area_sum, support[:, 0], density[:, 0]
            if normalization_only:
                return kernel.sum(axis=1)
            weights, valid = _mls(delta, support, kernel, config.mls_order)
            if pixels is not None:
                return jnp.sum(weights * pixels[indices], axis=-1), valid[:, 0]
            return weights, indices, valid[:, 0]

        return _local_queries(
            self.grid.nodes,
            jnp.stack((x, y), axis=-1),
            radius,
            config.max_neighbors,
            config.chunk_size,
            interpolate,
            adaptive=True,
        )
