"""Shared outputs of dense and operator pixelized-source inversions."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from TinyLensGpu.utils.cg_solver import PCGInfo
from TinyLensGpu.utils.lensing.mapping import UniformSourceGrid
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds, MixtureCDFGrid
from TinyLensGpu.utils.lensing.unstructured import (
    SparseWendlandMapping,
    UnstructuredBounds,
    UnstructuredConfig,
    UnstructuredGrid,
)
from TinyLensGpu.utils.pnpg_solver import PNPGInfo, ScatteredPNPGInfo
from TinyLensGpu.utils.schur_apg_solver import SchurAPGInfo
from TinyLensGpu.utils.fast_nnls.joint import JointInfo
from ._dense_nnls import DenseNNLSInfo


class InvalidReconstructionError(RuntimeError):
    """A consumer rejected an unconverged or nonfinite reconstruction."""


@jax.tree_util.register_pytree_node_class
class _HermiteBounds(tuple):
    """Uniform cubic support, preserving legacy four-value unpacking."""

    interpolation = "cubic_hermite"

    def tree_flatten(self):
        return tuple(self), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(children)


def result_bounds(bbox, source_model):
    """Retain static interpolation metadata through JIT and reconstruction."""
    interpolation = getattr(source_model, "interpolation", "bilinear")
    if isinstance(bbox, UnstructuredBounds):
        return UnstructuredBounds(
            tuple(bbox), bbox.grid, source_model.unstructured_config
        )
    if isinstance(bbox, MixtureCDFBounds):
        return MixtureCDFBounds(bbox.grid, interpolation)
    if interpolation == "cubic_hermite":
        return _HermiteBounds(bbox)
    return bbox


class InversionResult(NamedTuple):
    """One inversion's evidence and reconstruction on the returned source grid.

    ``solver_info`` reports convergence for operator, block-Schur and dense unstructured
    NNLS fits. Other dense fits return None. Operator failures zero the reconstruction.
    Dense reconstruction retains its existing numerical-failure behavior.
    ``log_evidence`` is ``None`` when only reconstruction was requested.
    Source-only FITS imports have no detector model image.
    """

    log_evidence: Array | None
    model_image: Array | None
    source_pixels: Array
    lens_amplitudes: Array | None
    source_bbox: tuple[Array, Array, Array, Array]
    solver_info: PCGInfo | PNPGInfo | ScatteredPNPGInfo | SchurAPGInfo | DenseNNLSInfo | JointInfo | None

    @classmethod
    def from_unstructured(
        cls,
        log_evidence: Array | None,
        model_image: Array | None,
        source_pixels: Array,
        lens_amplitudes: Array | None,
        source_grid: UnstructuredGrid,
        solver_info: PCGInfo | PNPGInfo | ScatteredPNPGInfo | SchurAPGInfo | DenseNNLSInfo | None,
        *,
        config: UnstructuredConfig = UnstructuredConfig(),
    ) -> InversionResult:
        """Keep native node ordering and use the bounding box only for extent."""
        nodes = source_grid.nodes
        if nodes.ndim != 2 or nodes.shape[1] != 2 or not nodes.shape[0]:
            raise ValueError("nodes must have shape (N, 2) with N > 0")
        _check_node_alignment(source_grid, source_pixels)
        return cls(
            log_evidence,
            model_image,
            source_pixels,
            lens_amplitudes,
            UnstructuredBounds.from_grid(source_grid, config),
            solver_info,
        )

    @property
    def reconstruction_valid(self):
        """Check one solve independently of evidence and gradient status."""
        valid = jnp.all(jnp.isfinite(self.source_pixels))
        if self.solver_info is not None:
            valid &= self.solver_info.converged
        for field in (self.model_image, self.lens_amplitudes):
            if field is not None:
                valid &= jnp.all(jnp.isfinite(field))
        if isinstance(self.source_bbox, UnstructuredBounds):
            valid &= self.source_bbox.grid.valid
        return valid

    def evaluate_source(self, x, y):
        """Return (brightness, valid) at broadcast physical coordinates.

        Unsupported samples are NaN. Use one reconstruction at a time,
        or vmap over a batch of results.
        """
        x, y = jnp.broadcast_arrays(jnp.asarray(x), jnp.asarray(y))
        mapping = self.source_grid
        interpolation = getattr(self.source_bbox, "interpolation", "bilinear")
        if isinstance(mapping, UnstructuredGrid):
            mapping = SparseWendlandMapping(mapping, self.source_bbox.config)
            values, valid = mapping.sample(x.ravel(), y.ravel(), self.source_pixels)
        else:
            weights, indices, valid = mapping.stencil(
                x.ravel(), y.ravel(), interpolation=interpolation
            )
            values = jnp.sum(
                weights * jnp.asarray(self.source_pixels)[indices], axis=-1
            )
        valid = valid & self.reconstruction_valid & jnp.isfinite(values)
        return jnp.where(valid, values, jnp.nan).reshape(x.shape), valid.reshape(
            x.shape
        )

    def grid_diagnostic_maps(self, x, y):
        """Inspect an unstructured grid at broadcast source coordinates.

        Pass x[None, :] and y[:, None] for a raster. Density is the raw
        Wendland envelope sum. Support radius uses coordinate units. Area
        is the normalized kernel average of physical node areas, NaN
        without coverage. Candidate overflow makes density and radius
        unknown (NaN) and neighbor count unavailable (-1). Coverage tests
        geometry independently of the reconstructed intensities.
        """
        grid = self.source_grid
        if not isinstance(grid, UnstructuredGrid):
            raise ValueError("Diagnostic maps require an unstructured grid")
        x, y = jnp.broadcast_arrays(jnp.asarray(x), jnp.asarray(y))
        mapping = SparseWendlandMapping(grid, self.source_bbox.config)
        fields = mapping.diagnostic_maps(x.ravel(), y.ravel())
        return {key: value.reshape(x.shape) for key, value in fields.items()}

    def rasterize_source(self, shape=(256, 256), *, extent=None):
        """Return (brightness, valid) at physical pixel centers.

        Shape is (rows, columns). Extent gives the outer pixel edges
        (xmin, xmax, ymin, ymax), defaulting to source_bbox. Row zero
        is at the bottom, suitable for imshow with origin="lower".
        """
        rows, columns = shape
        if rows <= 0 or columns <= 0:
            raise ValueError("Raster dimensions must be positive")
        xmin, xmax, ymin, ymax = self.source_bbox if extent is None else extent
        x = xmin + (jnp.arange(columns) + 0.5) * ((xmax - xmin) / columns)
        y = ymin + (jnp.arange(rows) + 0.5) * ((ymax - ymin) / rows)
        return self.evaluate_source(x, y[:, None])

    @property
    def source_grid(self) -> UniformSourceGrid | MixtureCDFGrid | UnstructuredGrid:
        """Physical coordinates corresponding to the reconstructed pixels."""
        if isinstance(self.source_bbox, UnstructuredBounds):
            _check_node_alignment(self.source_bbox.grid, self.source_pixels)
            return self.source_bbox.grid
        if isinstance(self.source_bbox, MixtureCDFBounds):
            return self.source_bbox.grid
        count = self.source_pixels.shape[-1]
        side = isqrt(count)
        if side * side != count:
            raise ValueError("A non-square source requires explicit node coordinates")
        return UniformSourceGrid.from_bbox(side, self.source_bbox)


def _check_node_alignment(grid: UnstructuredGrid, source_pixels: Array) -> None:
    """Include any batch dimensions added by JAX transformations."""
    shape = grid.nodes.shape[:-1]
    if grid.areas is None or grid.areas.shape != shape:
        raise ValueError(f"areas must have shape {shape} matching nodes")
    if source_pixels.shape != shape:
        raise ValueError(f"source_pixels must have shape {shape} matching nodes")


@dataclass(frozen=True)
class PositionDiagnostics:
    """Observed and ray-traced image positions for a constrained inversion."""

    penalty: float
    max_separation: float
    image_positions: Array  # (N, 2)
    source_positions: Array  # (N, 2)


@dataclass(frozen=True)
class InversionDiagnostics:
    """Host-side diagnostics from one pixelized-source inversion.

    ``valid`` is False when the solve did not converge or the
    reconstruction contains nonfinite values; ``invalid_reason`` explains it.
    ``chi2`` is the chi-square over active pixels only, while
    ``normalized_residuals`` is the full image in the established plot
    convention. ``regularization_scale`` is (n, n) for square grids and flat
    for scattered nodes. Uniform regularization uses ones. Optional effective-degrees-of-freedom and
    component-image fields stay ``None`` unless requested; an invalid
    reconstruction keeps the three statistics ``None`` and explains why in
    ``effective_dof_reason``. Both backends report score validity and
    any evidence failure separately from reconstruction validity.
    Dense NNLS labels its unconstrained Gaussian determinant approximation in
    ``evidence_approximation``. For unstructured NNLS, ``gradient_valid``
    requires valid evidence and a stable active set. None means unchecked.
    For dense scattered fits with valid node geometry, grid_diagnostics
    reports node and subray counts, area statistics, neighbor use and
    separate candidate and active overflow flags.
    """

    valid: bool
    invalid_reason: str | None
    normalized_residuals: Array
    chi2: float
    lambda_reg: float
    adaptive_reg_rho: float
    regularization_scale: Array
    position: PositionDiagnostics | None = None
    effective_parameters: float | None = None
    residual_dof: float | None = None
    reduced_chi2: float | None = None
    effective_dof_method: str | None = None
    effective_dof_reason: str | None = None
    source_image: Array | None = None
    lens_light_image: Array | None = None
    evidence_logdet: str | None = None
    evidence_valid: bool | None = None
    evidence_invalid_reason: str | None = None
    adaptive_reg_envelope: str = "asinh"
    # Dense Gaussian terms in z = D s coordinates. Both determinants include
    # global strength and, in joint mode, the lens-light block. Source energy is sᵀ R s.
    source_regularization_energy: float | None = None
    scaled_prior_logdet: float | None = None
    scaled_curvature_logdet: float | None = None
    # Foreground energy counted in the score (zero in source_only mode).
    lens_light_regularization_energy: float | None = None
    # Host-only fitted point and inputs for replay_source_fit.
    source_record: dict | None = None
    evidence_approximation: str | None = None
    gradient_valid: bool | None = None
    grid_diagnostics: dict[str, Array] | None = None
    evidence_mode: str | None = None


__all__ = [
    "InvalidReconstructionError",
    "InversionResult",
    "InversionDiagnostics",
    "PositionDiagnostics",
]
