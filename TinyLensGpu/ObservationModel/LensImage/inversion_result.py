"""Shared outputs of dense and operator pixelized-source inversions."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import NamedTuple

from jax import Array

from TinyLensGpu.utils.cg_solver import PCGInfo
from TinyLensGpu.utils.lensing.mapping import UniformSourceGrid
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds, MixtureCDFGrid
from TinyLensGpu.utils.lensing.unstructured import UnstructuredBounds, UnstructuredGrid
from TinyLensGpu.utils.pnpg_solver import PNPGInfo
from TinyLensGpu.utils.schur_apg_solver import SchurAPGInfo
from ._dense_nnls import DenseNNLSInfo


class InvalidReconstructionError(RuntimeError):
    """A consumer rejected an unconverged or nonfinite reconstruction."""


class InversionResult(NamedTuple):
    """One inversion's evidence and reconstruction on the returned source grid.

    ``solver_info`` reports convergence for operator and dense unstructured
    NNLS fits. Other dense fits return None. Operator failures zero the reconstruction.
    Dense reconstruction retains its existing numerical-failure behavior.
    ``log_evidence`` is ``None`` when only reconstruction was requested.
    """

    log_evidence: Array | None
    model_image: Array
    source_pixels: Array
    lens_amplitudes: Array | None
    source_bbox: tuple[Array, Array, Array, Array]
    solver_info: PCGInfo | PNPGInfo | SchurAPGInfo | DenseNNLSInfo | None

    @classmethod
    def from_unstructured(
        cls,
        log_evidence: Array | None,
        model_image: Array,
        source_pixels: Array,
        lens_amplitudes: Array | None,
        source_grid: UnstructuredGrid,
        solver_info: PCGInfo | PNPGInfo | SchurAPGInfo | DenseNNLSInfo | None,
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
            UnstructuredBounds.from_grid(source_grid),
            solver_info,
        )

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
    Dense NNLS labels its full Gaussian determinant approximation in
    ``evidence_approximation``. For unstructured NNLS, ``gradient_valid``
    requires valid evidence and a stable active set. None means unchecked.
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
    # global strength and any lens-light block. Source energy is sᵀ R s.
    source_regularization_energy: float | None = None
    scaled_prior_logdet: float | None = None
    scaled_curvature_logdet: float | None = None
    # Dense foreground energy ε aᵀa in physical amplitudes, zero without bases.
    lens_light_regularization_energy: float | None = None
    # Host-only fitted point and inputs for replay_source_fit.
    source_record: dict | None = None
    evidence_approximation: str | None = None
    gradient_valid: bool | None = None


__all__ = [
    "InvalidReconstructionError", "InversionResult",
    "InversionDiagnostics", "PositionDiagnostics",
]
