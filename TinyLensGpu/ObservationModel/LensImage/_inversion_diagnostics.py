"""Host-side diagnostic assembly shared by dense and operator inversions."""

# pyright: reportMissingImports=false

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from TinyLensGpu.utils.lensing.unstructured import UnstructuredBounds

from ._pixelized_regularization import source_grid_valid
from .source_record import source_fit_record
from .inversion_result import InversionDiagnostics, PositionDiagnostics


def reconstruction_diagnostics(model, result, scale) -> InversionDiagnostics:
    """Assemble validity, residual, and regularization diagnostics.

    Runs inside the model's current parameter context. Invalid
    reconstructions do not raise; validity is reported so consumers can
    reject them before producing formal output.
    """
    finite = all(
        bool(np.all(np.isfinite(np.asarray(value))))
        for value in (result.model_image, result.source_pixels, result.lens_amplitudes)
        if value is not None
    )
    reason = None
    if result.solver_info is not None and not bool(result.solver_info.converged):
        reason = f"Reconstruction did not converge: {result.solver_info}"
    stats = None
    if isinstance(result.source_bbox, UnstructuredBounds):
        stats = model.sim_obj.grid_diagnostics(result.source_bbox)
        failures = []
        for prefix, name, capacity in (
            ("reg_", "regularization", "max_reg_neighbors"),
            ("", "interpolation", "max_neighbors"),
        ):
            for kind in ("candidate", "active"):
                if stats.get(f"{prefix}{kind}_overflow", False):
                    failures.append(f"Unstructured {name} {kind} overflow. Increase {capacity}.")
        if stats["uncovered_rays"]:
            failures.append("Insufficient coverage for unstructured source interpolation.")
        if failures:
            reason = " ".join(failures)
        elif not stats["valid"]:
            reason = "Unstructured nodes require finite coordinates and positive finite areas."
    elif not source_grid_valid(result.source_bbox):
        reason = "MixCDF axes must be finite, strictly increasing and span their bounds"
    if not finite:
        detail = "Reconstruction contains nonfinite model, source, or lens-light values"
        reason = detail if reason is None else f"{reason}; {detail}"
    if scale is not None:
        scale_arr = np.asarray(scale)
        if not (np.all(np.isfinite(scale_arr)) and np.all(scale_arr > 0.0)):
            detail = "Regularization scale contains nonfinite or nonpositive values"
            reason = detail if reason is None else f"{reason}; {detail}"
    residuals = (model.image_data - result.model_image) / model.noise_map
    chi2 = float(jnp.sum(residuals[model.unmask] ** 2))
    n = model.source_model.n
    shape = result.source_pixels.shape if n is None else (n, n)
    scale = (
        jnp.ones(shape, dtype=result.source_pixels.dtype)
        if scale is None
        else jnp.asarray(scale).reshape(shape)
    )
    position = None
    if model._has_pos_penalty:
        bx, by = model.phys_model.deflection(model._pos_px, model._pos_py)
        distances = jnp.sqrt(
            (bx[:, None] - bx[None, :]) ** 2 + (by[:, None] - by[None, :]) ** 2
        )
        position = PositionDiagnostics(
            penalty=float(model._position_likelihood_penalty_jax()),
            max_separation=float(jnp.max(distances)),
            image_positions=jnp.stack((model._pos_px, model._pos_py), axis=-1),
            source_positions=jnp.stack((bx, by), axis=-1),
        )
    return InversionDiagnostics(
        source_record=source_fit_record(model, result),
        grid_diagnostics=stats,
        valid=reason is None,
        invalid_reason=reason,
        normalized_residuals=residuals,
        chi2=chi2,
        lambda_reg=float(jnp.exp(jnp.asarray(model.source_model.log_lambda_reg.value))),
        adaptive_reg_rho=float(
            jnp.asarray(getattr(model.source_model.adaptive_reg_rho, "value",
                                model.source_model.adaptive_reg_rho))
        ),
        regularization_scale=scale,
        position=position,
        adaptive_reg_envelope=getattr(model.source_model, "adaptive_reg_envelope", "asinh"),
    )


def evidence_diagnostics(
    diagnostics: InversionDiagnostics,
    method: str,
    valid,
    *,
    schur_solved=None,
    overlap_overflow=None,
) -> InversionDiagnostics:
    """Attach the score status while retaining the primary reconstruction status."""
    valid = bool(valid)
    reason = None
    if not valid:
        if not diagnostics.valid:
            reason = "Evidence requires a valid primary reconstruction."
        elif overlap_overflow is not None and bool(overlap_overflow):
            reason = "Overlap evidence active window support exceeded compaction capacity (overflow)."
            if schur_solved is not None and not bool(schur_solved):
                reason = f"{reason} Evidence auxiliary source-curvature solve failed."
        elif schur_solved is not None and not bool(schur_solved):
            reason = "Evidence auxiliary source-curvature solve failed."
        else:
            reason = "Evidence calculation returned a nonfinite value."
    return replace(
        diagnostics, evidence_logdet=method, evidence_valid=valid,
        evidence_invalid_reason=reason,
    )
