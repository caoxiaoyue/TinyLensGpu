"""Operator-based Bayesian evidence model for pixelized source inversions.

This module provides :class:`PixelizedImageProbModelOperator`, which uses
matrix-free operators and PCG or PNPG to solve the source inversion,
avoiding explicit construction of the (Nd × Ns) design matrix.

"""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral
from typing import Dict, NamedTuple, Optional, Union

import caskade as ck
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array

from TinyLensGpu.utils.inversion.spatial_blocks import prior_blocks, spatial_blocks
from TinyLensGpu.utils.lensing.unstructured import UnstructuredGrid
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFGrid
from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized_operator import (
    PixelizedLensOperator,
    SourceCurvatureData,
)
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel
from TinyLensGpu.utils.cg_solver import (
    pcg_solve,
    pcg_solve_with_implicit_grad,
    PCGInfo,
    JacobiPreconditioner,
    BlockSchurPreconditioner,
    FastBlockDiagPreconditioner,
    apply_preconditioner,
    prepare_schur_factor_inverse,
)
from TinyLensGpu.utils.gmg_preconditioner import (
    StaticGMGHierarchy,
    build_gmg_preconditioner,
)
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import (
    EPSILON_REG,
    validate_lens_light_regularization,
)
from TinyLensGpu.utils.pnpg_solver import pnpg_nnls_solve_with_implicit_grad, PNPGInfo
from TinyLensGpu.utils.schur_apg_solver import (
    schur_apg_nnls_solve_with_implicit_grad,
    SchurAPGInfo,
)
from TinyLensGpu.utils.inversion._reg_stencils import reg_matvec_2d
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
    RegData,
    ScaledScatteredPrecision,
)
from .inversion_result import InversionDiagnostics, InversionResult, result_bounds
from ._evidence_floor import (
    score_with_evidence_floor,
    solve_and_certify_evidence_floor,
    validate_evidence_floor,
)
from ._inversion_diagnostics import evidence_diagnostics, reconstruction_diagnostics
from ._inversion_score import penalize_invalid_evidence
from ._overlap_logdet import OverlapLogdet
from ._source_slq import (
    SourceLogdets, scattered_probes, scattered_slq, second_order_slq_method, source_slq,
)
from ._slq_exact_small import EXACT_SMALL_GRID_MAX_N
from ._slq_logdet import ProbingSLQLogdet
from ._pixelized_regularization import (
    scattered_prior,
    source_grid_valid,
    unit_source_prior,
    is_concrete_finite_bbox,
    is_fixed as _is_fixed,
    adaptive_reg_scale,
    prepare_adapt_image,
    project_adapt_image,
    safe_inv_scale,
)
from ._position_likelihood import (
    resolve_position_likelihood_attrs,
    compute_position_penalty_jax,
)


_SMALL_GRID_BLOCK_MAX_N = 6
_UNSET = object()
_DEFAULT_SLQ_BUDGETS = {
    "zero-order": (4, 12),
    "first-order": (3, 12),
    "second-order": (3, 8),
}


class _PreparedData:
    """Fixed-input cache prepared at construction with lazy SLQ prior state."""

    __slots__ = (
        "image_adjoint",
        "noise_weights",
        "projected_brightness",
        "regularization",
        "mapping",
        "lumped_noise_weights",
        "_slq_prior_getter",
        "_slq_prior_override",
    )

    def __init__(
        self,
        image_adjoint: Array,
        noise_weights: Array,
        projected_brightness: Array | None,
        regularization: tuple | None = None,
        mapping: tuple | None = None,
        lumped_noise_weights: Array | None = None,
        slq_prior_getter=None,
        slq_prior_override=_UNSET,
    ) -> None:
        self.image_adjoint = image_adjoint
        self.noise_weights = noise_weights
        self.projected_brightness = projected_brightness
        self.regularization = regularization
        self.mapping = mapping
        self.lumped_noise_weights = lumped_noise_weights
        self._slq_prior_getter = slq_prior_getter
        self._slq_prior_override = slq_prior_override

    @property
    def slq_prior_diagonal(self):
        if self._slq_prior_override is not _UNSET:
            return self._slq_prior_override
        if self._slq_prior_getter is None:
            return None
        return self._slq_prior_getter()

    def _replace(self, **kwargs) -> "_PreparedData":
        valid_fields = {
            "image_adjoint",
            "noise_weights",
            "projected_brightness",
            "regularization",
            "mapping",
            "lumped_noise_weights",
            "slq_prior_diagonal",
        }
        unknown = set(kwargs) - valid_fields
        if unknown:
            raise ValueError(f"Got unexpected field names: {sorted(unknown)!r}")
        override = kwargs.get("slq_prior_diagonal", self._slq_prior_override)
        return _PreparedData(
            image_adjoint=kwargs.get("image_adjoint", self.image_adjoint),
            noise_weights=kwargs.get("noise_weights", self.noise_weights),
            projected_brightness=kwargs.get(
                "projected_brightness", self.projected_brightness,
            ),
            regularization=kwargs.get("regularization", self.regularization),
            mapping=kwargs.get("mapping", self.mapping),
            lumped_noise_weights=kwargs.get(
                "lumped_noise_weights", self.lumped_noise_weights,
            ),
            slq_prior_getter=self._slq_prior_getter,
            slq_prior_override=override,
        )


class _EvaluationDetails(NamedTuple):
    block_chols: Array | list[Array] | None
    reg_blocks: Array | list[Array] | None
    lambda_reg: Array
    model_source: Array
    model_lens: Array | None
    scale: Array | None
    evidence_valid: Array | None
    schur_solved: Array | None
    bbox: tuple | None = None
    overlap_overflow: Array | None = None
    source_logdets: SourceLogdets | None = None
    source_energy: Array | None = None


class PixelizedImageProbModelOperator(ck.Module):
    """Operator evidence model for a pixelized source and optional lens light.

    Same public API as :class:`PixelizedImageProbModel` but uses matrix-free
    operators and iterative source solvers instead of explicit Cholesky
    decomposition. ``solver_type="pcg"`` is unconstrained. The ``"pnpg"``
    solver enforces non-negativity on source pixels and lens-light
    intensities while retaining the unconstrained-curvature operator logdet
    approximation. PNPG uses diagonal metric equilibration and is preferred for
    ill-conditioned joint source/MGE systems.

    Unstructured grids support source-only and joint reconstruction with zero-order
    or first-order (MLS or graph) metric energy via
    ``reconstruct()`` and ``forward_model()``. Pass a fixed UnstructuredGrid,
    image_plane_anchors or the same automatic seed inputs as the dense model.
    PCG reports the recomputed residual norm and iteration count.
    PNPG constrains both blocks for either MLS order. Only order zero
    preserves nonnegativity between nodes. The reported
    ``unconstrained_curvature`` approximation uses the selected determinants
    including binding variables and omits truncated Gaussian normalization.
    Fixed probes do not eliminate SLQ error in the score or its gradient.
    Check ``solver_info.gradient_valid`` for KKT and active-set stability.
    A failed adjoint solve can still return NaNs during reverse mode.
    Set pcg_max_iter, pcg_backward_max_iter and pcg_rtol before tracing.
    For evidence, call evaluate() or differentiate the scalar model with
    jax.value_and_grad. Both determinants use paired, diagonally equilibrated
    SLQ. Only ``evidence_mode="joint"`` adds the undamped lens Schur log determinant and the
    lens prior normalization. A nonfinite estimate rejects the score and its gradient while
    retaining a converged reconstruction in evaluate_with_diagnostics().

    On square grids GMG and block preconditioning support all three solvers on fixed and
    dynamic grids with either regularization geometry and weighting. Joint
    solves scale only the source variables. Block-Schur damping affects the
    preconditioner alone, preserving the full source–lens-light coupling
    and the separate lens-light penalty in the fitted objective.

    Fixed inputs are prepared at construction. Configure parameter modes first;
    rebuild this model and its compiled likelihood after changing fixed physical
    parameters, parameter modes, observation data, or source-grid settings.
    Dynamic parameter values and solver controls are not cached. ``evaluate``
    returns evidence and reconstruction from the same solve.

    PCG, PNPG and Schur APG support first-order reverse-mode derivatives of
    reconstructions and evidence via implicit differentiation for both
    ``fixed_source_bbox`` and inferred dynamic source bboxes.
    Constrained solves require a locally stable active set. Failed solves or invalid
    active sets yield NaN gradients. A failed primary solve returns zero
    reconstruction arrays, and an evidence failure retains any valid primary
    reconstruction. Both failures yield a finite sampling penalty.

    Parameters
    ----------
    image_data : array_like
        Observed 2D image data.
    noise_map : array_like
        Positive per-pixel noise standard deviations.
    psf_kernel : array_like
        PSF kernel used by FFT convolution.
    dpix : float
        Native image pixel scale.
    phys_model : PhysicalModel
        Physical model with exactly one pixelized source.
    mask : array_like, optional
        Boolean mask where ``True`` pixels are excluded from the fit after PSF
        convolution. Lens light there can still reach fitted pixels.
    arc_mask : array_like, optional
        Fixed image-plane selection for automatic source grids and pre-PSF
        source light. True excludes a pixel. Defaults to mask; active pixels
        must be a nonempty subset of the fit. Does not mask lens light.
    nsub : int, optional
        Subsampling factor (default: 1).
    position_likelihood : dict, optional
        Position likelihood constraint configuration.
    solver_type : {"pcg", "pnpg", "schur_apg"}, optional
        Source solver. ``"pcg"`` is unconstrained. ``"pnpg"`` and ``"schur_apg"``
        solve the matrix-free non-negative quadratic with all joint linear
        parameters constrained to be non-negative; ``"schur_apg"`` combines
        factor-form QR Schur-complement lens initialization, masked Block-Schur
        PCG, flat adaptive projected Nesterov, and optional active-set polishing.
    lens_light_regularization : float, optional
        Positive lens-light diagonal stabilization (default 1e-3).
    evidence_mode : {"source_only", "joint"}, optional
        By default only source energy and determinants enter the score.
        ``joint`` also includes lens energy, prior and Schur determinant.
        Both modes solve jointly and use the full residual.
    evidence_logdet : {"slq", "overlap", "block"}, optional
        Log-determinant estimator for Bayesian evidence. The default ``"slq"``
        for historical pixel/node block and GMG fits uses matched-pivot
        Parallel Cyclic Reduction for first-order
        regularization, and row-paired Cholesky Parallel Cyclic Reduction with
        an a-posteriori conditioning guard (paired with exact uniform or
        square-root Block-QR prior determinant) for second-order regularization,
        falling back to matched-pivot square-root Block-QR whenever cyclic
        reduction fails, is ill-conditioned for the working dtype, or the prior
        dominates.
        It combines unsquared Golub-Kahan bidiagonalization with 2D
        signed-probing Stochastic Lanczos Quadrature (and an exact
        square-root determinant-lemma evaluation for tiny ``n <= 6`` grids)
        plus the lens-light Schur term in joint evidence mode. With zero-order
        regularization it uses an exact determinant when at most 36 pixels
        are fitted or at most 36 source nodes have nonzero data support.
        The first- and second-order paths
        remove the common precision scale and use ``log(I - K)`` Lanczos
        for the small residual ``K`` when the prior dominates. The zero-order
        iterative estimate flags evidence as invalid if the smallest
        square-root ratio of prior to preconditioner precision is at or below
        ``max(1e-12, 4 * sqrt(2) * eps)``, where ``eps`` is the working dtype's
        machine epsilon. This accounts for both Golub-Kahan breakdown scales.
        ``"overlap"`` uses ChromaticOverlap periodic batched FFT principal-window
        determinant ratios. A single window is exact. Multiple windows
        use inclusion-exclusion, with a smooth halo in computational grid
        coordinates when colors repeat. Full coloring removes aliasing only.
        ``"block"`` uses disjoint principal prior blocks and native-ray
        data blocks with diagonal PSF precision and factorization jitter.
        It does not approximate the source solve itself. Both estimators
        use the current scaled prior, including its boundary anchors.
    evidence_block_size : int, optional
        Source tile width for Overlap (default: 10), independent of
        the solver preconditioner block size.
    preconditioner_type : {"gmg", "block", "jacobi"}, optional
        Unstructured PCG and PNPG default to Jacobi. Select "block" for spatial
        block Jacobi with up to block_size nodes per Morton-order group,
        recomputed at each proposal. Square-grid source-only PCG
        supports SLQ with all three preconditioners.
        For Jacobi, metric energy or derivative weighting, SLQ whitens data
        using the proposal's diagonal or cyclic reduction prior factor.
        Second-order float32 uses paired SLQ on diagonally equilibrated prior
        and posterior actions. Grids with n <= 6 use all sublattices and n²
        steps for either approach.
        Source preconditioner for PCG, PNPG, and Schur-APG. The default
        ``"gmg"`` builds a Galerkin Geometric Multigrid V-cycle preconditioner
        with Cauchy-Schwarz lumped data bounds on larger grids, and
        automatically uses exact single-block Cholesky on tiny ``n <= 6`` grids
        that fit within ``block_size`` (where GMG has no coarse levels).
        ``"block"`` always uses the block-diagonal Cholesky preconditioner.
    slq_probe_count : int or None, optional
        Unstructured grids use fixed randomized Walsh probes (default 16)
        shared by the prior and curvature. Increase count to reduce trace
        error and depth to reduce quadrature error. Use stride on square grids.
    slq_probing_stride : int or None, optional
        2D sublattice stride ``p`` for ``evidence_logdet="slq"``. ``None``
        uses 3 (up to 9 probes) for first- and second-order regularization, and
        4 (up to 16 probes) for zero-order regularization, yielding up to
        ``p^2`` graph-colored probes.
    slq_lanczos_steps : int or None, optional
        Quadrature steps per probe for ``evidence_logdet="slq"``. ``None``
        uses 12 for first- and zero-order regularization and 8 for
        second-order regularization on square grids. Unstructured grids
        default to 24 steps, capped at the node count.
    slq_seed : int, optional
        Non-negative random seed for fixed signed probes (default: 42).
    fixed_source_grid : MixtureCDFGrid or UnstructuredGrid, optional
        Fixed scattered nodes replace automatic or supplied image-plane anchors.
        Pass a reference inversion's ``result.source_grid`` to freeze both
        MixCDF axes and maps. Trial rays and luminosity weights still vary.
        Mutually exclusive with ``fixed_source_bbox``.
    fixed_source_bbox : tuple, optional
        Fixed square ``(xmin, xmax, ymin, ymax)`` for uniform grids. When
        no geometry is supplied, infer a bbox from seed rays (fixed-mass
        models infer and cache the geometry once at construction). Omitting
        ``fixed_source_bbox`` is recommended for mass-model inference —
        especially radial mass-slope ``gamma`` and MST-degenerate parameters —
        because fixed source boxes introduce systematic bias. Reserve
        ``fixed_source_bbox`` for fixed-mass reconstructions on a prescribed
        coordinate frame, controlled numerical comparisons, or explicit
        source-support priors. Rebuild this model after changing any fixed
        physical parameter, parameter mode, the observations or grid settings.
    adapt_image : array_like, optional
        Fixed, PSF-convolved reference source arc on the native image grid.
        At each mass proposal the active subpixel rays project its brightness
        onto the current source nodes. Required for adaptive rho, including
        dynamic rho initialized at zero. Dynamic MixCDF requires a reference
        for brightness (default) and SNR weighting, but not uniform weighting.
        Each seed pixel shares its weight equally among its rays. Zero total
        weight produces uniform source spacing on the seed extent.
        An empty arc region cannot define an extent and is rejected.
    source_bbox_padding : float, optional
        Fractional padding passed to source-plane bbox inference when
        no fixed geometry is supplied (default: 0.0 — no extra padding).
    source_bbox_outlier_frac : float, optional
        Fraction of ray-traced source-plane points trimmed from each tail
        during bbox inference when no fixed geometry is supplied
        (default: 0.0 — use absolute min/max).
    pnpg_max_iter : int, optional
        Fixed projected-Nesterov iteration budget.
    pnpg_rtol : float, optional
        Componentwise-scaled KKT tolerance used to gate the likelihood.
    pnpg_power_iter : int, optional
        Power iterations used to estimate the equilibrated Lipschitz constant.
    pnpg_comp_rel_tol : float, optional
        Relative strict-complementarity margin for implicit derivatives
        (default: 1e-4). This does not change forward convergence. Redundant
        bright bases may need a smaller margin in double precision; verify
        KKT accuracy and finite-difference derivatives before using it.
    initial_source : array_like, optional
        Finite nodal intensities for the initial solver iterate. Requires
        ``fixed_source_bbox`` so the node coordinates stay fixed. Joint fits
        initialize the lens-light intensities at zero.
    """

    def __init__(
        self,
        image_data: Union[np.ndarray, Array],
        noise_map: Union[np.ndarray, Array],
        psf_kernel: Union[np.ndarray, Array],
        dpix: float,
        phys_model: PhysicalModel,
        mask: Union[np.ndarray, Array, None] = None,
        arc_mask: Union[np.ndarray, Array, None] = None,
        nsub: int = 1,
        position_likelihood: Optional[Dict] = None,
        block_size: int = 10,
        solver_type: str = "pcg",
        fixed_source_bbox: tuple[float, float, float, float] | None = None,
        source_bbox_padding: float = 0.0,
        source_bbox_outlier_frac: float = 0.0,
        pnpg_max_iter: int = 1000,
        pnpg_rtol: float = 2e-2,
        pnpg_power_iter: int = 20,
        lens_light_regularization: float = EPSILON_REG,
        pnpg_comp_rel_tol: float = 1e-4,
        *,
        initial_source: Union[np.ndarray, Array, None] = None,
        fixed_source_grid: MixtureCDFGrid | UnstructuredGrid | None = None,
        image_plane_anchors: Union[np.ndarray, Array, None] = None,
        source_seed_image: Union[np.ndarray, Array, None] = None,
        source_seed_weights: Union[np.ndarray, Array, None] = None,
        adapt_image: Union[np.ndarray, Array, None] = None,
        evidence_mode: str = "source_only",
        evidence_logdet: str = "slq",
        evidence_block_size: int = 10,
        preconditioner_type: str | None = None,
        slq_probe_count: int | None = None,
        slq_probing_stride: int | None = None,
        slq_lanczos_steps: int | None = None,
        slq_seed: int = 42,
        schur_apg_max_iter: int = 600,
        schur_apg_rtol: float = 5e-3,
        schur_apg_polish: bool | None = None,
        schur_apg_comp_rel_tol: float = 1e-4,
        schur_apg_diag_gap_tol: float = 0.0,
    ) -> None:
        super().__init__("pixelized_image_prob_model_operator")
        if solver_type not in ("pcg", "pnpg", "schur_apg"):
            raise ValueError(
                "solver_type must be 'pcg', 'pnpg', or 'schur_apg', "
                f"got {solver_type!r}"
            )
        if evidence_mode not in ("source_only", "joint"):
            raise ValueError("evidence_mode must be 'source_only' or 'joint'.")
        self.evidence_mode = evidence_mode
        if evidence_logdet not in ("slq", "overlap", "block"):
            raise ValueError("evidence_logdet must be 'slq', 'overlap', or 'block'.")
        self._unstructured = any(
            getattr(source, "unstructured_config", None) is not None
            for source in phys_model.source_light
        )
        if preconditioner_type is None:
            preconditioner_type = "jacobi" if self._unstructured else "gmg"
        if preconditioner_type not in ("gmg", "block", "jacobi"):
            raise ValueError("preconditioner_type must be 'gmg', 'block' or 'jacobi'.")
        if (
            isinstance(evidence_block_size, bool)
            or not isinstance(evidence_block_size, Integral)
            or evidence_block_size < 1
        ):
            raise ValueError("evidence_block_size must be a positive integer.")
        if slq_probe_count is not None and (
            not self._unstructured or isinstance(slq_probe_count, bool)
            or not isinstance(slq_probe_count, Integral) or slq_probe_count < 1
        ):
            raise ValueError("slq_probe_count requires a positive integer and unstructured grid")
        if slq_probing_stride is not None and (
            isinstance(slq_probing_stride, bool)
            or not isinstance(slq_probing_stride, Integral)
            or slq_probing_stride < 1
        ):
            raise ValueError("slq_probing_stride must be a positive integer.")
        if slq_lanczos_steps is not None and (
            isinstance(slq_lanczos_steps, bool)
            or not isinstance(slq_lanczos_steps, Integral)
            or slq_lanczos_steps < 1
        ):
            raise ValueError("slq_lanczos_steps must be a positive integer.")
        if isinstance(slq_seed, bool) or not isinstance(slq_seed, Integral) or slq_seed < 0:
            raise ValueError("slq_seed must be a non-negative integer.")
        self.evidence_logdet = evidence_logdet
        self.evidence_block_size = int(evidence_block_size)
        self.preconditioner_type = preconditioner_type
        self.slq_seed = int(slq_seed)
        self.solver_type = solver_type
        self.lens_light_regularization = validate_lens_light_regularization(
            lens_light_regularization
        )

        self.image_data = jnp.asarray(image_data)
        self.noise_map = jnp.asarray(noise_map)
        if jnp.any(self.noise_map <= 0.0):
            raise ValueError("noise_map must contain only positive values")

        self.phys_model = phys_model
        sim_config = SimulatorConfig(
            dpix=dpix,
            npix=int(self.image_data.shape[0]),
            psf_kernel=psf_kernel,
            nsub=nsub,
            mask=mask,
            arc_mask=arc_mask,
            source_bbox_padding=source_bbox_padding,
            source_bbox_outlier_frac=source_bbox_outlier_frac,
            fixed_source_grid=fixed_source_grid,
            image_plane_anchors=image_plane_anchors,
            source_seed_image=source_seed_image,
            source_seed_weights=source_seed_weights,
            adapt_image=adapt_image,
            noise_map=self.noise_map,
        )
        self.sim_obj = PixelizedLensOperator(
            self.phys_model, sim_config,
        )
        self._fixed_source_bbox = self.sim_obj.grid_builder.fixed_bounds(
            self._validate_fixed_source_bbox(fixed_source_bbox)
        )
        self.n_lens_light = self.sim_obj.n_lens_light
        self.has_lens_light = self.sim_obj.has_lens_light
        self.unmask = ~jnp.asarray(sim_config.mask, dtype=bool)
        self.data_1d = self.image_data[self.unmask]
        self.noise_1d = self.noise_map[self.unmask]
        if not jnp.all(jnp.isfinite(self.noise_1d)):
            raise ValueError("noise_map must be finite at fitted pixels")
        self.logdet_C = jnp.sum(jnp.log(self.noise_1d**2))

        (
            self._pos_px,
            self._pos_py,
            self._pos_thr,
            self._pos_minl,
            self._has_pos_penalty,
        ) = resolve_position_likelihood_attrs(position_likelihood)

        self._adapt_brightness = prepare_adapt_image(
            adapt_image, self.image_data, self.noise_map, self.sim_obj,
            self.source_model.adaptive_reg_rho, self._fixed_source_bbox,
        )
        for name, budget in (
            ("pnpg_max_iter", pnpg_max_iter),
            ("pnpg_power_iter", pnpg_power_iter),
            ("schur_apg_max_iter", schur_apg_max_iter),
        ):
            if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name, tolerance in (
            ("pnpg_rtol", pnpg_rtol),
            ("pnpg_comp_rel_tol", pnpg_comp_rel_tol),
            ("schur_apg_rtol", schur_apg_rtol),
            ("schur_apg_comp_rel_tol", schur_apg_comp_rel_tol),
            ("schur_apg_diag_gap_tol", schur_apg_diag_gap_tol),
        ):
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.pnpg_max_iter = int(pnpg_max_iter)
        self.pnpg_rtol = float(pnpg_rtol)
        self.pnpg_power_iter = int(pnpg_power_iter)
        self.pnpg_comp_rel_tol = float(pnpg_comp_rel_tol)
        if self._unstructured:
            if slq_probing_stride is not None:
                raise ValueError("Use slq_probe_count for unstructured grids")
            if solver_type == "schur_apg" or preconditioner_type == "gmg":
                raise ValueError(
                    "Unstructured reconstruction requires PCG or PNPG "
                    "with Jacobi or block preconditioning"
                )
            if preconditioner_type == "block":
                if (
                    isinstance(block_size, bool)
                    or not isinstance(block_size, Integral)
                    or block_size < 1
                ):
                    raise ValueError("block_size must be a positive integer")
                self.block_size = min(int(block_size), self.source_model.n_nodes)
            if evidence_logdet != "slq" or initial_source is not None:
                raise ValueError("Unstructured inversion does not support block/overlap evidence or initial_source")
            self.reg_type = self.source_model.regularization_type
            self.slq_probe_count = 16 if slq_probe_count is None else int(slq_probe_count)
            self.slq_lanczos_steps = 24 if slq_lanczos_steps is None else int(slq_lanczos_steps)
            self._slq_probes = scattered_probes(
                self.sim_obj.n_source_pixels, self.slq_probe_count, self.slq_seed,
            )
            initial = None
            if all(param.value is not None for param in self.get_dynamic_params()):
                initial = self.grid_diagnostics()
            object.__setattr__(self, "initial_grid_diagnostics", initial)
            self.pcg_backward_max_iter = None
            self.pcg_max_iter = 400
            self.pcg_rtol = 1e-9 if self.data_1d.dtype == jnp.float64 else 1e-5
            return

        source_n = int(self.source_model.n)
        self._use_jacobi = preconditioner_type == "jacobi"
        self._bind_prior = self._use_jacobi or (
            self.source_model.regularization_geometry != "pixel"
            or self.source_model.adaptive_reg_weighting_scheme != "node"
        )
        if self._use_jacobi and (self.has_lens_light or solver_type != "pcg"):
            raise ValueError("Jacobi requires source-only PCG.")
        self.reg_type = self.source_model.regularization_type
        default_stride, default_steps = _DEFAULT_SLQ_BUDGETS.get(self.reg_type, (4, 12))
        if slq_probing_stride is None:
            slq_probing_stride = default_stride
        if slq_lanczos_steps is None:
            slq_lanczos_steps = default_steps
        self.slq_probing_stride = int(slq_probing_stride)
        self.slq_lanczos_steps = int(slq_lanczos_steps)
        self.reg_builder = None if self._bind_prior else FiniteDifferenceRegularization(
            source_n,
            self.reg_type,
            adaptive_reg_weighting_scheme="node",
        )
        self._initial_linear = None
        if initial_source is not None:
            if self._fixed_source_bbox is None:
                raise ValueError("initial_source requires a fixed_source_bbox.")
            initial = jnp.asarray(initial_source)
            if initial.shape == (source_n, source_n):
                initial = initial.ravel()
            if initial.shape != (source_n**2,) or not jnp.all(jnp.isfinite(initial)):
                raise ValueError("initial_source must contain n² finite node intensities.")
            self._initial_linear = jnp.pad(initial, (0, self.n_lens_light))

        # Block-diagonal preconditioner settings
        self.block_size = int(block_size)
        # On tiny grids (n <= 6) that fit in one block, GMG has no coarse
        # levels and degenerates to a diagonal data approximation; exact
        # single-block Cholesky captures all native off-diagonal couplings and
        # improves PCG accuracy and repeatability without changing the public
        # preconditioner_type setting.
        self._use_gmg = (
            self.preconditioner_type == "gmg"
            and source_n > min(self.block_size, _SMALL_GRID_BLOCK_MAX_N)
        )
        self._needs_blocks = evidence_logdet == "block" or preconditioner_type == "block" or (
            preconditioner_type == "gmg" and not self._use_gmg
        )
        self._use_zero_slq = self.reg_type == "zero-order" and source_n > EXACT_SMALL_GRID_MAX_N
        use_factored_slq = evidence_logdet == "slq" and (
            not self._bind_prior or self._use_zero_slq
        )
        self._needs_lumped_diag = self._use_gmg or use_factored_slq

        # PCG settings
        self.pcg_max_iter = 400
        self.pcg_rtol = 1e-5
        self.schur_apg_max_iter = int(schur_apg_max_iter)
        self.schur_apg_rtol = float(schur_apg_rtol)
        if schur_apg_polish is not None and not isinstance(schur_apg_polish, bool):
            raise ValueError("schur_apg_polish must be None or a bool")
        self.schur_apg_polish = schur_apg_polish
        self.schur_apg_comp_rel_tol = float(schur_apg_comp_rel_tol)
        self.schur_apg_diag_gap_tol = float(schur_apg_diag_gap_tol)

        self._gmg_hierarchy = (
            StaticGMGHierarchy(source_n, self.reg_type)
            if self._use_gmg
            else None
        )
        self._overlap_logdet = None
        self._slq_logdet = None

        with ck.ActiveContext(self):
            image_adjoint, noise_weights = self.sim_obj.prepare_observation(
                self.data_1d,
                self.noise_1d,
            )
            lumped_noise_weights = (
                self.sim_obj.prepare_lumped_weights(self.noise_1d)
                if self._needs_lumped_diag
                else None
            )
            regularization = mapping = projected_brightness = None
            mass_fixed = all(_is_fixed(mass) for mass in self.phys_model.lens_mass)
            bbox = self._fixed_source_bbox
            cached_betas_sub = None
            if bbox is None and mass_fixed:
                xmin, xmax, ymin, ymax, bx_sub, by_sub, sx, sy = self._get_bbox()
                inferred = (xmin, xmax, ymin, ymax)
                if is_concrete_finite_bbox(inferred):
                    bbox = self.sim_obj.grid_builder.with_geometry(inferred, sx, sy)
                    cached_betas_sub = (bx_sub, by_sub)
            object.__setattr__(self, "_cached_source_bbox", bbox)
            if bbox is not None:
                if mass_fixed:
                    op_data = self.sim_obj.precompute_operator_data(
                        *bbox, _betas_sub=cached_betas_sub, _grid=getattr(bbox, "grid", None),
                    )
                    rhs = self.sim_obj.build_rhs(
                        self.data_1d,
                        self.noise_1d,
                        *bbox,
                        op_data=op_data,
                        image_adjoint=image_adjoint,
                    )
                    data_blocks = (
                        self.sim_obj.build_data_blocks(
                            self.noise_1d,
                            *bbox,
                            self.block_size,
                            noise_weights,
                        )
                        if self._needs_blocks
                        else None
                    )
                    d_lfull = (
                        self.sim_obj.compute_lumped_data_diagonal(
                            op_data, lumped_noise_weights,
                        )
                        if self._needs_lumped_diag
                        else None
                    )
                    d_diag = (
                        self.sim_obj.compute_data_diagonal(
                            op_data, noise_weights,
                        )
                        if self._use_gmg
                        else None
                    )
                    mapping = (op_data, rhs, data_blocks, d_lfull, d_diag)
                    if self._adapt_brightness is not None:
                        projected_brightness = self._project_reference(op_data, bbox)
            fixed_geometry = (bbox, mapping[0]) if mapping is not None else None
            if evidence_logdet == "overlap":
                self._overlap_logdet = OverlapLogdet(
                    self.sim_obj, self.reg_builder, self.noise_1d,
                    self.evidence_block_size,
                    fixed_geometry=fixed_geometry,
                    initial_bbox=bbox,
                )
            elif use_factored_slq:
                self._slq_logdet = ProbingSLQLogdet(
                    self.sim_obj, self.reg_builder, self.noise_1d,
                    probing_stride=self.slq_probing_stride,
                    lanczos_steps=self.slq_lanczos_steps,
                    seed=self.slq_seed,
                    fixed_geometry=fixed_geometry,
                )
            rho = self.source_model.adaptive_reg_rho
            if bbox is not None and not self._bind_prior:
                base_reg_data = self._regularization_data(scale=None)
                blocks = (
                    self.reg_builder.block_matrices(
                        scale=None, block_size=self.block_size, dtype=self._reg_dtype(bbox=bbox),
                    )
                    if self._needs_blocks
                    else None
                )
                if evidence_logdet == "block":
                    cached_logdet_h = self._regularization_logdet(None, blocks, bbox=bbox)
                else:
                    cached_logdet_h = None
                regularization = (base_reg_data, blocks, cached_logdet_h)
            default_slq_prior_dtype = None
            if self._slq_logdet is not None:
                dtype_inputs = [
                    self.noise_1d,
                    self.sim_obj.psf_kernel,
                    self.image_data,
                ]
                if lumped_noise_weights is not None:
                    dtype_inputs.append(lumped_noise_weights)
                if mapping is not None and mapping[3] is not None:
                    dtype_inputs.append(mapping[3])
                if bbox is not None:
                    dtype_inputs.append(bbox[0])
                if (
                    bbox is not None
                    and _is_fixed(rho)
                    and (self._adapt_brightness is None or mass_fixed)
                ):
                    dtype_scale = adaptive_reg_scale(
                        projected_brightness,
                        rho,
                        envelope=self.source_model.adaptive_reg_envelope,
                    )
                    if dtype_scale is not None:
                        dtype_inputs.append(dtype_scale)
                if self.source_model.log_lambda_reg.value is not None:
                    dtype_inputs.append(jnp.asarray(self.source_model.log_lambda_reg.value))
                default_slq_prior_dtype = jnp.result_type(*dtype_inputs)
            object.__setattr__(self, "_default_slq_prior_dtype", default_slq_prior_dtype)
            object.__setattr__(self, "_slq_prior_cache", {})
            object.__setattr__(
                self, "_prepared",
                _PreparedData(
                    image_adjoint,
                    noise_weights,
                    projected_brightness,
                    regularization,
                    mapping,
                    lumped_noise_weights,
                    slq_prior_getter=(
                        self._get_slq_prior_state
                        if self._slq_logdet is not None
                        else None
                    ),
                ),
            )

    def _get_slq_prior_state(self, dtype=None):
        """Lazily compute and cache the uniform symmetric SLQ prior state (tracer-safe)."""
        if self._prepared._slq_prior_override is not _UNSET:
            return self._prepared._slq_prior_override
        if self._slq_logdet is None:
            return None
        target_dtype = (
            self._default_slq_prior_dtype if dtype is None else jnp.dtype(dtype)
        )
        canon_dtype = jax.dtypes.canonicalize_dtype(target_dtype)
        cache_key = (
            canon_dtype,
            getattr(jax.config, "jax_default_device", None),
        )
        cache = self._slq_prior_cache
        if cache_key in cache:
            return cache[cache_key]
        if hasattr(self._slq_logdet, "prepare_prior_state"):
            state = self._slq_logdet.prepare_prior_state(
                None, dtype=canon_dtype,
            )
        elif hasattr(self._slq_logdet, "prepare_prior_diagonal"):
            state = self._slq_logdet.prepare_prior_diagonal(None)
        else:
            return None
        # Never cache JAX tracers when first invoked inside jax.jit/vmap; cache
        # only concrete arrays (zero leaked tracers).
        if not any(
            isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(state)
        ):
            cache[cache_key] = state
        return state

    @staticmethod
    def _validate_fixed_source_bbox(
        fixed_source_bbox: tuple[float, float, float, float] | None,
    ) -> tuple[Array, Array, Array, Array] | None:
        if fixed_source_bbox is None:
            return None
        if len(fixed_source_bbox) != 4:
            raise ValueError(
                "fixed_source_bbox must be a 4-tuple "
                "(xmin, xmax, ymin, ymax)."
            )
        bbox = tuple(jnp.asarray(v, dtype=jnp.result_type(v, jnp.float32)) for v in fixed_source_bbox)
        bbox_np = np.asarray([float(np.asarray(v)) for v in bbox], dtype=np.float64)
        if not np.all(np.isfinite(bbox_np)):
            raise ValueError("fixed_source_bbox values must be finite.")
        xmin, xmax, ymin, ymax = bbox_np
        if not (xmin < xmax and ymin < ymax):
            raise ValueError(
                "fixed_source_bbox must satisfy xmin < xmax and ymin < ymax."
            )
        if not np.isclose(xmax - xmin, ymax - ymin, rtol=1.0e-6, atol=1.0e-7):
            raise ValueError(
                "fixed_source_bbox must be square for pixelized source grids "
                "(xmax - xmin must equal ymax - ymin)."
            )
        return bbox

    def get_dynamic_params(self):
        """Return dynamic parameters exposed by the physical model."""
        return self.phys_model.dynamic_params

    def get_values(self, mode="flat"):
        """Return current dynamic-parameter values."""
        if mode == "flat":
            return jnp.asarray(
                [jnp.asarray(param.value) for param in self.get_dynamic_params()]
            )
        return super().get_values(mode)

    @property
    def source_model(self):
        """Return the single pixelized source configuration."""
        return self.phys_model.source_light[0]

    # ------------------------------------------------------------------
    # Source-plane bbox
    # ------------------------------------------------------------------

    def _get_bbox(self):
        """Infer square source-plane bounding box from seed-region ray-tracing.

        Returns ``(xmin, xmax, ymin, ymax, beta_x_sub, beta_y_sub,
        beta_x_seed, beta_y_seed)`` with the subpixel rays needed to build
        the interpolation stencil.
        """
        beta_x_sub, beta_y_sub, beta_x_seed, beta_y_seed = (
            self.sim_obj._get_beta_sub_and_seed()
        )
        if self._fixed_source_bbox is None:
            xmin, xmax, ymin, ymax = self.sim_obj._infer_and_fix_bbox(
                beta_x_seed, beta_y_seed
            )
        else:
            xmin, xmax, ymin, ymax = self._fixed_source_bbox
        return xmin, xmax, ymin, ymax, beta_x_sub, beta_y_sub, beta_x_seed, beta_y_seed

    def infer_source_bbox(self) -> tuple[float, float, float, float]:
        """Return the source bbox implied by the current reference model.

        Returns ``fixed_source_bbox`` when supplied, or the square bbox inferred
        from the current seed rays. To freeze MixCDF geometry pass the full
        ``result.source_grid`` as ``fixed_source_grid`` on a new fit.
        The bbox alone omits both coordinate maps.
        """
        bbox = self._unstructured_bounds() if self._unstructured else self._fixed_source_bbox
        if bbox is None:
            bbox = self._get_bbox()[:4]
        return tuple(float(np.asarray(value)) for value in bbox)

    @ck.forward
    def grid_diagnostics(self):
        """Check required rays and local storage without solving.

        For first-order priors, reg_candidate_overflow and reg_active_overflow
        flag insufficient max_reg_neighbors independently of ray capacity.
        Active counts exclude incomplete candidate sets.
        """
        if not self._unstructured:
            return None
        return self.sim_obj.grid_diagnostics(self._unstructured_bounds())

    def _unstructured_bounds(self):
        if self._fixed_source_bbox is not None:
            return self._fixed_source_bbox
        sim = self.sim_obj
        return sim.grid_builder.infer_bbox(*sim.ray_trace_seed(), padding=0, outlier_frac=0)

    def _mapping_terms(self):
        """Return proposal geometry and any invariant data normal terms."""
        if self._unstructured:
            bbox = self._unstructured_bounds()
            sim = self.sim_obj
            mapping = sim.grid_builder(bbox, sim.ray_trace_seed)
            data = sim.precompute_operator_data(*bbox, _grid=mapping)
            return bbox, data, None, None, None, None
        if self._prepared.mapping is not None:
            return self._cached_source_bbox, *self._prepared.mapping
        bbox = self._fixed_source_bbox
        if bbox is None:
            *bounds, bx, by, sx, sy = self._get_bbox()
            bbox = self.sim_obj.grid_builder.with_geometry(tuple(bounds), sx, sy)
            op_data = self.sim_obj.precompute_operator_data(
                *bbox, _betas_sub=(bx, by), _grid=getattr(bbox, "grid", None),
            )
        else:
            op_data = self.sim_obj.precompute_operator_data(*bbox)
        return bbox, op_data, None, None, None, None

    # ------------------------------------------------------------------
    # Regularization matrix
    # ------------------------------------------------------------------

    def _source_prior_data(self, bbox, scale):
        """Bind unit-strength scaled precision to this proposal's physical axes."""
        inv_scale, _ = safe_inv_scale(scale)
        weighted = self.source_model.adaptive_reg_weighting_scheme == "derivative" and self.reg_type != "zero-order"
        prior = unit_source_prior(self.source_model, bbox, scale if weighted else None)
        bands = prior.bands(
            dtype=self._reg_dtype(scale, bbox),
            inv_scale=inv_scale if weighted else None,
        )
        return RegData(scale, inv_scale, bands)

    def _source_diagonal(self, op_data, reg_data, strength, z_space):
        data = self.sim_obj.compute_full_data_diagonal(op_data, self.noise_1d)
        if z_space and reg_data.inv_scale is not None:
            data = data * reg_data.inv_scale**2
        return data + strength * reg_data.prior_diagonal(z_space=z_space)

    @ck.forward
    def source_curvature(self, *, z_space=False):
        """Return the matrix-free source curvature and its exact diagonal."""
        bbox, op_data, *_ = self._mapping_terms()
        return self._curvature_and_diagonal(bbox, op_data, z_space)

    def _curvature_and_diagonal(self, bbox, op_data, z_space):
        operator = self._source_operator(bbox, op_data, z_space)
        data = operator.data
        return operator, self._source_diagonal(
            op_data, data.regularization, data.lambda_reg, z_space,
        )

    def _source_operator(self, bbox, op_data, z_space):
        if self._unstructured:
            grid = bbox.grid
            scale = self._get_reg_scale(op_data, bbox)
            inv_scale, _ = safe_inv_scale(scale)
            derivative = (
                self.source_model.regularization_type == "first-order"
                and self.source_model.adaptive_reg_weighting_scheme == "derivative"
            )
            prior = scattered_prior(self.source_model, grid, scale if derivative else None)
            if derivative and scale is not None:
                prior = ScaledScatteredPrecision(prior, inv_scale)
            reg_data = RegData(scale, inv_scale, prior)
        else:
            scale = self._get_reg_scale(op_data, bbox)
            reg_data = self._source_prior_data(bbox, scale)
        strength = jnp.exp(self.source_model.log_lambda_reg.value)
        return self.sim_obj.build_source_curvature_operator(
            self.noise_1d, *bbox, strength, reg_data, op_data, z_space=z_space,
        )

    def _regularization_data(
        self, scale: Array | None = None,
    ) -> RegData:
        """Return the compact :class:`RegData` tuple for the matrix-free PCG path.

        Only finite-difference regularization types are supported by the
        operator backend.

        If *scale* is ``None``, uniform edge weights of 1 are used
        (fast-path in the operator matvec); ``None`` is passed through
        rather than materialising an array of ones, avoiding O(Ns)
        wasted work.

        Returns
        -------
        RegData
            Per-pixel adaptive ``scale`` array and optional ``inv_scale``.
        """
        # Pass None through — all operator/matvec paths now handle scale=None
        # with uniform-weight fast-paths, avoiding O(Ns) wasted work.
        return self.reg_builder.make_reg_data(scale=scale)

    # ------------------------------------------------------------------
    # Adaptive regularization scale map
    # ------------------------------------------------------------------

    def _project_reference(self, op_data, bbox) -> Array:
        return project_adapt_image(
            self.sim_obj, self._adapt_brightness, bbox, op_data.weights, op_data.indices,
        )

    def _get_reg_scale(self, op_data=None, bbox=None) -> Array | None:
        """Compute the scale from fixed brightness or this proposal's stencil."""
        projected_brightness = None if self._unstructured else self._prepared.projected_brightness
        if self._adapt_brightness is not None and projected_brightness is None:
            if op_data is None:
                bbox, op_data, _, _, _, _ = self._mapping_terms()
            projected_brightness = self._project_reference(op_data, bbox)
        return adaptive_reg_scale(
            projected_brightness,
            self.source_model.adaptive_reg_rho,
            envelope=self.source_model.adaptive_reg_envelope,
        )

    # ------------------------------------------------------------------
    # Source solve via configured iterative solver
    # ------------------------------------------------------------------

    @staticmethod
    def _equilibrated_cholesky(
        matrix: Array,
    ) -> tuple[Array, Array]:
        """Return a finite Cholesky factor and its stabilized SPD matrix.

        Highly redundant MGE columns can make a mathematically positive lens
        Gram block appear slightly indefinite in float32.  The physical joint
        operator is left untouched; only its small dense preconditioner block
        is diagonally equilibrated and floored at the precision-resolvable
        relative eigenvalue scale.
        """
        matrix = 0.5 * (matrix + matrix.T)
        dtype = matrix.dtype
        eps = jnp.finfo(dtype).eps
        diagonal = jnp.maximum(jnp.diag(matrix), eps)
        diagonal_scale = jnp.sqrt(diagonal)
        equilibrated = matrix / (
            diagonal_scale[:, None] * diagonal_scale[None, :]
        )
        equilibrated = 0.5 * (equilibrated + equilibrated.T)
        minimum_eigenvalue = jnp.min(jnp.linalg.eigvalsh(equilibrated))
        eigenvalue_floor = jnp.asarray(10.0 * eps, dtype=dtype)
        jitter = jnp.maximum(
            eigenvalue_floor,
            eigenvalue_floor - minimum_eigenvalue,
        )
        stabilized_equilibrated = equilibrated + jitter * jnp.eye(
            matrix.shape[0], dtype=dtype,
        )
        equilibrated_chol = jnp.linalg.cholesky(stabilized_equilibrated)
        chol = diagonal_scale[:, None] * equilibrated_chol
        stabilized = matrix + jitter * jnp.diag(diagonal)
        return chol, stabilized

    @staticmethod
    def _wrap_block_preconditioner(block_chols, block_masks):
        """Pre-invert uniform stacked Cholesky blocks for fast GEMV application."""
        if isinstance(block_chols, (list, tuple)):
            return (block_chols, block_masks)
        eye = jnp.eye(block_chols.shape[-1], dtype=block_chols.dtype)
        block_linvs = jax.vmap(
            lambda L: jsl.solve_triangular(L, eye, lower=True)
        )(block_chols)
        return FastBlockDiagPreconditioner(block_chols, block_linvs, block_masks)

    def _build_lens_curvature_block(
        self, source_data: SourceCurvatureData, lens_matrix: Array,
    ) -> Array:
        """Build the regularized dense lens-light curvature block."""
        noise_var = source_data.noise_variance
        lens_block = lens_matrix.T @ (lens_matrix / noise_var[:, None])
        return lens_block + self.lens_light_regularization * jnp.eye(
            self.n_lens_light, dtype=lens_matrix.dtype,
        )

    def _build_block_schur_preconditioner(
        self,
        source_preconditioner,
        source_data: SourceCurvatureData,
        lens_matrix: Array,
        cross: Array | None = None,
        lens_block: Array | None = None,
    ) -> tuple[BlockSchurPreconditioner, Array]:
        """Build a 1-solve SPD Block-Schur preconditioner and undamped cross block."""
        if cross is None:
            noise_var = source_data.noise_variance

            def cross_column(_, lens_column):
                column = self.sim_obj.apply_source_data_adjoint(
                    lens_column / noise_var, source_data,
                )
                return None, column

            _, cross_columns = jax.lax.scan(
                cross_column, None, lens_matrix.T,
            )
            cross = cross_columns.T
            inv_scale = source_data.regularization.inv_scale
            # Scattered PCG solves for physical brightness even with luminosity weighting.
            if inv_scale is not None and not self._unstructured:
                cross = inv_scale[:, None].astype(cross.dtype) * cross
        if lens_block is None:
            lens_block = self._build_lens_curvature_block(
                source_data, lens_matrix,
            )
        inverse_cross = jax.vmap(
            lambda column: apply_preconditioner(source_preconditioner, column),
            in_axes=1, out_axes=1,
        )(cross)
        cross_curvature = cross.T @ inverse_cross

        # A source curvature approximation can be weaker than the exact cross
        # block, making the approximate Schur complement indefinite even though
        # the true joint curvature is SPD. Spectrally damp only the
        # preconditioner cross block when this happens; the joint operator and
        # physical regularization are unchanged.
        lens_chol, stabilized_lens_block = self._equilibrated_cholesky(
            lens_block
        )
        whitened = jax.scipy.linalg.solve_triangular(
            lens_chol, cross_curvature, lower=True,
        )
        whitened = jax.scipy.linalg.solve_triangular(
            lens_chol, whitened.T, lower=True,
        ).T
        max_coupling = jnp.max(jnp.linalg.eigvalsh(
            0.5 * (whitened + whitened.T)
        ))
        margin = jnp.asarray(1.0e-3, dtype=lens_matrix.dtype)
        cross_scale = jnp.minimum(
            1.0,
            jnp.sqrt((1.0 - margin) / jnp.maximum(max_coupling, margin)),
        )
        schur = stabilized_lens_block - (cross_scale ** 2) * cross_curvature
        schur = 0.5 * (schur + schur.T)
        schur_chol, _ = self._equilibrated_cholesky(schur)
        if type(source_preconditioner) is tuple:
            source_chols, source_masks = source_preconditioner
        else:
            source_chols, source_masks = source_preconditioner, None
        return BlockSchurPreconditioner(
            source_chols,
            source_masks,
            cross_scale * cross,
            schur_chol,
            inv_cross=cross_scale * inverse_cross,
            schur_linv=prepare_schur_factor_inverse(schur_chol),
        ), cross

    @staticmethod
    def _logdet_block_schur(preconditioner: BlockSchurPreconditioner) -> Array:
        source_chols = (
            preconditioner.source_chols.block_chols
            if isinstance(preconditioner.source_chols, FastBlockDiagPreconditioner)
            else preconditioner.source_chols
        )
        return (
            PixelizedLensOperator.logdet_block_diag(source_chols)
            + 2.0 * jnp.sum(jnp.log(jnp.diag(preconditioner.schur_chol)))
        )

    def _logdet_lens_schur(
        self, source_operator, source_preconditioner, cross, lens_matrix, op_data, bbox,
    ) -> tuple[Array, Array]:
        """Compute the joint determinant correction from the physical coupling in solver coordinates."""
        options = {}
        if self._unstructured:
            options = dict(
                check_true_residual=True, backward_rtol=self.pcg_rtol,
                backward_max_iter=self.pcg_backward_max_iter,
            )

        def solve_column(rhs):
            return pcg_solve_with_implicit_grad(
                source_operator, rhs, source_preconditioner,
                max_iter=2 * self.pcg_max_iter,
                rtol=self.pcg_rtol if self._unstructured else min(self.pcg_rtol, 1e-6),
                **options,
            )

        response, info = jax.vmap(solve_column, in_axes=1, out_axes=(1, 0))(cross)
        data = source_operator.data
        inv_scale = None if self._unstructured else data.regularization.inv_scale
        response_phys = (
            response
            if inv_scale is None
            else inv_scale[:, None].astype(response.dtype) * response
        )
        source_image = jax.vmap(
            lambda pixels: self.sim_obj.forward_model(pixels, *bbox, op_data=op_data),
            in_axes=1, out_axes=1,
        )(response_phys)
        residual = (lens_matrix - source_image) / self.noise_1d[:, None]
        solved = jnp.all(info.converged & ~info.failed) & jnp.all(jnp.isfinite(response))
        if self._unstructured:
            # For AX = B, accumulate D - B.T X as the residual Gram plus
            # both physical prior energies. Only the lens block is dense.
            prior_response = jax.vmap(
                data.regularization.prior_matvec, in_axes=1, out_axes=1,
            )(response)
            schur = residual.T @ residual + data.lambda_reg * (response.T @ prior_response)
            schur += self.lens_light_regularization * jnp.eye(
                self.n_lens_light, dtype=residual.dtype,
            )
            chol = jnp.linalg.cholesky(schur)
            return 2 * jnp.log(jnp.diag(chol)).sum(), solved

        if data.regularization.scaled_bands is None:
            rows = self.reg_builder.apply_factor_free(response, RegData())
        else:
            prior = unit_source_prior(self.source_model, bbox, data.regularization.scale)
            rows = jax.vmap(prior.apply_factor_free, in_axes=1, out_axes=1)(response_phys)
        source_factor = jnp.sqrt(data.lambda_reg) * rows
        lens_strength = jnp.asarray(self.lens_light_regularization, dtype=residual.dtype)
        lens_factor = jnp.sqrt(lens_strength) * jnp.eye(self.n_lens_light, dtype=residual.dtype)

        # With A X = B, this augmented residual has Gram D - B.T @ X.
        # QR avoids explicitly subtracting nearly equal curvature blocks.
        factor = jnp.concatenate((residual, source_factor, lens_factor), axis=0)
        _, triangular = jnp.linalg.qr(factor, mode="reduced")
        logdet = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(triangular))))
        return logdet, solved

    def _solve_source(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        lambda_reg: Array,
        reg_data: RegData,
        preconditioner,
        op_data=None,  # precomputed LensOperatorData
        source_rhs=None,
        lens_matrix=None,
        source_operator=None,
        *,
        return_z: bool = False,
    ) -> (
        tuple[Array, PCGInfo | PNPGInfo | SchurAPGInfo]
        | tuple[Array, PCGInfo | PNPGInfo | SchurAPGInfo, Array]
    ):
        """Solve for joint MAP linear parameters in ``z = D s`` coordinates.

        ``preconditioner`` may be a :class:`GMGPreconditioner`,
        :class:`FastBlockDiagPreconditioner`, :class:`BlockSchurPreconditioner`,
        a legacy block-diagonal ``(block_chols, block_masks)`` tuple, or a
        dense Cholesky factor. PCG uses it directly; PNPG uses its diagonal for
        equilibration and its PCG warm-start; Schur-APG uses it for masked
        Block-Schur PCG and equilibration. Explicit Block evidence reuses its
        block-Cholesky determinant.

        Returns ``(linear_params, solver_info)`` by default, or
        ``(linear_params, solver_info, z_source)`` when ``return_z=True``.
        For constrained solvers, all returned linear parameters are projected to
        be non-negative.
        """
        inv_scale = reg_data.inv_scale
        if inv_scale is None and reg_data.scale is not None:
            inv_scale, _ = safe_inv_scale(reg_data.scale)
            reg_data = reg_data._replace(inv_scale=inv_scale)

        if self.has_lens_light:
            operator, b, _ = self.sim_obj.build_joint_system(
                self.noise_1d,
                self.data_1d,
                xmin,
                xmax,
                ymin,
                ymax,
                lambda_reg,
                reg_data,
                self.lens_light_regularization,
                op_data=op_data,
                image_adjoint=self._prepared.image_adjoint,
                source_rhs=source_rhs,
                lens_matrix=lens_matrix,
                z_space=True,
            )
        else:
            operator = (
                source_operator
                if source_operator is not None
                else self.sim_obj.build_source_curvature_operator(
                    self.noise_1d,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    lambda_reg,
                    reg_data,
                    op_data=op_data,
                    z_space=True,
                )
            )
            b = source_rhs
            if b is None:
                b = self.sim_obj.build_rhs(
                    self.data_1d,
                    self.noise_1d,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    op_data=op_data,
                    image_adjoint=self._prepared.image_adjoint,
                )
            if inv_scale is not None:
                b = inv_scale.astype(b.dtype) * b

        n_source = self.sim_obj.n_source_pixels
        initial_z = self._initial_linear
        if initial_z is not None and reg_data.scale is not None:
            safe_scale = jnp.where(
                jnp.isfinite(reg_data.scale) & (reg_data.scale > 0),
                reg_data.scale,
                jnp.ones_like(reg_data.scale),
            ).astype(initial_z.dtype)
            z_init_source = safe_scale * initial_z[:n_source]
            if initial_z.shape[0] > n_source:
                initial_z = jnp.concatenate(
                    [z_init_source, initial_z[n_source:]], axis=0,
                )
            else:
                initial_z = z_init_source

        if self.solver_type == "pnpg":
            linear_z, solver_info = self._solve_pnpg(operator, b, preconditioner, initial_z)
        elif self.solver_type == "schur_apg":
            linear_z, solver_info = schur_apg_nnls_solve_with_implicit_grad(
                operator,
                b,
                preconditioner,
                x0=initial_z,
                max_iter=self.schur_apg_max_iter,
                rtol=self.schur_apg_rtol,
                polish=self.schur_apg_polish,
                diag_gap_tol=self.schur_apg_diag_gap_tol,
                comp_rel_tol=self.schur_apg_comp_rel_tol,
                backward_pcg_max_iter=2 * self.pcg_max_iter,
                backward_pcg_rtol=min(self.pcg_rtol, 1e-7),
            )
        else:
            linear_z, solver_info = pcg_solve_with_implicit_grad(
                operator,
                b,
                preconditioner,
                x0=initial_z,
                max_iter=self.pcg_max_iter,
                rtol=self.pcg_rtol,
                backward_max_iter=2 * self.pcg_max_iter,
                backward_rtol=min(self.pcg_rtol, 1e-7),
            )

        z_source = linear_z[:n_source]
        if inv_scale is not None:
            source_pixels = inv_scale.astype(z_source.dtype) * z_source
        else:
            source_pixels = z_source
        if self.has_lens_light:
            linear_params = jnp.concatenate(
                [source_pixels, linear_z[n_source:]], axis=0,
            )
        else:
            linear_params = source_pixels
        if return_z:
            return linear_params, solver_info, z_source
        return linear_params, solver_info

    # ------------------------------------------------------------------
    # Log evidence
    # ------------------------------------------------------------------

    def _reg_dtype(self, scale=None, bbox=None):
        """Floating dtype for regularization blocks matching solver inputs."""
        return jnp.result_type(
            jnp.float32,
            self.image_data,
            self.noise_1d,
            self.sim_obj.psf_kernel,
            *((scale,) if scale is not None else ()),
            *(bbox if bbox is not None else ()),
        )

    def _build_regularization(self, scale, bbox=None):
        reg_data = self._regularization_data(scale=scale)
        reg_blocks = (
            self.reg_builder.block_matrices(
                scale=scale, block_size=self.block_size, dtype=self._reg_dtype(scale, bbox=bbox),
            )
            if self._needs_blocks
            else None
        )
        return reg_data, reg_blocks

    @property
    def second_order_slq_factorization(self):
        """Report the selected prior algorithm for second-order SLQ."""
        if not self._bind_prior:
            return "cyclic_reduction_qr_fallback"

        # Trace the same precision bands as the solver. Geometry and luminosity
        # projection can promote float32 observations when x64 is enabled.
        def diagonal(theta):
            with ck.ActiveContext(self):
                if theta.size:
                    self.fill_params(theta)
                bbox, op_data, *_ = self._mapping_terms()
                scale = self._get_reg_scale(op_data, bbox)
                return self._source_prior_data(bbox, scale).scaled_bands.diagonal

        theta = jnp.zeros(len(self.get_dynamic_params()))
        return second_order_slq_method(jax.eval_shape(diagonal, theta).dtype)

    def _source_slq_terms(self, operator, op_data, bbox, d_lfull, diagonal=None):
        data = operator.data
        reg = data.regularization
        if self._use_zero_slq:
            # The existing diagonal GK and bounded-support routines accept
            # physical amplitude scales. Include each cell's area in d².
            physical = RegData(scale=jnp.sqrt(reg.prior_diagonal()))
            ratio = self._slq_logdet(
                operator, op_data, bbox, physical, data.lambda_reg, d_lfull,
                log_lambda=self.source_model.log_lambda_reg.value,
            )
            prior = jnp.sum(jnp.log(data.lambda_reg * reg.prior_diagonal(z_space=True)))
            return SourceLogdets(prior, prior + ratio, ratio)

        if diagonal is None and self.reg_type == "second-order" and (
            second_order_slq_method(reg.scaled_bands.diagonal.dtype) == "paired_slq"
        ):
            diagonal = self._source_diagonal(op_data, reg, data.lambda_reg, True)
        return source_slq(
            operator, diagonal, self.sim_obj, stride=self.slq_probing_stride,
            steps=self.slq_lanczos_steps, seed=self.slq_seed,
        )

    def _regularization_logdet(self, scale, blocks, bbox=None):
        if self.reg_type == "zero-order":
            return self.reg_builder.logdet_free(
                scale=scale, block_size=self.block_size, dtype=self._reg_dtype(scale, bbox=bbox),
            )
        return FiniteDifferenceRegularization.logdet_blocks(blocks)

    def _uniform_reg_matvec(self, z: Array, reg_data: RegData) -> Array:
        """Apply the unit-strength precision in scaled coordinates."""
        if reg_data.scaled_bands is not None:
            return reg_data.prior_matvec(z, z_space=True)
        if self.reg_type == "zero-order":
            return z
        n = self.sim_obj.source_n
        return reg_matvec_2d(
            z.reshape(n, n), self.reg_type, None,
        ).ravel()

    def _reg_matvec(self, source: Array, reg_data: RegData) -> Array:
        """Apply the unit-strength precision in physical coordinates."""
        scale = reg_data.scale
        if reg_data.scaled_bands is not None:
            return reg_data.prior_matvec(source)
        if self.reg_type == "zero-order":
            if scale is None:
                return source
            d = scale.astype(source.dtype)
            return (d * d) * source
        n = self.sim_obj.source_n
        scale_2d = None if scale is None else scale.reshape(n, n)
        return reg_matvec_2d(
            source.reshape(n, n), self.reg_type, scale_2d,
        ).ravel()

    def _build_source_preconditioner(
        self,
        bbox,
        lambda_reg: Array,
        reg_data: RegData,
        op_data,
        d_lfull: Array | None,
        d_diag: Array | None,
        data_blocks,
        reg_blocks,
    ):
        """Build the ``z``-space source preconditioner and optional block Cholesky factors."""
        inv_scale = reg_data.inv_scale
        if inv_scale is None and reg_data.scale is not None:
            inv_scale, _ = safe_inv_scale(reg_data.scale)
        block_chols = block_masks = None
        if self._needs_blocks:
            block_chols, block_masks = self.sim_obj.build_block_diag_preconditioner(
                self.noise_1d,
                *bbox,
                lambda_reg,
                self.reg_builder,
                block_size=self.block_size,
                scale=None,
                noise_weights=self._prepared.noise_weights,
                data_blocks=data_blocks,
                reg_blocks=reg_blocks,
                inv_node_scale=inv_scale,
            )
        if self._use_jacobi:
            diagonal = self._source_diagonal(op_data, reg_data, lambda_reg, True)
            return JacobiPreconditioner(diagonal), block_chols, block_masks
        if self._use_gmg:
            n_grid = self.sim_obj.source_n
            if d_diag is None:
                d_diag = self.sim_obj.compute_data_diagonal(
                    op_data, self._prepared.noise_weights,
                )
            if inv_scale is not None:
                w2 = inv_scale * inv_scale
                d_lfull_z = w2.astype(d_lfull.dtype) * d_lfull
                d_diag_z = w2.astype(d_diag.dtype) * d_diag
            else:
                d_lfull_z = d_lfull
                d_diag_z = d_diag
            source_preconditioner = build_gmg_preconditioner(
                self._gmg_hierarchy,
                d_lfull_z.reshape(n_grid, n_grid),
                lambda_reg,
                None,
                diag_data_2d=d_diag_z.reshape(n_grid, n_grid),
                scaled_bands=reg_data.scaled_bands,
            )
        else:
            source_preconditioner = self._wrap_block_preconditioner(
                block_chols, block_masks,
            )
        return source_preconditioner, block_chols, block_masks

    def _solve_pnpg(self, operator, b, preconditioner, initial_z=None):
        warm_start = initial_z
        if warm_start is None:
            warm_start, warm_info = pcg_solve(
                operator,
                b,
                preconditioner,
                max_iter=self.pcg_max_iter,
                rtol=self.pcg_rtol,
            )
            warm_start = jnp.where(
                warm_info.converged & jnp.all(jnp.isfinite(warm_start)),
                warm_start,
                jnp.zeros_like(warm_start),
            )
        backward_budget = 2 * self.pcg_max_iter
        if self._unstructured and self.pcg_backward_max_iter is not None:
            backward_budget = self.pcg_backward_max_iter
        return pnpg_nnls_solve_with_implicit_grad(
            operator,
            b,
            preconditioner,
            x0=warm_start,
            report_gradient_valid=self._unstructured,
            max_iter=self.pnpg_max_iter,
            rtol=self.pnpg_rtol,
            power_iter=self.pnpg_power_iter,
            comp_rel_tol=self.pnpg_comp_rel_tol,
            backward_pcg_max_iter=backward_budget,
            backward_pcg_rtol=min(self.pcg_rtol, 1e-7),
        )

    def _unstructured_system(self, bbox, data):
        """Build the physical operator and one numerical PCG preconditioner."""
        if self.preconditioner_type == "jacobi":
            operator, diagonal = self._curvature_and_diagonal(bbox, data, False)
            return operator, diagonal, JacobiPreconditioner(diagonal)

        operator = self._source_operator(bbox, data, False)
        size = self.block_size
        groups = spatial_blocks(bbox.grid.nodes, size)
        n = len(bbox.grid.nodes)
        rank = jnp.zeros(n, jnp.int32).at[groups.ravel()[:n]].set(
            jnp.arange(n, dtype=jnp.int32)
        )
        blocks = self.sim_obj.compute_full_data_diagonal(
            data, self.noise_1d, rank=rank, block_size=size,
        )
        reg = operator.data.regularization
        prior = reg.scaled_bands
        # PCG uses physical brightness. Derivative rows already include
        # luminosity, while node weighting scales both block axes.
        derivative = isinstance(prior, ScaledScatteredPrecision)
        if derivative:
            prior = prior.physical
        reg_blocks = prior_blocks(prior, rank, size)
        idx = jnp.arange(size)
        reg_diag = prior.diagonal.at[groups].get(mode="fill", fill_value=0)
        reg_blocks = reg_blocks.at[:, idx, idx].set(reg_diag)
        if reg.scale is not None and not derivative:
            factors = reg.scale.at[groups].get(mode="fill", fill_value=1)
            reg_blocks *= factors[:, :, None] * factors[:, None, :]
        blocks += operator.data.lambda_reg * reg_blocks
        diag = blocks[:, idx, idx]
        diagonal = diag.ravel()[rank]
        blocks = blocks.at[:, idx, idx].set(jnp.where(groups < n, diag, 1))
        # Stabilize only the numerical factor for nearly dependent columns.
        shift = 8 * jnp.finfo(blocks.dtype).eps * diag.max(axis=1)
        blocks = blocks.at[:, idx, idx].add(shift[:, None])
        preconditioner = self._wrap_block_preconditioner(jnp.linalg.cholesky(blocks), groups)
        return operator, diagonal, preconditioner

    def _evaluate_unstructured(self, compute_evidence, include_position, return_details):
        sim = self.sim_obj
        bbox, data, *_ = self._mapping_terms()
        operator, diagonal, preconditioner = self._unstructured_system(bbox, data)
        rhs = sim.build_rhs(self.data_1d, self.noise_1d, *bbox, op_data=data)
        # Unsupported required rays have NaN weights even when the transpose
        # drops their sentinel indices. Prior overflow invalidates the
        # diagonal even with supplied areas. Reject both for a zero RHS.
        scale = operator.data.regularization.scale
        _, scale_valid = safe_inv_scale(scale)
        rho_param = self.source_model.adaptive_reg_rho
        rho = jnp.asarray(getattr(rho_param, "value", rho_param))
        valid = (
            scale_valid & jnp.isfinite(rho) & (rho >= 0)
            & bbox.grid.valid & jnp.all(jnp.isfinite(data.weights))
            & jnp.all(jnp.isfinite(diagonal))
            & jnp.isfinite(operator.data.lambda_reg) & (operator.data.lambda_reg > 0)
        )
        system, numerical = operator, preconditioner
        if self.has_lens_light:
            system, rhs, lens_matrix = sim.build_joint_system(
                self.noise_1d, self.data_1d, *bbox, operator.data.lambda_reg,
                operator.data.regularization, self.lens_light_regularization,
                op_data=data, source_rhs=rhs, z_space=False,
            )
            numerical, cross = self._build_block_schur_preconditioner(
                preconditioner, operator.data, lens_matrix,
            )
        rhs = jnp.where(valid, rhs, jnp.nan)
        if self.solver_type == "pnpg":
            solution, info = self._solve_pnpg(system, rhs, numerical)
        else:
            solution, info = pcg_solve_with_implicit_grad(
                system, rhs, numerical,
                max_iter=self.pcg_max_iter, rtol=self.pcg_rtol,
                backward_max_iter=self.pcg_backward_max_iter,
                backward_rtol=self.pcg_rtol, check_true_residual=True,
            )
        solution = jnp.where(info.converged, solution, 0)
        source = solution[:sim.n_source_pixels]
        model_source = sim.forward_model(source, *bbox, op_data=data)
        lens = model_lens = None
        model = model_source
        if self.has_lens_light:
            lens = solution[sim.n_source_pixels:]
            model_lens = lens_matrix @ lens
            model = model_source + model_lens
        model = jnp.where(info.converged, model, 0)
        image = jnp.zeros(self.image_data.size, dtype=model.dtype)
        image = image.at[sim.flat_indices].set(model).reshape(self.image_data.shape)
        score = terms = energy = evidence_valid = schur_solved = None
        if compute_evidence:
            terms = scattered_slq(operator, diagonal, self._slq_probes, self.slq_lanczos_steps)
            energy = operator.data.lambda_reg * jnp.dot(
                source, operator.data.regularization.prior_matvec(source)
            )
            total_energy = energy
            if lens is not None and self.evidence_mode == "joint":
                correction, schur_solved = self._logdet_lens_schur(
                    operator, preconditioner, cross, lens_matrix, data, bbox,
                )
                lens_prior = self.n_lens_light * jnp.log(self.lens_light_regularization)
                terms = SourceLogdets(
                    terms.prior + lens_prior, terms.curvature + correction,
                    terms.ratio + correction - lens_prior,
                )
                total_energy += self.lens_light_regularization * jnp.dot(lens, lens)
            chi2 = jnp.sum(((self.data_1d - model) / self.noise_1d) ** 2)
            score = -0.5 * (
                chi2 + total_energy + terms.ratio + self.logdet_C
                + self.data_1d.size * jnp.log(2 * jnp.pi)
            )
            if include_position and self._has_pos_penalty:
                score += self._position_likelihood_penalty_jax()
            evidence_valid = info.converged & jnp.isfinite(score)
            if schur_solved is not None:
                evidence_valid &= schur_solved
            score = penalize_invalid_evidence(score, evidence_valid, jnp.full_like(score, -1e10))
        result = InversionResult(
            score, image, source, lens, result_bounds(bbox, self.source_model), info,
        )
        if not return_details:
            return result
        return result, _EvaluationDetails(
            None, None, operator.data.lambda_reg, model_source, model_lens, scale,
            evidence_valid, schur_solved, bbox, source_logdets=terms, source_energy=energy,
        )

    def _evaluate(
        self, *, compute_evidence: bool, include_position: bool = False,
        return_details: bool = False, evidence_floor: Array | float | None = None,
    ) -> InversionResult | tuple[InversionResult, _EvaluationDetails]:
        """Prepare, solve and reconstruct once; optionally compute evidence."""
        if self._unstructured:
            return self._evaluate_unstructured(compute_evidence, include_position, return_details)
        log_lambda = jnp.asarray(self.source_model.log_lambda_reg.value)
        lambda_reg = jnp.exp(log_lambda)
        bbox, op_data, source_rhs, data_blocks, d_lfull, d_diag = self._mapping_terms()

        logdet_h = None
        scale = self._get_reg_scale(op_data, bbox)
        inv_scale, scale_valid = safe_inv_scale(scale)
        if self._bind_prior:
            reg_data = self._source_prior_data(bbox, scale)
            reg_blocks = None
            if self._needs_blocks:
                reg_blocks, _ = reg_data.scaled_bands.principal_blocks(
                    self.sim_obj.source_n, self.block_size,
                )
        elif self._prepared.regularization is not None:
            _, reg_blocks, logdet_h = self._prepared.regularization
            reg_data = RegData(scale, inv_scale)
        else:
            _, reg_blocks = self._build_regularization(None, bbox=bbox)
            reg_data = RegData(scale, inv_scale)

        if (self._needs_lumped_diag or evidence_floor is not None) and d_lfull is None:
            weights = self._prepared.lumped_noise_weights
            if weights is None:
                weights = self.sim_obj.prepare_lumped_weights(self.noise_1d)
            d_lfull = self.sim_obj.compute_lumped_data_diagonal(op_data, weights)

        n_source = self.sim_obj.n_source_pixels
        block_chols = block_masks = None
        lens_matrix = None
        source_operator = None
        lens_block = None
        certified_low = None

        if compute_evidence and evidence_floor is not None:
            # Block assembly traces native rays using the current lens. Pass
            # those blocks explicitly through the floor's custom vmap/VJP
            # so its solve branch never closes over a batched mass parameter.
            if self._needs_blocks and data_blocks is None:
                data_blocks = self.sim_obj.build_data_blocks(
                    self.noise_1d, *bbox, self.block_size, self._prepared.noise_weights,
                )

            def _build_precond(b_box, lam, r_data, op_d, d_lf, p_aux):
                d_dg, d_blks, r_blks = p_aux
                return self._build_source_preconditioner(
                    b_box, lam, r_data, op_d, d_lf, d_dg, d_blks, r_blks,
                )[0]

            def _build_src_op(b_box, lam, r_data, op_d):
                return self.sim_obj.build_source_curvature_operator(
                    self.noise_1d, *b_box, lam, r_data, op_data=op_d, z_space=True,
                )

            def _run_solve(b_box, lam, r_data, precond, op_d, s_rhs, src_op):
                return self._solve_source(
                    *b_box,
                    lam,
                    r_data,
                    precond,
                    op_data=op_d,
                    source_rhs=s_rhs,
                    lens_matrix=None,
                    source_operator=src_op,
                    return_z=True,
                )

            (
                linear_params,
                model_source,
                fit_score,
                solver_info,
                certified_low,
            ) = solve_and_certify_evidence_floor(
                source_n=self.sim_obj.source_n,
                n_source=n_source,
                data_1d=self.data_1d,
                noise_1d=self.noise_1d,
                logdet_C=self.logdet_C,
                bbox=bbox,
                lambda_reg=lambda_reg,
                reg_data=reg_data,
                op_data=op_data,
                source_rhs=source_rhs,
                d_lfull=d_lfull,
                evidence_floor=evidence_floor,
                precond_aux=(d_diag, data_blocks, reg_blocks),
                build_preconditioner=_build_precond,
                build_source_operator=_build_src_op,
                solve_source=_run_solve,
                forward_model=lambda s, b_box, op_d: self.sim_obj.forward_model(
                    s, *b_box, op_data=op_d,
                ),
                reg_matvec=self._uniform_reg_matvec,
                apply_source_data_adjoint=self.sim_obj.apply_source_data_adjoint,
                geometry=self.source_model.regularization_geometry,
                weighting=self.source_model.adaptive_reg_weighting_scheme,
            )
            source = linear_params[:n_source]
            lens = None
            model_lens = None
            model = model_source
        else:
            source_preconditioner, block_chols, block_masks = (
                self._build_source_preconditioner(
                    bbox,
                    lambda_reg,
                    reg_data,
                    op_data,
                    d_lfull,
                    d_diag,
                    data_blocks,
                    reg_blocks,
                )
            )
            if self.has_lens_light or (compute_evidence and self.evidence_logdet == "slq"):
                source_operator = self.sim_obj.build_source_curvature_operator(
                    self.noise_1d,
                    *bbox,
                    lambda_reg,
                    reg_data,
                    op_data=op_data,
                    z_space=True,
                )
            if self.has_lens_light:
                lens_matrix = self.sim_obj.build_lens_light_matrix()
                lens_block = self._build_lens_curvature_block(
                    source_operator.data, lens_matrix,
                )
                preconditioner, cross = self._build_block_schur_preconditioner(
                    source_preconditioner,
                    source_operator.data,
                    lens_matrix,
                    None,
                    lens_block,
                )
            else:
                preconditioner = source_preconditioner

            solved = self._solve_source(
                *bbox,
                lambda_reg,
                reg_data,
                preconditioner,
                op_data=op_data,
                source_rhs=source_rhs,
                lens_matrix=lens_matrix,
                source_operator=source_operator,
                return_z=True,
            )
            if len(solved) == 3:
                linear_params, solver_info, z_source = solved
            else:
                linear_params, solver_info = solved
                safe_s = jnp.where(scale_valid, scale, 1.0) if scale is not None else None
                z_source = (
                    linear_params[:n_source]
                    if safe_s is None
                    else safe_s.astype(linear_params.dtype) * linear_params[:n_source]
                )
            source = linear_params[:n_source]
            lens = linear_params[n_source:] if self.has_lens_light else None
            model_source = self.sim_obj.forward_model(source, *bbox, op_data=op_data)
            model_lens = lens_matrix @ lens if lens is not None else None
            model = model_source + model_lens if model_lens is not None else model_source

        # The envelope guards its arithmetic by mapping negative or NaN rho
        # to zero. Reject the proposal even when that fallback solve succeeds.
        rho_param = self.source_model.adaptive_reg_rho
        rho = jnp.asarray(getattr(rho_param, "value", rho_param))
        prior_valid = (
            source_grid_valid(bbox) & scale_valid & jnp.isfinite(rho) & (rho >= 0)
            & jnp.isfinite(lambda_reg) & (lambda_reg > 0)
        )
        primary_converged = solver_info.converged & prior_valid
        if hasattr(solver_info, "_replace"):
            solver_info = solver_info._replace(
                converged=primary_converged,
                failed=solver_info.failed | ~prior_valid,
            )
        source_logdets = source_energy = None
        log_evidence = evidence_valid = schur_solved = overlap_overflow = None
        if compute_evidence:
            if evidence_floor is None:
                e_d = 0.5 * jnp.sum(((self.data_1d - model) / self.noise_1d) ** 2)
                e_s = 0.5 * jnp.dot(z_source, self._uniform_reg_matvec(z_source, reg_data))
                fit_score = -e_d - lambda_reg * e_s
                if return_details:
                    source_energy = 2 * lambda_reg * e_s
            position_penalty = (
                self._position_likelihood_penalty_jax()
                if include_position and self._has_pos_penalty
                else None
            )

            if evidence_floor is not None:
                log_evidence, evidence_valid = score_with_evidence_floor(
                    certified_low=certified_low & prior_valid,
                    solver_converged=primary_converged,
                    fit_score=fit_score,
                    position_penalty=position_penalty,
                    n_data=self.data_1d.size,
                    logdet_C=self.logdet_C,
                    op_data=op_data,
                    bbox=bbox,
                    reg_data=reg_data,
                    lambda_reg=lambda_reg,
                    d_lfull=d_lfull,
                    log_lambda=log_lambda,
                    build_source_operator=_build_src_op,
                    slq_logdet=self._slq_logdet,
                    get_prior_state=self._get_slq_prior_state,
                    source_slq_terms=self._source_slq_terms,
                )
            else:
                log_evidence = fit_score
                joint_score = lens is not None and self.evidence_mode == "joint"
                if self.evidence_logdet == "block":
                    if joint_score:
                        if not self._use_gmg:
                            logdet_p = self._logdet_block_schur(preconditioner)
                        else:
                            blk_schur, _ = self._build_block_schur_preconditioner(
                                self._wrap_block_preconditioner(block_chols, block_masks),
                                source_operator.data,
                                lens_matrix,
                                cross,
                                lens_block,
                            )
                            logdet_p = self._logdet_block_schur(blk_schur)
                    else:
                        logdet_p = self.sim_obj.logdet_block_diag(block_chols)
                    if self._bind_prior and self.reg_type == "zero-order":
                        logdet_h = jnp.sum(jnp.log(reg_data.scaled_bands.diagonal))
                    elif logdet_h is None:
                        logdet_h = self._regularization_logdet(None, reg_blocks, bbox=bbox)
                    if return_details:
                        prior_ld = n_source * log_lambda + logdet_h
                        if joint_score:
                            prior_ld += self.n_lens_light * jnp.log(self.lens_light_regularization)
                        source_logdets = SourceLogdets(prior_ld, logdet_p, logdet_p - prior_ld)
                    log_evidence = (
                        log_evidence - 0.5 * logdet_p
                        + 0.5 * n_source * log_lambda + 0.5 * logdet_h
                    )
                elif self.evidence_logdet == "overlap":
                    ratio, overlap_overflow = self._overlap_logdet(
                        op_data, bbox, reg_data, lambda_reg, return_status=True,
                    )
                    log_evidence = log_evidence - 0.5 * ratio
                elif reg_data.scaled_bands is not None:
                    source_logdets = self._source_slq_terms(
                        source_operator, op_data, bbox, d_lfull,
                        source_preconditioner.diagonal if self._use_jacobi else None,
                    )
                    log_evidence = log_evidence - 0.5 * source_logdets.ratio
                else:
                    prior_dtype = jnp.result_type(d_lfull, lambda_reg, bbox[0])
                    ratio = self._slq_logdet(
                        source_operator, op_data, bbox, reg_data, lambda_reg, d_lfull,
                        prior_diagonal=self._get_slq_prior_state(prior_dtype),
                        log_lambda=log_lambda,
                    )
                    log_evidence = log_evidence - 0.5 * ratio
                # In joint mode block already includes the preconditioner Schur
                # term. SLQ and overlap need the undamped physical correction.
                if joint_score and self.evidence_logdet != "block":
                    schur_logdet, schur_solved = self._logdet_lens_schur(
                        source_operator, source_preconditioner, cross, lens_matrix, op_data, bbox,
                    )
                    log_evidence = log_evidence - 0.5 * schur_logdet
                    if source_logdets is not None:
                        lens_prior = self.n_lens_light * jnp.log(self.lens_light_regularization)
                        source_logdets = SourceLogdets(
                            source_logdets.prior + lens_prior,
                            source_logdets.curvature + schur_logdet,
                            source_logdets.ratio + schur_logdet - lens_prior,
                        )
                log_evidence = (
                    log_evidence
                    - 0.5 * self.data_1d.size * jnp.log(2.0 * jnp.pi)
                    - 0.5 * self.logdet_C
                )
                if joint_score:
                    log_evidence = (
                        log_evidence
                        - 0.5 * self.lens_light_regularization * jnp.sum(lens**2)
                        + 0.5 * self.n_lens_light * jnp.log(self.lens_light_regularization)
                    )
                evidence_valid = primary_converged & jnp.isfinite(log_evidence)
                if overlap_overflow is not None:
                    evidence_valid = evidence_valid & ~overlap_overflow
                if schur_solved is not None:
                    evidence_valid = evidence_valid & schur_solved

                penalty = jnp.full_like(log_evidence, -1.0e10)
                if position_penalty is not None:
                    log_evidence = log_evidence + position_penalty
                    evidence_valid = evidence_valid & jnp.isfinite(log_evidence)
                    # Historically the primary failure score also included the
                    # position penalty whenever their sum was finite.
                    primary_penalty = penalty + position_penalty
                    penalty = jnp.where(
                        ~primary_converged & jnp.isfinite(primary_penalty),
                        primary_penalty, penalty,
                    )
                log_evidence = penalize_invalid_evidence(log_evidence, evidence_valid, penalty)

        # Preserve forward_model's failure contract for every reconstruction output.
        source = jnp.where(primary_converged, source, jnp.zeros_like(source))
        model = jnp.where(primary_converged, model, jnp.zeros_like(model))
        model_source = jnp.where(primary_converged, model_source, jnp.zeros_like(model_source))
        if model_lens is not None:
            model_lens = jnp.where(primary_converged, model_lens, jnp.zeros_like(model_lens))
        if lens is not None:
            lens = jnp.where(primary_converged, lens, jnp.zeros_like(lens))
        image = jnp.zeros(self.image_data.size, dtype=model.dtype)
        image = (
            image.at[self.sim_obj.flat_indices]
            .set(model)
            .reshape(self.image_data.shape)
        )
        result = InversionResult(
            log_evidence, image, source, lens, result_bounds(bbox, self.source_model), solver_info
        )
        if not return_details:
            return result
        return result, _EvaluationDetails(
            block_chols, reg_blocks, lambda_reg, model_source, model_lens,
            scale, evidence_valid, schur_solved, bbox, overlap_overflow, source_logdets,
            source_energy=source_energy,
        )

    def _log_evidence(self) -> Array:
        """Evidence with the selected curvature determinant approximation.

        Constrained solvers retain the unconstrained-style determinant terms;
        this is not the exact evidence of a truncated non-negative prior.
        """
        return self._evaluate(compute_evidence=True).log_evidence

    def _validate_evidence_floor(self, evidence_floor: Array | float) -> None:
        """Validate model compatibility and concrete scalar finiteness for ``evidence_floor``."""
        validate_evidence_floor(self, evidence_floor, allow_tracer=True)

    @ck.forward
    def evaluate(self, *, evidence_floor: Array | float | None = None) -> InversionResult:
        """Return evidence, model image, source and solver status from one solve.

        Includes the configured position penalty. Failed solves return the same
        evidence penalty and zero reconstruction arrays as the legacy methods.
        Source-only second-order SLQ accepts an optional absolute evidence
        floor from a calibrated reference. A proposal is pruned only if its
        Gaussian evidence upper bound is below that floor.
        This method is JIT/vmap compatible and keeps no last-result cache.
        """
        if evidence_floor is not None:
            self._validate_evidence_floor(evidence_floor)
        return self._evaluate(
            compute_evidence=True, include_position=True, evidence_floor=evidence_floor,
        )

    @ck.forward
    def evaluate_with_diagnostics(
        self,
        *,
        include_effective_dof: bool = False,
        include_components: bool = False,
    ) -> tuple[InversionResult, InversionDiagnostics]:
        """Return the inversion result plus host-side diagnostics from one solve.

        Shares ``evaluate``'s evidence and position-penalty convention and its
        solver-status/zero-reconstruction failure contract. Source-only
        ``include_effective_dof`` fills the block-preconditioner
        effective-parameter statistics; joint requests report
        ``operator_joint_unsupported`` without marking the reconstruction
        invalid. ``include_components`` returns the source and lens-light
        images from the same solve. Unrequested fields stay ``None``.
        """
        result, details = self._evaluate(
            compute_evidence=True, include_position=True, return_details=True,
        )
        diagnostics = reconstruction_diagnostics(self, result, details.scale)
        if not 0 <= diagnostics.adaptive_reg_rho < np.inf:
            diagnostics = replace(
                diagnostics, valid=False,
                invalid_reason="adaptive_reg_rho must be finite and non-negative.",
            )
        elif not 0 < diagnostics.lambda_reg < np.inf:
            diagnostics = replace(
                diagnostics, valid=False,
                invalid_reason="lambda_reg must be finite and positive.",
            )
        diagnostics = evidence_diagnostics(
            diagnostics, self.evidence_logdet, details.evidence_valid,
            schur_solved=details.schur_solved,
            overlap_overflow=details.overlap_overflow,
        )
        lens = result.lens_amplitudes
        diagnostics = replace(
            diagnostics, evidence_mode=self.evidence_mode,
            source_regularization_energy=(
                float(details.source_energy) if details.source_energy is not None else None
            ),
            lens_light_regularization_energy=(
                float(self.lens_light_regularization * jnp.dot(lens, lens))
                if lens is not None and self.evidence_mode == "joint" else 0.0
            ),
        )
        if details.source_logdets is not None:
            diagnostics = replace(
                diagnostics,
                scaled_prior_logdet=float(details.source_logdets.prior),
                scaled_curvature_logdet=float(details.source_logdets.curvature),
            )
        if self._unstructured:
            diagnostics = replace(
                diagnostics,
                gradient_valid=(
                    bool(diagnostics.evidence_valid and result.solver_info.gradient_valid)
                    if self.solver_type == "pnpg"
                    else None if diagnostics.evidence_valid else False
                ),
                evidence_approximation=(
                    "unconstrained_curvature" if self.solver_type == "pnpg" else None
                ),
            )
        if include_effective_dof:
            if self._unstructured:
                diagnostics = replace(
                    diagnostics,
                    effective_dof_method="operator_unstructured_unsupported",
                    effective_dof_reason="Block diagnostics require a square grid.",
                )
            elif self.has_lens_light:
                diagnostics = replace(
                    diagnostics,
                    effective_dof_method="operator_joint_unsupported",
                    effective_dof_reason=(
                        "Effective-parameter diagnostics are unsupported for "
                        "joint operator inversion."
                    ),
                )
            elif diagnostics.valid:
                block_chols = details.block_chols
                reg_blocks = details.reg_blocks
                if block_chols is None or reg_blocks is None:
                    # GMG and Jacobi solves can omit block factors. Rebuild
                    # the diagnostic blocks in the same scaled coordinates.
                    if self._bind_prior:
                        prior = self._source_prior_data(details.bbox, details.scale)
                        reg_blocks, _ = prior.scaled_bands.principal_blocks(
                            self.sim_obj.source_n, self.block_size,
                        )
                    else:
                        reg_blocks = self.reg_builder.block_matrices(
                            scale=None, block_size=self.block_size,
                            dtype=self._reg_dtype(bbox=details.bbox),
                        )
                    inv_scale, _ = safe_inv_scale(details.scale)
                    block_chols, _ = self.sim_obj.build_block_diag_preconditioner(
                        self.noise_1d,
                        *details.bbox,
                        details.lambda_reg,
                        self.reg_builder,
                        block_size=self.block_size,
                        scale=None,
                        noise_weights=self._prepared.noise_weights,
                        reg_blocks=reg_blocks,
                        inv_node_scale=inv_scale,
                    )
                trace_inv_pr = sum(
                    jnp.trace(jsl.cho_solve((chol, True), rblock))
                    for chol, rblock in zip(block_chols, reg_blocks)
                )
                effective = float(
                    self.sim_obj.n_source_pixels - details.lambda_reg * trace_inv_pr
                )
                dof = int(self.data_1d.size) - effective
                diagnostics = replace(
                    diagnostics,
                    effective_parameters=effective,
                    residual_dof=dof,
                    reduced_chi2=diagnostics.chi2 / dof if dof > 0 else 0.0,
                    effective_dof_method="operator_source_block_preconditioner",
                )
            else:
                diagnostics = replace(
                    diagnostics, effective_dof_reason=diagnostics.invalid_reason
                )
        if include_components:
            model_source, model_lens = details.model_source, details.model_lens
            zeros_active = jnp.zeros_like(model_source)
            source_component = jnp.where(
                result.solver_info.converged, model_source, zeros_active
            )
            lens_component = (
                jnp.where(result.solver_info.converged, model_lens, zeros_active)
                if model_lens is not None
                else zeros_active
            )

            def _component_image(values):
                full = jnp.zeros(self.image_data.size, dtype=values.dtype)
                return (
                    full.at[self.sim_obj.flat_indices]
                    .set(values)
                    .reshape(self.image_data.shape)
                )

            diagnostics = replace(
                diagnostics,
                source_image=_component_image(source_component),
                lens_light_image=_component_image(lens_component),
            )
        return result, diagnostics

    @ck.forward
    def reconstruct(self) -> InversionResult:
        """Return physical brightness, model image, grid and status without evidence."""
        return self._evaluate(compute_evidence=False)

    @ck.forward
    def forward_model(self, *, return_source=False, return_components=False):
        """Reconstruct without computing evidence; preserve legacy return formats."""
        result = self._evaluate(compute_evidence=False)
        if return_components and self.has_lens_light:
            return result.model_image, result.source_pixels, result.lens_amplitudes
        if return_source:
            return result.model_image, result.source_pixels
        return result.model_image

    def reconstruct_component_images(
        self, source_pixels: Array, lens_light_intensities: Array | None,
    ) -> tuple[Array, Array, tuple[Array, Array, Array, Array]]:
        """Reconstruct masked 2D source/lens images at the current parameters.

        The reconstruction uses the parameter values current at call time —
        fill dynamic parameters first (``with ck.ActiveContext(model):
        model.fill_params(theta)``) to match a chosen proposal; no last-result
        state is kept. Masked pixels (``mask=True``) are zero. With no lens light,
        pass ``None`` or an empty vector and the lens image is zero.
        """
        if self.has_lens_light and lens_light_intensities is None:
            raise ValueError("lens_light_intensities is required when lens_light is present")
        if not self.has_lens_light:
            lens_light_intensities = jnp.empty((0,), dtype=jnp.asarray(source_pixels).dtype)
        bbox, op_data, _, _, _, _ = self._mapping_terms()
        source_1d, lens_1d = self.sim_obj.reconstruct_components(
            source_pixels, lens_light_intensities, *bbox, op_data=op_data,
        )
        H, W = self.sim_obj.image_shape
        source_image = jnp.zeros(H * W, dtype=source_1d.dtype)
        source_image = source_image.at[self.sim_obj.flat_indices].set(source_1d)
        lens_image = jnp.zeros(H * W, dtype=lens_1d.dtype)
        lens_image = lens_image.at[self.sim_obj.flat_indices].set(lens_1d)
        return (
            source_image.reshape(H, W), lens_image.reshape(H, W),
            bbox,
        )

    # ------------------------------------------------------------------
    # Evidence callable
    # ------------------------------------------------------------------

    @ck.forward
    def __call__(self, *, evidence_floor: Array | float | None = None):
        """Return a finite scalar log evidence approximation."""
        return self.evaluate(evidence_floor=evidence_floor).log_evidence

    def _position_likelihood_penalty_jax(self) -> Array:
        """Compute position-likelihood penalty via shared utility (see ``_position_likelihood``)."""
        return compute_position_penalty_jax(
            self.phys_model, self._pos_px, self._pos_py, self._pos_thr, self._pos_minl,
        )

    def likelihood(self, debug: bool = True) -> float:
        """Return the current log evidence as a Python float."""
        return float(np.asarray(self.__call__()))


__all__ = ["PixelizedImageProbModelOperator", "InversionResult"]
