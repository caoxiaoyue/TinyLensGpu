"""Operator-based Bayesian evidence model for pixelized source inversions.

This module provides :class:`PixelizedImageProbModelOperator`, which uses
matrix-free operators and PCG or PNPG to solve the source inversion,
avoiding explicit construction of the (Nd × Ns) design matrix.

"""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral
from typing import Any, Dict, NamedTuple, Optional, Union

import caskade as ck
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array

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
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
    RegData,
)
from .inversion_result import InversionDiagnostics, InversionResult
from ._inversion_diagnostics import evidence_diagnostics, reconstruction_diagnostics
from ._inversion_score import penalize_invalid_evidence
from ._overlap_logdet import OverlapLogdet
from ._slq_logdet import ProbingSLQLogdet, _batched_cond, _proposal_cond
from ._pixelized_regularization import (
    is_fixed as _is_fixed,
    adaptive_reg_scale,
    prepare_adapt_image,
    project_adapt_image,
)
from ._position_likelihood import (
    resolve_position_likelihood_attrs,
    compute_position_penalty_jax,
)


_SMALL_GRID_BLOCK_MAX_N = 6


def _stop_gradient_inexact(tree):
    """Detach differentiable JAX leaves without altering static/integer metadata."""
    return jax.tree.map(
        lambda x: (
            jax.lax.stop_gradient(x)
            if isinstance(x, (Array, jax.core.Tracer)) and jnp.issubdtype(x.dtype, jnp.inexact)
            else x
        ),
        tree,
    )


def _partition_solve_leaves(tree):
    """Split PyTree leaves into inexact arrays, non-inexact arrays, and static Python values."""
    leaves, treedef = jax.tree.flatten(tree)
    kinds = []
    diff = []
    nondiff = []
    static = []
    for x in leaves:
        if isinstance(x, (Array, jax.core.Tracer)):
            if jnp.issubdtype(x.dtype, jnp.inexact):
                kinds.append(0)
                diff.append(x)
            else:
                kinds.append(1)
                nondiff.append(x)
        elif isinstance(x, (np.ndarray, np.generic)):
            if jnp.issubdtype(x.dtype, jnp.inexact):
                kinds.append(0)
                diff.append(jnp.asarray(x))
            else:
                kinds.append(1)
                nondiff.append(jnp.asarray(x))
        elif isinstance(x, (float, complex)):
            kinds.append(0)
            diff.append(jnp.asarray(x))
        else:
            kinds.append(2)
            static.append(x)
    return diff, nondiff, static, tuple(kinds), treedef


def _unpartition_solve_leaves(diff, nondiff, static, kinds, treedef):
    """Rebuild a PyTree partitioned by :func:`_partition_solve_leaves`."""
    its = (iter(diff), iter(nondiff), iter(static))
    return jax.tree.unflatten(treedef, [next(its[k]) for k in kinds])


class _PreparedData(NamedTuple):
    image_adjoint: Array
    noise_weights: Array
    projected_brightness: Array | None
    regularization: tuple | None = None
    mapping: tuple | None = None
    lumped_noise_weights: Array | None = None
    slq_prior_diagonal: Any = None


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


class PixelizedImageProbModelOperator(ck.Module):
    """Operator evidence model for a pixelized source and optional lens light.

    Same public API as :class:`PixelizedImageProbModel` but uses matrix-free
    operators and iterative source solvers instead of explicit Cholesky
    decomposition. ``solver_type="pcg"`` is unconstrained. The ``"pnpg"``
    solver enforces non-negativity on source pixels and lens-light
    intensities while retaining the unconstrained-curvature operator logdet
    approximation. PNPG uses diagonal metric equilibration and is preferred for
    ill-conditioned joint source/MGE systems.

    Fixed inputs are prepared at construction. Configure parameter modes first;
    rebuild this model and its compiled likelihood after changing fixed physical
    parameters, parameter modes, observation data, or source-grid settings.
    Dynamic parameter values and solver controls are not cached. ``evaluate``
    returns evidence and reconstruction from the same solve.

    With ``fixed_source_bbox``, PCG and PNPG support first-order reverse-mode
    derivatives of reconstructions and evidence via implicit differentiation.
    PNPG requires a locally stable active set. Failed solves or invalid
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
        convolution. They can still contribute light to fitted pixels.
    source_seed_mask : array_like, optional
        Boolean mask for source bounding-box inference.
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
    evidence_logdet : {"slq", "overlap", "block"}, optional
        Log-determinant estimator for Bayesian evidence. The default ``"slq"``
        uses matched-pivot Parallel Cyclic Reduction for first-order
        regularization, and row-paired Cholesky Parallel Cyclic Reduction with
        an a-posteriori conditioning guard (paired with exact uniform or
        square-root Block-QR prior determinant) for second-order regularization,
        falling back to matched-pivot square-root Block-QR whenever cyclic
        reduction fails, is ill-conditioned for the working dtype, or the prior
        dominates.
        It combines unsquared Golub-Kahan bidiagonalization with 2D
        signed-probing Stochastic Lanczos Quadrature (and an exact
        square-root determinant-lemma evaluation for tiny ``n <= 6`` grids)
        plus the exact lens-light Schur term for joint fits. With zero-order
        regularization it uses an exact determinant when at most 36 pixels
        are fitted or at most 36 source nodes have nonzero data support.
        The first- and second-order paths
        remove the common precision scale and use ``log(I - K)`` Lanczos
        for the small residual ``K`` when the prior dominates. The zero-order
        iterative estimate flags evidence as invalid if the smallest
        square-root ratio of prior to preconditioner precision is at or below
        ``max(1e-12, 4 * sqrt(2) * eps)``, where ``eps`` is the working dtype's
        machine epsilon. This accounts for both Golub-Kahan breakdown scales.
        ``"overlap"`` uses exact principal-window determinant ratios.
        ``"block"`` uses the historical block-diagonal preconditioner calculation.
    evidence_block_size : int, optional
        Source tile width for Overlap (default: 10), independent of
        the solver preconditioner block size.
    preconditioner_type : {"gmg", "block"}, optional
        Source preconditioner for PCG, PNPG, and Schur-APG. The default
        ``"gmg"`` builds a Galerkin Geometric Multigrid V-cycle preconditioner
        with Cauchy-Schwarz lumped data bounds on larger grids, and
        automatically uses exact single-block Cholesky on tiny ``n <= 6`` grids
        that fit within ``block_size`` (where GMG has no coarse levels).
        ``"block"`` always uses the block-diagonal Cholesky preconditioner.
    slq_probing_stride : int or None, optional
        2D sublattice stride ``p`` for ``evidence_logdet="slq"``. ``None``
        uses 6 for first-order regularization and 4 for other orders, yielding
        up to ``p^2`` graph-colored probes.
    slq_lanczos_steps : int or None, optional
        Quadrature steps per probe for ``evidence_logdet="slq"``. ``None``
        uses 16 for first-order regularization and 12 for other orders.
    slq_seed : int, optional
        Non-negative random seed for signed sublattice probes (default: 42).
    fixed_source_bbox : tuple, optional
        Fixed square ``(xmin, xmax, ymin, ymax)`` source-plane bbox. It keeps
        the source grid invariant under mass proposals and is required for
        adaptive regularization.
    adapt_image : array_like, optional
        Fixed, PSF-convolved reference source arc on the native image grid.
        The active subpixel rays project its brightness onto the fixed source
        nodes at each mass proposal.
        Required together with the fixed source bbox for adaptive rho,
        including dynamic rho initialized at zero.
    source_bbox_padding : float, optional
        Fractional padding passed to source-plane bbox inference when
        ``fixed_source_bbox`` is not supplied (default: 0.05 — 5% per side).
    source_bbox_outlier_frac : float, optional
        Fraction of ray-traced source-plane points trimmed from each tail
        during bbox inference when ``fixed_source_bbox`` is not supplied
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
        source_seed_mask: Union[np.ndarray, Array, None] = None,
        nsub: int = 1,
        position_likelihood: Optional[Dict] = None,
        block_size: int = 10,
        solver_type: str = "pcg",
        fixed_source_bbox: tuple[float, float, float, float] | None = None,
        source_bbox_padding: float = 0.05,
        source_bbox_outlier_frac: float = 0.0,
        pnpg_max_iter: int = 1000,
        pnpg_rtol: float = 2e-2,
        pnpg_power_iter: int = 20,
        lens_light_regularization: float = EPSILON_REG,
        pnpg_comp_rel_tol: float = 1e-4,
        *,
        initial_source: Union[np.ndarray, Array, None] = None,
        adapt_image: Union[np.ndarray, Array, None] = None,
        evidence_logdet: str = "slq",
        evidence_block_size: int = 10,
        preconditioner_type: str = "gmg",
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
        if evidence_logdet not in ("slq", "overlap", "block"):
            raise ValueError("evidence_logdet must be 'slq', 'overlap', or 'block'.")
        if preconditioner_type not in ("gmg", "block"):
            raise ValueError("preconditioner_type must be 'gmg' or 'block'.")
        if (
            isinstance(evidence_block_size, bool)
            or not isinstance(evidence_block_size, Integral)
            or evidence_block_size < 1
        ):
            raise ValueError("evidence_block_size must be a positive integer.")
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
            source_seed_mask=source_seed_mask,
            source_bbox_padding=source_bbox_padding,
            source_bbox_outlier_frac=source_bbox_outlier_frac,
        )
        self.sim_obj = PixelizedLensOperator(self.phys_model, sim_config)
        self.n_lens_light = self.sim_obj.n_lens_light
        self.has_lens_light = self.sim_obj.has_lens_light
        self.unmask = ~jnp.asarray(sim_config.mask, dtype=bool)
        self.data_1d = self.image_data[self.unmask]
        self.noise_1d = self.noise_map[self.unmask]
        self.logdet_C = jnp.sum(jnp.log(self.noise_1d**2))

        source_n = int(self.source_model.n)
        self.reg_type = self.source_model.regularization_type
        if slq_probing_stride is None:
            slq_probing_stride = 6 if self.reg_type == "first-order" else 4
        if slq_lanczos_steps is None:
            slq_lanczos_steps = 16 if self.reg_type == "first-order" else 12
        self.slq_probing_stride = int(slq_probing_stride)
        self.slq_lanczos_steps = int(slq_lanczos_steps)
        self.reg_builder = FiniteDifferenceRegularization(
            source_n,
            self.reg_type,
        )
        self._fixed_source_bbox = self._validate_fixed_source_bbox(fixed_source_bbox)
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
        self._adapt_brightness = prepare_adapt_image(
            adapt_image, self.image_data, self.noise_map, self.sim_obj,
            self.source_model.adaptive_reg_rho, self._fixed_source_bbox,
        )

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
        self._needs_blocks = (not self._use_gmg) or (evidence_logdet == "block")
        self._needs_lumped_diag = self._use_gmg or (evidence_logdet == "slq")

        # PCG settings
        self.pcg_max_iter = 400
        self.pcg_rtol = 1e-5
        self.pnpg_max_iter = int(pnpg_max_iter)
        self.pnpg_rtol = float(pnpg_rtol)
        self.pnpg_power_iter = int(pnpg_power_iter)
        if not np.isfinite(pnpg_comp_rel_tol) or pnpg_comp_rel_tol < 0.0:
            raise ValueError("pnpg_comp_rel_tol must be finite and non-negative")
        self.pnpg_comp_rel_tol = float(pnpg_comp_rel_tol)
        self.schur_apg_max_iter = int(schur_apg_max_iter)
        self.schur_apg_rtol = float(schur_apg_rtol)
        if schur_apg_polish is not None and not isinstance(schur_apg_polish, bool):
            raise ValueError("schur_apg_polish must be None or a bool")
        self.schur_apg_polish = schur_apg_polish
        if not np.isfinite(schur_apg_comp_rel_tol) or schur_apg_comp_rel_tol < 0.0:
            raise ValueError("schur_apg_comp_rel_tol must be finite and non-negative")
        self.schur_apg_comp_rel_tol = float(schur_apg_comp_rel_tol)
        if not np.isfinite(schur_apg_diag_gap_tol) or schur_apg_diag_gap_tol < 0.0:
            raise ValueError("schur_apg_diag_gap_tol must be finite and non-negative")
        self.schur_apg_diag_gap_tol = float(schur_apg_diag_gap_tol)

        (
            self._pos_px,
            self._pos_py,
            self._pos_thr,
            self._pos_minl,
            self._has_pos_penalty,
        ) = resolve_position_likelihood_attrs(position_likelihood)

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
            bbox = self._fixed_source_bbox
            if bbox is not None:
                mass_fixed = all(_is_fixed(mass) for mass in self.phys_model.lens_mass)
                if mass_fixed:
                    op_data = self.sim_obj.precompute_operator_data(*bbox)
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
                        projected_brightness = self._project_reference(op_data)
            fixed_geometry = (bbox, mapping[0]) if mapping is not None else None
            if evidence_logdet == "overlap":
                self._overlap_logdet = OverlapLogdet(
                    self.sim_obj, self.reg_builder, self.noise_1d,
                    self.evidence_block_size,
                    fixed_geometry=fixed_geometry,
                )
            elif evidence_logdet == "slq":
                self._slq_logdet = ProbingSLQLogdet(
                    self.sim_obj, self.reg_builder, self.noise_1d,
                    probing_stride=self.slq_probing_stride,
                    lanczos_steps=self.slq_lanczos_steps,
                    seed=self.slq_seed,
                    fixed_geometry=fixed_geometry,
                )
            if bbox is not None:
                rho = self.source_model.adaptive_reg_rho
                if _is_fixed(rho) and (self._adapt_brightness is None or mass_fixed):
                    scale = adaptive_reg_scale(projected_brightness, rho)
                    reg_data, blocks = self._build_regularization(bbox, scale)
                    if evidence_logdet == "block":
                        cached_logdet_h = self._regularization_logdet(bbox, scale, blocks)
                    else:
                        cached_logdet_h = None
                    regularization = (reg_data, blocks, cached_logdet_h)
            slq_prior_diagonal = None
            if self._slq_logdet is not None and (
                regularization is not None or self._adapt_brightness is None
            ):
                scale = None if regularization is None else regularization[0].scale
                if hasattr(self._slq_logdet, "prepare_prior_state"):
                    dtype_inputs = [self.noise_1d]
                    if mapping is not None and mapping[3] is not None:
                        dtype_inputs.append(mapping[3])
                    if bbox is not None:
                        dtype_inputs.append(bbox[0])
                    if scale is not None:
                        dtype_inputs.append(scale)
                    if self.source_model.log_lambda_reg.value is not None:
                        dtype_inputs.append(jnp.asarray(self.source_model.log_lambda_reg.value))
                    prior_dtype = jnp.result_type(*dtype_inputs)
                    slq_prior_diagonal = self._slq_logdet.prepare_prior_state(
                        scale, dtype=prior_dtype,
                    )
                else:
                    slq_prior_diagonal = self._slq_logdet.prepare_prior_diagonal(scale)
            object.__setattr__(
                self, "_prepared",
                _PreparedData(
                    image_adjoint,
                    noise_weights,
                    projected_brightness,
                    regularization,
                    mapping,
                    lumped_noise_weights,
                    slq_prior_diagonal,
                ),
            )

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

        This public helper is intended for constructing a second probability
        model with ``fixed_source_bbox=...``.  Fixing the source coordinate
        system is important during mass-model sampling: otherwise every mass
        proposal changes both the lens mapping and the pixelized source basis.
        """
        bbox = self._fixed_source_bbox
        if bbox is None:
            bbox = self._get_bbox()[:4]
        return tuple(float(np.asarray(value)) for value in bbox)

    def _mapping_terms(self):
        """Return proposal geometry and any invariant data normal terms."""
        bbox = self._fixed_source_bbox
        if self._prepared.mapping is not None:
            return bbox, *self._prepared.mapping
        if bbox is None:
            *bounds, bx, by, _, _ = self._get_bbox()
            bbox = tuple(bounds)
            op_data = self.sim_obj.precompute_operator_data(*bbox, _betas_sub=(bx, by))
        else:
            op_data = self.sim_obj.precompute_operator_data(*bbox)
        return bbox, op_data, None, None, None, None

    # ------------------------------------------------------------------
    # Regularization matrix
    # ------------------------------------------------------------------

    def _regularization_data(
        self, xmin, xmax, ymin, ymax, scale: Array | None = None,
    ) -> tuple:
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
            Per-pixel adaptive ``scale`` array and physical spacing factors for
            the edge-weighted regularisation term.
        """
        # Pass None through — all operator/matvec paths now handle scale=None
        # with uniform-weight fast-paths, avoiding O(Ns) wasted work.
        return self.reg_builder.make_reg_data(xmin, xmax, ymin, ymax, scale=scale)

    # ------------------------------------------------------------------
    # Adaptive regularization scale map
    # ------------------------------------------------------------------

    def _project_reference(self, op_data) -> Array:
        weights, indices = self.sim_obj.psf_response.fit_stencil(op_data.weights, op_data.indices)
        return project_adapt_image(
            self._adapt_brightness, weights, indices,
            op_data.n_source, op_data.nsub,
            interpolation=getattr(self.source_model, "interpolation", "bilinear"),
        )

    def _get_reg_scale(self, op_data=None) -> Array | None:
        """Compute the scale from fixed brightness or this proposal's stencil."""
        projected_brightness = self._prepared.projected_brightness
        if self._adapt_brightness is not None and projected_brightness is None:
            if op_data is None:
                _, op_data, _, _, _, _ = self._mapping_terms()
            projected_brightness = self._project_reference(op_data)
        return adaptive_reg_scale(projected_brightness, self.source_model.adaptive_reg_rho)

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
        """Build a 1-solve SPD Block-Schur preconditioner and physical cross block."""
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
        """Compute the joint determinant correction from the physical cross block."""
        def solve_column(rhs):
            return pcg_solve_with_implicit_grad(
                source_operator, rhs, source_preconditioner,
                max_iter=2 * self.pcg_max_iter, rtol=min(self.pcg_rtol, 1e-6),
            )

        response, info = jax.vmap(solve_column, in_axes=1, out_axes=(1, 0))(cross)
        source_image = jax.vmap(
            lambda pixels: self.sim_obj.forward_model(pixels, *bbox, op_data=op_data),
            in_axes=1, out_axes=1,
        )(response)
        data = source_operator.data
        residual = (lens_matrix - source_image) / self.noise_1d[:, None]
        source_factor = jnp.sqrt(data.lambda_reg) * self.reg_builder.apply_factor_free(
            response, data.regularization,
        )
        lens_strength = jnp.asarray(self.lens_light_regularization, dtype=residual.dtype)
        lens_factor = jnp.sqrt(lens_strength) * jnp.eye(self.n_lens_light, dtype=residual.dtype)

        # With A X = B, this augmented residual has Gram D - B.T @ X.
        # QR avoids explicitly subtracting nearly equal curvature blocks.
        factor = jnp.concatenate((residual, source_factor, lens_factor), axis=0)
        _, triangular = jnp.linalg.qr(factor, mode="reduced")
        logdet = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(triangular))))
        solved = jnp.all(info.converged & ~info.failed) & jnp.all(jnp.isfinite(response))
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
    ) -> tuple[Array, PCGInfo | PNPGInfo | SchurAPGInfo]:
        """Solve for joint MAP linear parameters with the configured solver.

        ``preconditioner`` may be a :class:`GMGPreconditioner`,
        :class:`FastBlockDiagPreconditioner`, :class:`BlockSchurPreconditioner`,
        a legacy block-diagonal ``(block_chols, block_masks)`` tuple, or a
        dense Cholesky factor. PCG uses it directly; PNPG uses its diagonal for
        equilibration and its PCG warm-start; Schur-APG uses it for masked
        Block-Schur PCG and equilibration. Explicit Block evidence reuses its
        block-Cholesky determinant.

        Returns ``(linear_params, solver_info)``. For constrained solvers, all
        returned linear parameters are projected to be non-negative.
        """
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
            )
        else:
            operator = self.sim_obj.build_source_curvature_operator(
                self.noise_1d,
                xmin,
                xmax,
                ymin,
                ymax,
                lambda_reg,
                reg_data,
                op_data=op_data,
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

        if self.solver_type == "pnpg":
            warm_start = self._initial_linear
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
            source_pixels, solver_info = pnpg_nnls_solve_with_implicit_grad(
                operator,
                b,
                preconditioner,
                x0=warm_start,
                max_iter=self.pnpg_max_iter,
                rtol=self.pnpg_rtol,
                power_iter=self.pnpg_power_iter,
                comp_rel_tol=self.pnpg_comp_rel_tol,
                backward_pcg_max_iter=2 * self.pcg_max_iter,
                backward_pcg_rtol=min(self.pcg_rtol, 1e-7),
            )
        elif self.solver_type == "schur_apg":
            source_pixels, solver_info = schur_apg_nnls_solve_with_implicit_grad(
                operator,
                b,
                preconditioner,
                x0=self._initial_linear,
                max_iter=self.schur_apg_max_iter,
                rtol=self.schur_apg_rtol,
                polish=self.schur_apg_polish,
                diag_gap_tol=self.schur_apg_diag_gap_tol,
                comp_rel_tol=self.schur_apg_comp_rel_tol,
                backward_pcg_max_iter=2 * self.pcg_max_iter,
                backward_pcg_rtol=min(self.pcg_rtol, 1e-7),
            )
        else:
            source_pixels, solver_info = pcg_solve_with_implicit_grad(
                operator,
                b,
                preconditioner,
                x0=self._initial_linear,
                max_iter=self.pcg_max_iter,
                rtol=self.pcg_rtol,
                backward_max_iter=2 * self.pcg_max_iter,
                backward_rtol=min(self.pcg_rtol, 1e-7),
            )
        return source_pixels, solver_info

    # ------------------------------------------------------------------
    # Log evidence
    # ------------------------------------------------------------------

    def _build_regularization(self, bbox, scale):
        reg_data = self._regularization_data(*bbox, scale=scale)
        reg_blocks = (
            self.reg_builder.block_matrices(
                *bbox, scale=scale, block_size=self.block_size
            )
            if self._needs_blocks
            else None
        )
        return reg_data, reg_blocks

    def _regularization_logdet(self, bbox, scale, blocks):
        if self.reg_type == "zero-order":
            return self.reg_builder.logdet_free(
                *bbox, scale=scale, block_size=self.block_size
            )
        return self.reg_builder.logdet_blocks(blocks)

    def _below_evidence_floor(
        self, source, source_operator, source_rhs, d_lfull, fit_score, floor,
    ):
        """Certify that a source-only Gaussian score is below a supplied floor."""
        n = self.sim_obj.source_n
        curvature_data = source_operator.data
        reg_data = curvature_data.regularization
        # The inverse of the anchored 1D curvature factor has 1- and
        # infinity-norm bounded by 1 + n(n-1)/2. Use the 1D lower bound
        # for the 2D prior as well, leaving the other axis of curvature out.
        inverse_norm = 1 + n * (n - 1) // 2
        prior = (curvature_data.lambda_reg * reg_data.scale_factor) / inverse_norm**2
        if reg_data.scale is not None:
            prior = prior * jnp.minimum(1.0, jnp.min(reg_data.scale))
        data_bound = jnp.max(d_lfull)
        whitened_energy = jnp.sum((self.data_1d / self.noise_1d)**2)
        normalizer = -0.5 * (self.data_1d.size * jnp.log(2.0 * jnp.pi) + self.logdet_C)
        # The marginal covariance in white coordinates is bounded above by
        # (1 + data_bound/prior) I. Its log determinant relative to I is >= 0.
        upper = normalizer - 0.5 * whitened_energy * (prior / (prior + data_bound))
        roundoff = 32.0 * jnp.finfo(upper.dtype).eps
        slack = roundoff * (
            jnp.abs(normalizer) + whitened_energy + jnp.abs(floor)
        )
        valid = (
            (prior > 0) & (data_bound >= 0) & jnp.isfinite(prior + data_bound)
        )
        coarse_low = valid & jnp.isfinite(upper + slack) & (upper + slack < floor)
        fit_with_norm = normalizer + fit_score + slack
        check_residual = valid & ~coarse_low & jnp.isfinite(fit_with_norm) & (fit_with_norm < floor)

        def certify(inputs):
            x, curvature, rhs, prior, fit_with_norm, floor, _ = inputs
            if rhs is None:
                rhs = self.sim_obj.apply_source_data_adjoint(
                    self.data_1d / self.noise_1d**2, curvature.data,
                )
            ax = curvature.matvec(x)
            residual = jnp.linalg.norm(rhs - ax)
            residual = residual + roundoff * (jnp.linalg.norm(rhs) + jnp.linalg.norm(ax))
            # The optimum can improve the conditional energy by at most
            # r.T @ A^-1 @ r / 2 <= ||r||^2 / (2 * prior).
            upper = fit_with_norm + 0.5 * (residual / jnp.sqrt(prior))**2
            return jnp.isfinite(upper) & (upper < floor)

        return _proposal_cond(
            check_residual,
            certify,
            lambda inputs: inputs[-1],
            _stop_gradient_inexact(
                (source, source_operator, source_rhs, prior, fit_with_norm, jnp.asarray(floor), coarse_low)
            ),
        )

    def _solve_and_certify_evidence_floor(
        self,
        bbox,
        lambda_reg,
        reg_data,
        preconditioner,
        op_data,
        source_rhs,
        source_operator,
        d_lfull,
        evidence_floor,
    ):
        """Solve source, compute fit score and floor certificate, gating pruned solver VJPs."""
        n_source = self.sim_obj.n_source_pixels
        solve_args = (bbox, lambda_reg, reg_data, op_data, source_rhs)
        diff_init, nondiff_init, static_vals, kinds, treedef = _partition_solve_leaves(
            solve_args
        )
        diff_specs = tuple((x.shape, x.dtype) for x in diff_init)
        nondiff_shapes = tuple(x.shape for x in nondiff_init)

        aux_args = _stop_gradient_inexact(
            (preconditioner, source_operator, d_lfull, jnp.asarray(evidence_floor))
        )
        aux_diff, aux_nondiff, aux_static, aux_kinds, aux_treedef = _partition_solve_leaves(
            aux_args
        )
        aux_diff_specs = tuple((x.shape, x.dtype) for x in aux_diff)
        aux_nondiff_shapes = tuple(x.shape for x in aux_nondiff)

        def run_solve_and_fit(diff_l, nondiff_l, ad_l, an_l):
            b_box, lam, r_data, op_d, s_rhs = _unpartition_solve_leaves(
                diff_l, nondiff_l, static_vals, kinds, treedef,
            )
            precond, _, _, _ = _unpartition_solve_leaves(
                ad_l, an_l, aux_static, aux_kinds, aux_treedef,
            )
            linear_params, solver_info = self._solve_source(
                *b_box,
                lam,
                r_data,
                precond,
                op_data=op_d,
                source_rhs=s_rhs,
                lens_matrix=None,
            )
            source = linear_params[:n_source]
            model_source = self.sim_obj.forward_model(source, *b_box, op_data=op_d)
            e_d = 0.5 * jnp.sum(((self.data_1d - model_source) / self.noise_1d) ** 2)
            e_s = 0.5 * jnp.dot(
                source, self.reg_builder.matvec_free(source, *b_box, scale=r_data.scale)
            )
            fit_score = -e_d - lam * e_s
            return (linear_params, model_source, fit_score), solver_info

        def certify(linear_params, fit_score, diff_l, nondiff_l, ad_l, an_l):
            _, _, _, _, s_rhs = _unpartition_solve_leaves(
                diff_l, nondiff_l, static_vals, kinds, treedef,
            )
            _, src_op, d_lf, floor_val = _unpartition_solve_leaves(
                ad_l, an_l, aux_static, aux_kinds, aux_treedef,
            )
            return self._below_evidence_floor(
                linear_params[:n_source], src_op, s_rhs, d_lf, fit_score, floor_val,
            )

        @jax.custom_vjp
        def solve_and_certify(diff_l, nondiff_l, ad_l, an_l):
            (linear_params, model_source, fit_score), solver_info = run_solve_and_fit(
                diff_l, nondiff_l, ad_l, an_l,
            )
            certified_low = certify(linear_params, fit_score, diff_l, nondiff_l, ad_l, an_l)
            return linear_params, model_source, fit_score, solver_info, certified_low

        def fwd(diff_l, nondiff_l, ad_l, an_l):
            if not diff_l:
                (linear_params, model_source, fit_score), solver_info = run_solve_and_fit(
                    diff_l, nondiff_l, ad_l, an_l,
                )
                certified_low = certify(
                    linear_params, fit_score, diff_l, nondiff_l, ad_l, an_l,
                )
                return (
                    (linear_params, model_source, fit_score, solver_info, certified_low),
                    (None, certified_low),
                )

            (linear_params, model_source, fit_score), pb_solve, solver_info = jax.vjp(
                lambda dl: run_solve_and_fit(dl, nondiff_l, ad_l, an_l),
                diff_l,
                has_aux=True,
            )
            certified_low = certify(linear_params, fit_score, diff_l, nondiff_l, ad_l, an_l)
            return (
                (linear_params, model_source, fit_score, solver_info, certified_low),
                (pb_solve, certified_low),
            )

        def bwd(saved, cotangents):
            pb_solve, certified_low = saved
            g_linear, g_model, g_fit, _, _ = cotangents
            nondiff_zeros = [
                np.zeros(shape, dtype=jax.dtypes.float0) for shape in nondiff_shapes
            ]
            ad_zeros = [jnp.zeros(shape, dtype=dt) for shape, dt in aux_diff_specs]
            an_zeros = [
                np.zeros(shape, dtype=jax.dtypes.float0) for shape in aux_nondiff_shapes
            ]
            if pb_solve is None:
                return [], nondiff_zeros, ad_zeros, an_zeros

            def call_pb(args):
                pb, gl, gm, gf = args
                (grads,) = pb((gl, gm, gf))
                return [jnp.asarray(g, dtype=dt) for g, (_, dt) in zip(grads, diff_specs)]

            need_solve_vjp = (
                (~certified_low) | jnp.any(g_linear != 0) | jnp.any(g_model != 0)
            )
            g_diff = _batched_cond(
                need_solve_vjp,
                call_pb,
                lambda _: [jnp.zeros(shape, dtype=dt) for shape, dt in diff_specs],
                (pb_solve, g_linear, g_model, g_fit),
            )
            return g_diff, nondiff_zeros, ad_zeros, an_zeros

        solve_and_certify.defvjp(fwd, bwd)
        return solve_and_certify(diff_init, nondiff_init, aux_diff, aux_nondiff)

    def _evaluate(
        self, *, compute_evidence: bool, include_position: bool = False,
        return_details: bool = False, evidence_floor: Array | float | None = None,
    ) -> InversionResult | tuple[InversionResult, _EvaluationDetails]:
        """Prepare, solve and reconstruct once; optionally compute evidence."""
        log_lambda = jnp.asarray(self.source_model.log_lambda_reg.value)
        lambda_reg = jnp.exp(log_lambda)
        bbox, op_data, source_rhs, data_blocks, d_lfull, d_diag = self._mapping_terms()

        logdet_h = None
        if self._prepared.regularization is not None:
            reg_data, reg_blocks, logdet_h = self._prepared.regularization
            scale = reg_data.scale
        else:
            scale = self._get_reg_scale(op_data)
            reg_data, reg_blocks = self._build_regularization(bbox, scale)

        block_chols = block_masks = None
        if self._needs_blocks:
            block_chols, block_masks = self.sim_obj.build_block_diag_preconditioner(
                self.noise_1d,
                *bbox,
                lambda_reg,
                self.reg_builder,
                block_size=self.block_size,
                scale=scale,
                noise_weights=self._prepared.noise_weights,
                data_blocks=data_blocks,
                reg_blocks=reg_blocks,
            )

        if self._needs_lumped_diag and d_lfull is None:
            d_lfull = self.sim_obj.compute_lumped_data_diagonal(
                op_data, self._prepared.lumped_noise_weights,
            )

        if self._use_gmg:
            n_grid = self.sim_obj.source_n
            scale_2d = None if scale is None else scale.reshape(n_grid, n_grid)
            if d_diag is None:
                d_diag = self.sim_obj.compute_data_diagonal(
                    op_data, self._prepared.noise_weights,
                )
            source_preconditioner = build_gmg_preconditioner(
                self._gmg_hierarchy,
                d_lfull.reshape(n_grid, n_grid),
                lambda_reg,
                bbox[1] - bbox[0],
                scale_2d,
                diag_data_2d=d_diag.reshape(n_grid, n_grid),
            )
        else:
            source_preconditioner = self._wrap_block_preconditioner(
                block_chols, block_masks,
            )

        lens_matrix = None
        source_operator = None
        if self.has_lens_light or (compute_evidence and self._slq_logdet is not None):
            source_operator = self.sim_obj.build_source_curvature_operator(
                self.noise_1d,
                *bbox,
                lambda_reg,
                reg_data,
                op_data=op_data,
            )

        lens_block = None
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

        n_source = self.sim_obj.n_source_pixels
        certified_low = None
        if compute_evidence and evidence_floor is not None:
            (
                linear_params,
                model_source,
                fit_score,
                solver_info,
                certified_low,
            ) = self._solve_and_certify_evidence_floor(
                bbox,
                lambda_reg,
                reg_data,
                preconditioner,
                op_data,
                source_rhs,
                source_operator,
                d_lfull,
                evidence_floor,
            )
            source = linear_params[:n_source]
            lens = None
            model_lens = None
            model = model_source
        else:
            linear_params, solver_info = self._solve_source(
                *bbox,
                lambda_reg,
                reg_data,
                preconditioner,
                op_data=op_data,
                source_rhs=source_rhs,
                lens_matrix=lens_matrix,
            )
            source = linear_params[:n_source]
            lens = linear_params[n_source:] if self.has_lens_light else None
            model_source = self.sim_obj.forward_model(source, *bbox, op_data=op_data)
            model_lens = lens_matrix @ lens if lens is not None else None
            model = model_source + model_lens if model_lens is not None else model_source

        log_evidence = evidence_valid = schur_solved = None
        if compute_evidence:
            if evidence_floor is None:
                e_d = 0.5 * jnp.sum(((self.data_1d - model) / self.noise_1d) ** 2)
                e_s = 0.5 * jnp.dot(
                    source, self.reg_builder.matvec_free(source, *bbox, scale=scale)
                )
                fit_score = -e_d - lambda_reg * e_s
            position_penalty = (
                self._position_likelihood_penalty_jax()
                if include_position and self._has_pos_penalty
                else None
            )

            if evidence_floor is not None:
                term_inputs = (
                    source_operator, op_data, bbox, reg_data, lambda_reg, d_lfull, log_lambda,
                )
                dtype_terms = [
                    fit_score, jnp.asarray(2.0 * jnp.pi), self.logdet_C,
                    d_lfull, lambda_reg, log_lambda, bbox[0],
                ]
                if position_penalty is not None:
                    dtype_terms.append(position_penalty)
                score_dtype = jnp.result_type(*dtype_terms)

                def score_unpruned(packed):
                    inputs, base_fit, pos_penalty = packed
                    ratio = self._slq_logdet(
                        *inputs[:-1],
                        prior_diagonal=self._prepared.slq_prior_diagonal,
                        log_lambda=inputs[-1],
                    )
                    score = (
                        base_fit
                        - 0.5 * ratio
                        - 0.5 * self.data_1d.size * jnp.log(2.0 * jnp.pi)
                        - 0.5 * self.logdet_C
                    )
                    if pos_penalty is not None:
                        score = score + pos_penalty
                    return score.astype(score_dtype)

                # Single dispatch: certified low proposals skip SLQ and yield
                # a constant penalty with zero derivative, while unpruned
                # proposals return the raw score so evidence_valid reflects
                # raw finiteness before invalid-evidence penalization.
                raw_score = _proposal_cond(
                    certified_low,
                    lambda _: jnp.full((), -1.0e10, dtype=score_dtype),
                    score_unpruned,
                    (term_inputs, fit_score, position_penalty),
                )
                raw_valid = solver_info.converged & jnp.isfinite(raw_score)
                evidence_valid = raw_valid & ~certified_low
                penalty = jnp.full_like(raw_score, -1.0e10)
                if position_penalty is not None:
                    primary_penalty = penalty + position_penalty
                    penalty = jnp.where(
                        ~solver_info.converged & jnp.isfinite(primary_penalty),
                        primary_penalty, penalty,
                    )
                log_evidence = penalize_invalid_evidence(
                    raw_score, certified_low | raw_valid, penalty,
                )
            else:
                log_evidence = fit_score
                if self.evidence_logdet == "block":
                    if self.has_lens_light:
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
                    if logdet_h is None:
                        logdet_h = self._regularization_logdet(bbox, scale, reg_blocks)
                    log_evidence = (
                        log_evidence - 0.5 * logdet_p
                        + 0.5 * n_source * log_lambda + 0.5 * logdet_h
                    )
                elif self.evidence_logdet == "overlap":
                    ratio = self._overlap_logdet(op_data, bbox, reg_data, lambda_reg)
                    if lens is not None:
                        schur_logdet, schur_solved = self._logdet_lens_schur(
                            source_operator, source_preconditioner, cross, lens_matrix, op_data, bbox,
                        )
                        ratio = ratio + schur_logdet
                    log_evidence = log_evidence - 0.5 * ratio
                else:
                    ratio = self._slq_logdet(
                        source_operator, op_data, bbox, reg_data, lambda_reg, d_lfull,
                        prior_diagonal=self._prepared.slq_prior_diagonal,
                        log_lambda=log_lambda,
                    )
                    if lens is not None:
                        schur_logdet, schur_solved = self._logdet_lens_schur(
                            source_operator, source_preconditioner, cross, lens_matrix, op_data, bbox,
                        )
                        ratio = ratio + schur_logdet
                    log_evidence = log_evidence - 0.5 * ratio
                log_evidence = (
                    log_evidence
                    - 0.5 * self.data_1d.size * jnp.log(2.0 * jnp.pi)
                    - 0.5 * self.logdet_C
                )
                if lens is not None:
                    log_evidence = (
                        log_evidence
                        - 0.5 * self.lens_light_regularization * jnp.sum(lens**2)
                        + 0.5 * self.n_lens_light * jnp.log(self.lens_light_regularization)
                    )
                evidence_valid = solver_info.converged & jnp.isfinite(log_evidence)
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
                        ~solver_info.converged & jnp.isfinite(primary_penalty),
                        primary_penalty, penalty,
                    )
                log_evidence = penalize_invalid_evidence(log_evidence, evidence_valid, penalty)

        # Preserve forward_model's failure contract for every reconstruction output.
        source = jnp.where(solver_info.converged, source, jnp.zeros_like(source))
        model = jnp.where(solver_info.converged, model, jnp.zeros_like(model))
        if lens is not None:
            lens = jnp.where(solver_info.converged, lens, jnp.zeros_like(lens))
        image = jnp.zeros(self.image_data.size, dtype=model.dtype)
        image = (
            image.at[self.sim_obj.flat_indices]
            .set(model)
            .reshape(self.image_data.shape)
        )
        result = InversionResult(log_evidence, image, source, lens, bbox, solver_info)
        if not return_details:
            return result
        return result, _EvaluationDetails(
            block_chols, reg_blocks, lambda_reg, model_source, model_lens,
            scale, evidence_valid, schur_solved, bbox,
        )

    def _log_evidence(self) -> Array:
        """Evidence with the selected curvature determinant approximation.

        Constrained solvers retain the unconstrained-style determinant terms;
        this is not the exact evidence of a truncated non-negative prior.
        """
        return self._evaluate(compute_evidence=True).log_evidence

    def _validate_evidence_floor(self, evidence_floor: Array | float) -> None:
        """Validate model compatibility and concrete scalar finiteness for ``evidence_floor``."""
        if (
            self.evidence_logdet != "slq"
            or self.reg_type != "second-order"
            or self.has_lens_light
        ):
            raise ValueError("evidence_floor requires source-only second-order SLQ")
        if isinstance(evidence_floor, jax.core.Tracer):
            if (
                evidence_floor.ndim != 0
                or evidence_floor.dtype == jnp.bool_
                or not (
                    jnp.issubdtype(evidence_floor.dtype, jnp.floating)
                    or jnp.issubdtype(evidence_floor.dtype, jnp.integer)
                )
            ):
                raise ValueError("evidence_floor must be finite")
            return
        if isinstance(evidence_floor, (bool, np.bool_)):
            raise ValueError("evidence_floor must be finite")
        floor_arr = np.asarray(evidence_floor)
        if floor_arr.ndim != 0 or floor_arr.dtype == np.bool_:
            raise ValueError("evidence_floor must be finite")
        try:
            is_real = bool(
                np.issubdtype(floor_arr.dtype, np.floating)
                or np.issubdtype(floor_arr.dtype, np.integer)
                or jnp.issubdtype(floor_arr.dtype, jnp.floating)
            )
        except TypeError:
            is_real = False
        if not is_real or not bool(np.isfinite(floor_arr)):
            raise ValueError("evidence_floor must be finite")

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
        diagnostics = evidence_diagnostics(
            diagnostics, self.evidence_logdet, details.evidence_valid,
            schur_solved=details.schur_solved,
        )
        if include_effective_dof:
            if self.has_lens_light:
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
                    reg_blocks = self.reg_builder.block_matrices(
                        *details.bbox, scale=details.scale, block_size=self.block_size,
                    )
                    block_chols, _ = self.sim_obj.build_block_diag_preconditioner(
                        self.noise_1d,
                        *details.bbox,
                        details.lambda_reg,
                        self.reg_builder,
                        block_size=self.block_size,
                        scale=details.scale,
                        noise_weights=self._prepared.noise_weights,
                        reg_blocks=reg_blocks,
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
