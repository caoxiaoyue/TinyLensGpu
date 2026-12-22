"""Bayesian evidence model for pixelized source inversions."""

# pyright: reportMissingImports=false

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cached_property
from typing import Dict, NamedTuple, Optional, Union

import caskade as ck
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array

from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFGrid
from TinyLensGpu.utils.lensing.unstructured import UnstructuredGrid
from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import (
    PixelizedLensSimulator,
    EPSILON_REG,
    validate_lens_light_regularization,
)
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel
from TinyLensGpu.utils.inversion.regularization import (
    FiniteDifferenceRegularization,
)
from TinyLensGpu.utils.linear_solver import fnnls_jax
from .inversion_result import InversionDiagnostics, InversionResult, result_bounds
from ._inversion_diagnostics import evidence_diagnostics, reconstruction_diagnostics
from TinyLensGpu.utils.fast_nnls import FastNNLSOptions, solve as solve_nnls
from TinyLensGpu.ForwardSimulation.LensImage._compact_psf import CompactPSF
from ._dense_nnls import refine_nnls
from ._inversion_score import penalize_invalid_evidence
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
from ._position_likelihood import resolve_position_likelihood_attrs, compute_position_penalty_jax


class DenseEvidenceTerms(NamedTuple):
    """Differentiable dense diagnostics in the same convention as InversionDiagnostics."""

    evidence_valid: Array
    source_regularization_energy: Array
    scaled_prior_logdet: Array
    scaled_curvature_logdet: Array


class _DensePrepared(NamedTuple):
    """Invariant design, source geometry and prior terms for one dense fit.

    The prior cache carries the matrix, its log determinant and the scale
    used to build it. Source brightness can be cached independently of the
    joint design and prior when only the lens-light bases or rho vary.
    """

    regularization: tuple | None = None
    design: tuple | None = None
    projected_brightness: Array | None = None
    source_stencil: tuple | None = None


def _modules_are_fixed(modules) -> bool:
    """An empty component list is fixed; otherwise every component must be."""
    return all(_is_fixed(module) for module in modules)


class PixelizedImageProbModel(ck.Module):
    """Evidence probability model for one pixelized source.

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
        Physical model accepted by :class:`PixelizedLensSimulator`.
    mask : array_like, optional
        Boolean mask where ``True`` pixels are excluded from the fit after PSF
        convolution. Lens light there can still reach fitted pixels.
    arc_mask : array_like, optional
        Fixed image-plane selection for automatic source grids and pre-PSF
        source light. True excludes a pixel. Defaults to mask; active pixels
        must be a nonempty subset of the fit. Does not mask lens light.
    nsub : int, optional
        Subsampling factor for image-plane ray-tracing (default: 1).
    position_likelihood : dict, optional
        Position likelihood constraint configuration. If provided, the
        log-evidence is penalized when the observed image-plane positions
        do not map back to a common source-plane position. Expected keys:
        ``positions`` (list of [x, y] pairs), ``threshold_arcsec``,
        and ``min_log_like``.
    solver_type : str, optional
        Linear solver for MAP source/lens-light amplitudes. ``"cholesky"``
        (default) uses unconstrained normal equations; ``"nnls"`` enforces
        non-negativity on both blocks via NNLS. The NNLS score uses the
        constrained solution with the same unconstrained Gaussian determinants as
        Cholesky. It does not integrate a truncated Gaussian. Unstructured
        joint fits require static unit-amplitude lens-light bases.
        ``"jaxnnls"`` retains the previous interior-point implementation.
    fast_nnls_options : FastNNLSOptions, optional
        Select auto (default), cuda or jax for ``nnls``. The CUDA path
        requires FP32. Use the scalar model call for profiled gradients.
    compact_psf, structured_prior : bool, optional
        Allow automatic fixed PSF and first-order prior acceleration for
        eligible NNLS fits. Set either to False to disable it.
    lens_light_regularization : float, optional
        Finite positive prior precision for each fitted lens-light intensity
        (default 1e-3), independent of the source regularization strength.
    evidence_mode : {"source_only", "joint"}, optional
        Both modes fit all amplitudes together. The default ``source_only``
        scores the joint residual but only source energy and determinants.
        ``joint`` includes the lens prior, energy and full curvature.
    fixed_source_grid : MixtureCDFGrid or UnstructuredGrid, optional
        Pass a reference inversion's ``result.source_grid`` to freeze both
        MixCDF axes and maps. Trial rays and luminosity weights still vary.
        For a fixed unstructured source, supply (x, y) nodes and optional
        positive physical areas. Both solvers support source-only and joint fits
        with either interpolation order and zero-order or explicitly selected
        first-order metric regularization.
        Only order-zero MLS guarantees nonnegative
        brightness from nonnegative coefficients.
        Mutually exclusive with ``fixed_source_bbox``.
    image_plane_anchors : array_like, optional
        Ordered (n_nodes, 2) image-plane (x, y) pairs. Each trial lens
        back-projects them to an unstructured source grid. To freeze a
        projection, pass its result.source_grid as fixed_source_grid instead.
        With neither input, unstructured fits place n_nodes anchors once
        by image-plane centroidal Voronoi relaxation on unmasked
        arc_mask pixels (the fitted pixels by default). The seed
        in UnstructuredConfig controls initialization. Noise, adapt_image,
        PSF halo and nsub do not affect explicit uniform placement.
    source_seed_weights : array_like, optional
        Nonnegative native pixel weights for custom placement.
    source_seed_image : array_like, optional
        Native brightness reference for brightness or SNR placement. Defaults
        to adapt_image. Does not change luminosity-weighted regularization.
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
        solver_type: str = "cholesky",
        lens_light_regularization: float = EPSILON_REG,
        fixed_source_bbox: tuple[float, float, float, float] | None = None,
        source_bbox_padding: float = 0.0,
        source_bbox_outlier_frac: float = 0.0,
        *,
        fixed_source_grid: MixtureCDFGrid | UnstructuredGrid | None = None,
        source_seed_image: Union[np.ndarray, Array, None] = None,
        source_seed_weights: Union[np.ndarray, Array, None] = None,
        image_plane_anchors: Union[np.ndarray, Array, None] = None,
        adapt_image: Union[np.ndarray, Array, None] = None,
        fast_nnls_options: FastNNLSOptions = FastNNLSOptions(),
        compact_psf: bool = True,
        structured_prior: bool = True,
        evidence_mode: str = "source_only",
    ) -> None:
        super().__init__("pixelized_image_prob_model")
        self._compact: CompactPSF | None
        self.fast_nnls_options: FastNNLSOptions
        if solver_type not in ("nnls", "jaxnnls", "cholesky"):
            raise ValueError(f"solver_type must be 'nnls', 'jaxnnls' or 'cholesky', got {solver_type}")
        if not isinstance(fast_nnls_options, FastNNLSOptions):
            raise TypeError("fast_nnls_options must be FastNNLSOptions")
        if type(compact_psf) is not bool or type(structured_prior) is not bool:
            raise TypeError("compact_psf and structured_prior must be bool")
        object.__setattr__(self, "fast_nnls_options", fast_nnls_options)
        self._structured_prior = structured_prior
        self._compact_psf = compact_psf
        self.solver_type = solver_type
        if evidence_mode not in ("source_only", "joint"):
            raise ValueError("evidence_mode must be 'source_only' or 'joint'.")
        self.evidence_mode = evidence_mode
        self.eps_reg = validate_lens_light_regularization(
            lens_light_regularization
        )
        # Remember host precision before JAX canonicalizes dtypes with x64 off.
        self._joint_input_fp64 = any(getattr(a, 'dtype', None) == np.float64
                                     for a in (image_data, noise_map, psf_kernel))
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
        self.sim_obj = PixelizedLensSimulator(
            self.phys_model, sim_config,
        )
        self._fixed_source_bbox = self.sim_obj.grid_builder.fixed_bounds(
            self._validate_fixed_source_bbox(fixed_source_bbox)
        )
        self.unmask = ~jnp.asarray(sim_config.mask, dtype=bool)
        self.data_1d = self.image_data[self.unmask]
        self.noise_1d = self.noise_map[self.unmask]
        if not jnp.all(jnp.isfinite(self.noise_1d)):
            raise ValueError("noise_map must be finite at fitted pixels")
        self.logdet_C = jnp.sum(jnp.log(self.noise_1d**2))
        self._adapt_brightness = prepare_adapt_image(
            adapt_image, self.image_data, self.noise_map, self.sim_obj,
            self.source_model.adaptive_reg_rho, self._fixed_source_bbox,
        )
        object.__setattr__(self, "_prepared", _DensePrepared())
        self._weighted_differences = (
            self.source_model.adaptive_reg_weighting_scheme == "derivative"
            and self.source_model.regularization_type != "zero-order"
            and self._adapt_brightness is not None
        )
        self.reg_type = self.source_model.regularization_type
        # Preserve the historical dense index-space fast path.
        self.reg_builder = None
        if self.source_model.regularization_geometry == "pixel" and not self._weighted_differences:
            self.reg_builder = FiniteDifferenceRegularization(
                int(self.source_model.n), self.reg_type, adaptive_reg_weighting_scheme="node"
            )
            self.reg_builder._prepare_dense_operators()

        # Lens-light configuration
        self.n_lens_light = self.sim_obj.n_lens_light
        self.has_lens_light = self.sim_obj.has_lens_light

        self._pos_px, self._pos_py, self._pos_thr, self._pos_minl, self._has_pos_penalty = \
            resolve_position_likelihood_attrs(position_likelihood)
        object.__setattr__(self, "_cached_source_bbox", None)
        self._store_fixed_grid_cache()
        compact = None
        if compact_psf and self._profile_nnls and self._prepared.design is None:
            compact = CompactPSF.prepare(self.sim_obj)
        object.__setattr__(self, "_compact", compact)
        projection = None
        if compact is not None and self._adapt_brightness is None:
            from TinyLensGpu.ForwardSimulation.LensImage._ordered import prepare
            projection = prepare(self.sim_obj, compact)
        object.__setattr__(self, '_ordered_projection', projection)
        initial = None
        if getattr(self.source_model, "unstructured_config", None) is not None:
            if all(param.value is not None for param in self.get_dynamic_params()):
                initial = self.grid_diagnostics()
        object.__setattr__(self, "initial_grid_diagnostics", initial)

    @property
    def _profile_nnls(self):
        # Scattered grids retain their strict complementarity test.
        return self.solver_type == "nnls" and getattr(self.source_model, "unstructured_config", None) is None

    def nnls_settings(self):
        """Requested constructor settings shared by stage and replay records."""
        return dict(
            fast_nnls_options=asdict(self.fast_nnls_options),
            compact_psf=self._compact_psf,
            structured_prior=self._structured_prior,
        )

    @ck.forward
    def grid_diagnostics(self):
        """Check scattered interpolation at a proposal without solving.

        initial_grid_diagnostics holds the setup check when all initial
        parameters are available. Preflight the intended mass range before
        sampling. Increase max_neighbors for ray overflow and
        max_reg_neighbors for regularization or KDE overflow.
        """
        if getattr(self.source_model, "unstructured_config", None) is None:
            return None
        return self.sim_obj.grid_diagnostics(self._inversion_source_bbox())

    @staticmethod
    def _validate_fixed_source_bbox(
        fixed_source_bbox: tuple[float, float, float, float] | None,
    ) -> tuple[Array, Array, Array, Array] | None:
        """Accept a square source bbox or reject it before any solve."""
        if fixed_source_bbox is None:
            return None
        if len(fixed_source_bbox) != 4:
            raise ValueError(
                "fixed_source_bbox must be a 4-tuple "
                "(xmin, xmax, ymin, ymax)."
            )
        xmin_b, xmax_b, ymin_b, ymax_b = (
            jnp.asarray(v, dtype=jnp.result_type(v, jnp.float32)) for v in fixed_source_bbox
        )
        bbox = (xmin_b, xmax_b, ymin_b, ymax_b)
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
        """Return current dynamic-parameter values (``"flat"`` mode returns a JAX array)."""
        if mode == "flat":
            return jnp.asarray([jnp.asarray(param.value) for param in self.get_dynamic_params()])
        return super().get_values(mode)

    @property
    def source_model(self):
        """Return the single pixelized source configuration."""
        return self.phys_model.source_light[0]

    def infer_source_bbox(self) -> tuple[float, float, float, float]:
        """Return the source extent implied by the current model.

        A model constructed with ``fixed_source_bbox`` reports that grid.
        Otherwise the bbox is inferred from the current seed rays, using the
        simulator's padding and outlier fraction.
        """
        if self._fixed_source_bbox is not None:
            values = self._fixed_source_bbox
        else:
            beta_x_seed, beta_y_seed = self.sim_obj.ray_trace_seed()
            values = self.sim_obj.infer_source_bbox(beta_x_seed, beta_y_seed)
        xmin, xmax, ymin, ymax = values
        return (
            float(np.asarray(xmin)),
            float(np.asarray(xmax)),
            float(np.asarray(ymin)),
            float(np.asarray(ymax)),
        )

    def _inversion_source_bbox(self) -> tuple:
        """Return the source bbox for this evaluation.

        A fixed or fixed-mass-cached bbox is used as stored. An inferred bbox
        remains differentiable with respect to the lens-mass parameters.
        """
        if self._cached_source_bbox is not None:
            return self._cached_source_bbox
        beta_x_seed, beta_y_seed = self.sim_obj.ray_trace_seed()
        bbox = self.sim_obj.infer_source_bbox(beta_x_seed, beta_y_seed)
        return self.sim_obj.grid_builder.with_geometry(bbox, beta_x_seed, beta_y_seed)

    def _store_fixed_grid_cache(self) -> None:
        """Prepare terms whose geometry, bases and strength dependencies are fixed."""
        mass_fixed = _modules_are_fixed(self.phys_model.lens_mass)
        bbox = self._fixed_source_bbox
        if bbox is None and mass_fixed:
            with ck.ActiveContext(self):
                beta_x_seed, beta_y_seed = self.sim_obj.ray_trace_seed()
                inferred = self.sim_obj.infer_source_bbox(beta_x_seed, beta_y_seed)
            if is_concrete_finite_bbox(inferred):
                bbox = self.sim_obj.grid_builder.with_geometry(inferred, beta_x_seed, beta_y_seed)
        object.__setattr__(self, "_cached_source_bbox", bbox)
        if bbox is None:
            return

        regularization = None
        design = source_stencil = projected_brightness = None
        with ck.ActiveContext(self):
            if mass_fixed and self._adapt_brightness is not None:
                source_stencil = self.sim_obj.source_stencil(bbox)
                projected_brightness = self._project_reference(source_stencil, bbox)
            if not self._weighted_differences:
                regularization = self._build_cached_regularization(bbox, scale=None)
            elif mass_fixed and _is_fixed(self.source_model.adaptive_reg_rho):
                scale = adaptive_reg_scale(
                    projected_brightness, self.source_model.adaptive_reg_rho,
                    envelope=self.source_model.adaptive_reg_envelope,
                )
                regularization = self._build_cached_regularization(bbox, scale)
            if mass_fixed and _modules_are_fixed(self.phys_model.lens_light):
                matrix, _ = self.sim_obj.design_matrix(
                    source_bbox=bbox, _source_stencil=source_stencil,
                )
                design = self._normal_terms(matrix)
        object.__setattr__(
            self, "_prepared",
            _DensePrepared(regularization, design, projected_brightness, source_stencil),
        )

    def _bbox_matches_cached(self, source_bbox) -> bool:
        """Return whether ``source_bbox`` matches the cached grid."""
        cached = self._cached_source_bbox
        if cached is None or source_bbox is None:
            return False
        if source_bbox is cached:
            return True
        # Equal bounds alone cannot identify a MixCDF map.
        if hasattr(cached, "grid") or hasattr(source_bbox, "grid"):
            return False
        try:
            stored = np.asarray([np.asarray(value) for value in cached])
            offered = np.asarray(
                [np.asarray(value) for value in source_bbox], dtype=stored.dtype,
            )
        except (TypeError, ValueError):
            return False
        return bool(np.array_equal(offered, stored))

    def _matched_regularization(self, source_bbox):
        """Return the stored regularizer when ``source_bbox`` matches the cached grid."""
        if self._prepared.regularization is None or not self._bbox_matches_cached(source_bbox):
            return None
        return self._prepared.regularization

    def _project_reference(self, stencil, bbox) -> Array:
        weights, indices, _ = stencil
        return project_adapt_image(self.sim_obj, self._adapt_brightness, bbox, weights, indices)

    def _get_reg_scale(self, source_bbox=None, source_stencil=None) -> Array | None:
        """Compute the scale from fixed brightness or this proposal's stencil."""
        projected_brightness = self._prepared.projected_brightness
        if self._adapt_brightness is not None:
            if source_bbox is None:
                source_bbox = self._cached_source_bbox
            if projected_brightness is None or not self._bbox_matches_cached(source_bbox):
                if source_stencil is None:
                    source_stencil = self.sim_obj.source_stencil(source_bbox)
                projected_brightness = self._project_reference(source_stencil, source_bbox)
        return adaptive_reg_scale(
            projected_brightness,
            self.source_model.adaptive_reg_rho,
            envelope=self.source_model.adaptive_reg_envelope,
        )

    def _build_cached_regularization(self, source_bbox, scale) -> tuple[Array, Array, Array | None]:
        """Build invariant precision, log determinant and the scale they used."""
        matrix = self._scaled_precision(source_bbox, scale)
        sign, logdet = jnp.linalg.slogdet(matrix)
        return matrix, jnp.where(sign > 0.0, logdet, -jnp.inf), scale

    def _normal_terms(self, design_matrix: Array) -> tuple[Array, Array, Array]:
        """Return the design matrix and the data-only normal-equation terms."""
        if self._joint_requested:
            return design_matrix, None, None
        weighted = design_matrix / self.noise_1d[:, None]
        # Preserve float32 inputs on tensor cores when forming normal equations.
        with jax.default_matmul_precision("highest"):
            gram = weighted.T @ weighted
            rhs = weighted.T @ (self.data_1d / self.noise_1d)
        return design_matrix, gram, rhs

    def _design_terms(self, source_bbox) -> tuple[Array, Array, Array, tuple | None]:
        """Return the data normal equations and any shared proposal stencil."""
        if self._compact is not None and self._profile_nnls:
            return self._compact.design(self, source_bbox)
        cached_grid = self._bbox_matches_cached(source_bbox)
        if self._prepared.design is not None and cached_grid:
            cached = self._prepared.design
            if cached[1] is None and not self._joint_requested:
                return *self._normal_terms(cached[0]), None
            return *cached, None
        source_stencil = self._prepared.source_stencil if cached_grid else None
        if self._adapt_brightness is not None and source_stencil is None:
            source_stencil = self.sim_obj.source_stencil(source_bbox)
        design_matrix, _ = self.sim_obj.design_matrix(
            source_bbox=source_bbox, _source_stencil=source_stencil,
        )
        return *self._normal_terms(design_matrix), source_stencil

    @property
    def _joint_requested(self):
        options = self.fast_nnls_options
        if self.solver_type != 'nnls' or options.algorithm == 'standard':
            return False
        if not self.has_lens_light and options.algorithm == 'auto':
            return False
        params = (p.value for p in self.get_dynamic_params())
        dtype = jnp.result_type(self.image_data, self.noise_map, self.sim_obj.psf_kernel,
                                *(p for p in params if p is not None))
        if self._joint_input_fp64:
            dtype = jnp.float64
        return options.use_joint(dtype, self.sim_obj.n_source_pixels, self.n_lens_light,
                                 structured=self._profile_nnls, pixels=self.data_1d.size)

    # Solver selection can change after a fixed design was cached. Keep these
    # static helpers lazy and independent of the initial solver choice.
    @cached_property
    def _precise_light(self):
        from TinyLensGpu.ForwardSimulation.LensImage._gaussian_basis import for_simulator
        return for_simulator(self.sim_obj)

    @cached_property
    def _pure_gaussian(self):
        from TinyLensGpu.PhysicalModel import GaussianEllipse
        return all(type(light) is GaussianEllipse for light in self.phys_model.lens_light)

    @cached_property
    def _norm_words(self):
        sigma = np.asarray(self.noise_1d, dtype=float)
        norm = -np.log(sigma).sum() - 0.5 * sigma.size * np.log(2*np.pi)
        high = np.float32(norm)
        return high, np.float32(norm - float(high))

    def _joint_design(self, bbox):
        design, _, _, stencil = self._design_terms(bbox)
        low = None
        if self._precise_light is not None:
            design, low = self._precise_light(design)
        return design, low, stencil

    def _joint_evaluation(self, include_position, details):
        from TinyLensGpu.utils.fast_nnls import joint

        n = self.sim_obj.n_source_pixels
        bbox = self._inversion_source_bbox()
        design, low, stencil = self._joint_design(bbox)
        reg, scale = self._base_regularization_terms(bbox, source_stencil=stencil)
        w, scale_ok = safe_inv_scale(scale)
        scaled = design if w is None else design.at[:, :n].multiply(w)
        log_lam = jnp.asarray(self.source_model.log_lambda_reg.value)
        lam = jnp.exp(log_lam)
        x, score, info, penalty, prior, ld = joint.fit(
            scaled, reg, lam, log_lam, self.data_1d, self.noise_1d, self.eps_reg,
            self._evidence_logdet(bbox, reg), self._norm_words, low,
            portable=self.fast_nnls_options.backend == self.fast_nnls_options.algorithm == 'auto',
            source_only=self.evidence_mode == "source_only",
            paired=self._pure_gaussian and low is not None and self.n_lens_light % 2 == 0,
        )
        if include_position and self._has_pos_penalty:
            score += self._position_likelihood_penalty_jax()
        rho = self.source_model.adaptive_reg_rho
        rho = jnp.asarray(getattr(rho, 'value', rho))
        valid = (info.converged & source_grid_valid(bbox) & scale_ok
                 & jnp.isfinite(score) & jnp.isfinite(rho) & (rho >= 0))
        score = jnp.where(valid, score, -jnp.inf)
        src = x[:n] if w is None else w * x[:n]
        lens = x[n:]
        result = InversionResult(score, self._image_from_active(scaled @ x), src,
                                 lens, result_bounds(bbox, self.source_model), info)
        if not details:
            return result
        light_energy = self.eps_reg * (lens @ lens) if self.evidence_mode == "joint" else 0.0
        terms = DenseEvidenceTerms(valid, penalty - light_energy, prior, ld)
        return result, (design, reg, lam, None, None, scale, light_energy, terms)

    def _solve_source(
        self,
        design_matrix: Array,
        reg_matrix: Array,
        lambda_reg: Array,
        *,
        gram: Array | None = None,
        rhs: Array | None = None,
        scale: Array | None = None,
        return_z: bool = False,
    ) -> tuple:
        """Solve for MAP source and lens-light pixels in ``z = D s`` coordinates.

        When ``scale`` is supplied, transforms ``gram`` and ``rhs`` into
        ``z``-space with ``w = 1 / scale``, solves against ``reg_matrix`` (the
        transformed unit-strength precision), and recovers physical ``s = w * z`` while
        returning the ``z``-space ``chol`` and ``curvature``.
        """
        n_source = self.sim_obj.n_source_pixels
        if gram is None or rhs is None:
            _, gram, rhs = self._normal_terms(design_matrix)
        curvature, rhs_work, w = self._normal_system(gram, rhs, reg_matrix, lambda_reg, scale)
        solver_info = None
        if self.solver_type == "nnls":
            linear_z, chol, info = solve_nnls(curvature, rhs_work, self.fast_nnls_options)
            linear_z = jnp.where(info.converged, linear_z, jnp.nan)
            # Structured InversionResult has no solver_info. A failed solve
            # propagates nonfinite pixels into the shared evidence guard.
        else:
            chol = jnp.linalg.cholesky(curvature)
            if self.solver_type == "jaxnnls":
                x_aug = jsl.solve_triangular(chol, rhs_work, lower=True)
                linear_z, _ = fnnls_jax(chol.T, x_aug)
            else:
                linear_z = jsl.cho_solve((chol, True), rhs_work)
        if self.solver_type != "cholesky" and getattr(self.source_model, "unstructured_config", None) is not None:
            linear_z, solver_info = refine_nnls(curvature, rhs_work, linear_z)
            linear_z = penalize_invalid_evidence(linear_z, solver_info.gradient_valid, linear_z)
        linear_params = linear_z if w is None else w * linear_z
        if return_z:
            return linear_params, chol, curvature, linear_z[:n_source], solver_info
        return linear_params, chol, curvature

    def _normal_system(self, gram, rhs, reg_matrix, lambda_reg, scale):
        """Assemble the same scaled SPD system for reconstruction and profiling."""
        n_source = self.sim_obj.n_source_pixels
        n_total = rhs.size
        w_tilde = None
        dtype = jnp.result_type(
            gram, reg_matrix, *((scale,) if scale is not None else ()),
        )
        gram_work = gram.astype(dtype)
        rhs_work = rhs.astype(dtype)
        reg_work = reg_matrix.astype(dtype)
        w_s, _ = safe_inv_scale(scale)
        if w_s is not None:
            w_s = w_s.astype(dtype)
            if self.has_lens_light:
                w_tilde = jnp.concatenate([
                    w_s, jnp.ones(n_total - n_source, dtype=dtype),
                ])
            else:
                w_tilde = w_s
            gram_work = (w_tilde[:, None] * gram_work) * w_tilde[None, :]
            rhs_work = w_tilde * rhs_work

        curvature = gram_work.at[:n_source, :n_source].add(lambda_reg * reg_work)

        # Add lens-light Tikhonov regularization (eps * I) if present
        if self.has_lens_light:
            lens_light_block = jnp.eye(n_total - n_source, dtype=curvature.dtype) * self.eps_reg
            curvature = curvature.at[n_source:, n_source:].add(lens_light_block)

        return curvature, rhs_work, w_tilde

    def _image_from_active(self, values: Array) -> Array:
        """Scatter active pixels into the masked observation image."""
        image = jnp.zeros(self.image_data.size, dtype=values.dtype)
        return image.at[self.sim_obj.flat_indices].set(values).reshape(self.image_data.shape)

    # Batched Jacobians turn even matrix-vector products into tensor-core
    # contractions. Preserve full input precision in the dense reference.
    @jax.default_matmul_precision("highest")
    def _evaluate(
        self, *, compute_evidence: bool, include_position: bool = False,
        return_details: bool = False,
    ) -> InversionResult | tuple[InversionResult, tuple]:
        """Prepare, solve and reconstruct once; optionally compute exact determinant terms."""
        if self._joint_requested:
            return self._joint_evaluation(include_position, return_details)
        log_lambda_reg = jnp.asarray(self.source_model.log_lambda_reg.value)
        lambda_reg = jnp.exp(log_lambda_reg)
        source_bbox = self._inversion_source_bbox()
        design_matrix, gram, rhs, source_stencil = self._design_terms(source_bbox)
        scaled_precision, scale = self._base_regularization_terms(
            source_bbox, source_stencil=source_stencil,
        )
        solved = self._solve_source(
            design_matrix, scaled_precision, lambda_reg, gram=gram, rhs=rhs, scale=scale,
            return_z=True,
        )
        n_source = self.sim_obj.n_source_pixels
        solver_info = None
        if len(solved) == 5:
            linear_params, chol, curvature, z_pixels, solver_info = solved
        else:
            linear_params, chol, curvature = solved
            s_raw = linear_params[:n_source]
            z_pixels = s_raw if scale is None else scale.astype(s_raw.dtype) * s_raw
        source_pixels = linear_params[:n_source]
        lens_amplitudes = linear_params[n_source:] if self.has_lens_light else None
        model_1d = design_matrix @ linear_params
        log_evidence = evidence_valid = None
        if compute_evidence or return_details:
            resid = self.data_1d - model_1d
            e_d = 0.5 * jnp.sum((resid / self.noise_1d) ** 2)
            e_s = 0.5 * jnp.dot(z_pixels, scaled_precision.astype(z_pixels.dtype) @ z_pixels)
            # Source columns come first: the leading Cholesky block already
            # factors the source principal matrix, not a Schur complement.
            diagonal = jnp.diag(chol)
            if self.evidence_mode == "source_only":
                diagonal = diagonal[:n_source]
            logdet_a = 2.0 * jnp.sum(jnp.log(diagonal))
            lens_energy = 0.0
            if lens_amplitudes is not None and self.evidence_mode == "joint":
                lens_energy = self.eps_reg * jnp.sum(lens_amplitudes ** 2)
            penalty_energy = lambda_reg * e_s + 0.5 * lens_energy
            fit_valid = jnp.all(jnp.isfinite(linear_params)) & jnp.all(jnp.isfinite(model_1d))
            if solver_info is not None:
                fit_valid &= solver_info.converged
            log_evidence, evidence_valid, prior_logdet = self._finish_evidence(
                -e_d - penalty_energy - 0.5 * logdet_a, fit_valid, source_bbox,
                scale, scaled_precision, log_lambda_reg, include_position,
            )
            if solver_info is not None:
                # Keep the score at active-set transitions but reject its tangent.
                log_evidence = penalize_invalid_evidence(
                    log_evidence, solver_info.gradient_valid, log_evidence,
                )
        result = InversionResult(
            log_evidence, self._image_from_active(model_1d), source_pixels,
            lens_amplitudes, result_bounds(source_bbox, self.source_model), solver_info,
        )
        if return_details:
            return result, (
                design_matrix, scaled_precision, lambda_reg, chol, curvature, scale,
                lens_energy, DenseEvidenceTerms(evidence_valid, 2 * lambda_reg * e_s, prior_logdet, logdet_a),
            )
        return result

    def _finish_evidence(self, fit, fit_valid, bbox, scale, reg, log_lam, include_position):
        """Shared prior normalization and invalid-proposal semantics."""
        prior = self._evidence_logdet(bbox, reg) + self.sim_obj.n_source_pixels * log_lam
        if self.has_lens_light and self.evidence_mode == "joint":
            prior += self.n_lens_light * jnp.log(self.eps_reg)
        score = (
            fit + 0.5 * prior - 0.5 * self.data_1d.size * jnp.log(2.0 * jnp.pi)
            - 0.5 * self.logdet_C
        )
        rho_param = self.source_model.adaptive_reg_rho
        rho = jnp.asarray(getattr(rho_param, "value", rho_param))
        primary = (
            fit_valid & source_grid_valid(bbox) & safe_inv_scale(scale)[1]
            & jnp.isfinite(rho) & (rho >= 0)
        )
        valid = primary & jnp.isfinite(score)
        penalty = jnp.full_like(score, -1.0e10)
        if include_position and self._has_pos_penalty:
            pos = self._position_likelihood_penalty_jax()
            score += pos
            valid &= jnp.isfinite(score)
            penalty = jnp.where(~primary & jnp.isfinite(penalty + pos), penalty + pos, penalty)
        return penalize_invalid_evidence(score, valid, penalty), valid, prior

    def _log_evidence(self) -> Array:
        """Return dense evidence before the optional position penalty."""
        return self._evaluate(compute_evidence=True).log_evidence

    def _regularization_from_builder(
        self, source_bbox: tuple, scale: Array | None = None,
    ) -> Array:
        """Build one regularization matrix without reading or writing the cache."""
        dtype = jnp.result_type(
            self.image_data, *source_bbox, *((scale,) if scale is not None else ()),
        )
        source = self.source_model
        if isinstance(getattr(source_bbox, "grid", None), UnstructuredGrid):
            prior = scattered_prior(source, source_bbox.grid, scale, dtype=dtype)
            if source.regularization_type == "zero-order":
                return jnp.diag(prior.diagonal)
            return prior.matrix().astype(dtype)
        if self.reg_builder is not None:
            return self.reg_builder.matrix(scale=scale, dtype=dtype)
        prior = unit_source_prior(source, source_bbox, scale)
        return prior.matrix(dtype=dtype)

    def _scaled_precision(self, source_bbox, scale):
        """Unit-strength D⁻¹ R D⁻¹. Node factors cancel before assembly."""
        if not self._weighted_differences:
            return self._regularization_from_builder(source_bbox)
        physical = self._regularization_from_builder(source_bbox, scale)
        w, _ = safe_inv_scale(scale)
        return w[:, None] * physical * w[None, :]

    def _evidence_logdet(self, source_bbox, reg_matrix: Array) -> Array:
        """Return the regularization log determinant added to the evidence.

        Reuse the scaled determinant only when the entire precision is fixed.
        """
        cached = self._matched_regularization(source_bbox)
        if cached is not None:
            return cached[1]
        if (
            self._profile_nnls and self._structured_prior
            and self.reg_type == "first-order"
        ):
            from ._structured_prior import first_order_prior32

            return self.fast_nnls_options.dispatch(
                first_order_prior32, reg_matrix, size=reg_matrix.shape[0] + (0 if self._joint_requested else self.n_lens_light),
            )
        sign, logdet = jnp.linalg.slogdet(reg_matrix)
        return jnp.where(sign > 0.0, logdet, -jnp.inf)

    def _base_regularization_terms(
        self, source_bbox, *, source_stencil=None,
    ) -> tuple[Array, Array | None]:
        """Return unit-strength precision in solve coordinates and physical scale."""
        cached = self._matched_regularization(source_bbox)
        if cached is not None and cached[2] is not None:
            return cached[0], cached[2]
        scale = self._get_reg_scale(source_bbox, source_stencil)
        matrix = cached[0] if cached is not None else self._scaled_precision(source_bbox, scale)
        return matrix, scale

    def _regularization_terms(self, source_bbox, *, source_stencil=None, scale=None):
        """Return unit-strength physical precision and amplitude scale."""
        if scale is None:
            matrix, scale = self._base_regularization_terms(
                source_bbox, source_stencil=source_stencil,
            )
        elif self._weighted_differences:
            return self._regularization_from_builder(source_bbox, scale), scale
        else:
            cached = self._matched_regularization(source_bbox)
            matrix = cached[0] if cached is not None else self._scaled_precision(source_bbox, scale)
        if scale is None:
            return matrix, None
        physical = scale[:, None] * matrix * scale[None, :]
        return 0.5 * (physical + physical.T), scale

    def _regularization_matrix(self, source_bbox: tuple, scale: Array | None = None) -> Array:
        """Return the physical unit-strength regularization on ``source_bbox``."""
        return self._regularization_terms(source_bbox, scale=scale)[0]

    @ck.forward
    def evaluate(self) -> InversionResult:
        """Return evidence and reconstructions from one solve, including position constraints."""
        return self._evaluate(compute_evidence=True, include_position=True)

    @ck.forward
    def evaluate_with_evidence_terms(self) -> tuple[InversionResult, DenseEvidenceTerms]:
        """Return the fit and JAX arrays for differentiation through the dense solve.

        The source energy is the full quadratic form. Both scaled log
        determinants include strength. Reject trials with false evidence_valid
        before using raw terms or gradients, which may be nonfinite.
        For unstructured NNLS also check result.solver_info.gradient_valid
        before differentiating raw terms or reconstructions. The scalar score
        retains its value but returns NaN derivatives at unstable active sets.
        """
        result, details = self._evaluate(
            compute_evidence=True, include_position=True, return_details=True,
        )
        return result, details[-1]

    @ck.forward
    def evaluate_with_diagnostics(
        self,
        *,
        include_effective_dof: bool = False,
        include_components: bool = False,
    ) -> tuple[InversionResult, InversionDiagnostics]:
        """Return the inversion result plus host-side diagnostics from one solve.

        Shares ``evaluate``'s evidence and position-penalty convention.
        ``include_effective_dof`` fills the dense-curvature effective
        parameter statistics; ``include_components`` projects source and
        lens-light contributions back onto the image. Unrequested fields stay
        ``None``. Invalid reconstructions set ``valid=False`` with a reason
        instead of raising.
        """
        result, details = self._evaluate(
            compute_evidence=True, include_position=True, return_details=True,
        )
        (design_matrix, scaled_precision, lambda_reg, chol, curvature, scale,
         lens_energy, terms) = details
        evidence_valid, energy, prior_logdet, curvature_logdet = terms
        diagnostics = evidence_diagnostics(
            reconstruction_diagnostics(self, result, scale), "exact", evidence_valid,
        )
        if not 0 <= diagnostics.adaptive_reg_rho < np.inf:
            diagnostics = replace(
                diagnostics,
                evidence_invalid_reason="adaptive_reg_rho must be finite and non-negative.",
            )
        n_source = self.sim_obj.n_source_pixels
        diagnostics = replace(
            diagnostics,
            evidence_mode=self.evidence_mode,
            source_regularization_energy=float(energy),
            gradient_valid=(
                bool(evidence_valid & result.solver_info.gradient_valid)
                if result.solver_info is not None else None
            ),
            evidence_approximation=(
                "unconstrained_curvature" if self.solver_type != "cholesky" else None
            ),
            lens_light_regularization_energy=float(lens_energy),
            scaled_prior_logdet=float(prior_logdet),
            scaled_curvature_logdet=float(curvature_logdet),
        )
        if include_effective_dof:
            if diagnostics.valid and curvature is None:
                # Optional host diagnostic only. Never promote a rounded Gram.
                matrix = np.asarray(design_matrix, float) / np.asarray(self.noise_1d, float)[:, None]
                if scale is not None:
                    matrix[:, :n_source] /= np.asarray(scale, float)
                h = matrix.T @ matrix
                h[:n_source, :n_source] += float(lambda_reg) * np.asarray(scaled_precision, float)
                h[n_source:, n_source:] += self.eps_reg * np.eye(self.n_lens_light)
                effective = len(h) - float(lambda_reg) * np.trace(
                    np.linalg.inv(h)[:n_source, :n_source] @ np.asarray(scaled_precision, float)
                )
                dof = len(matrix) - effective
                diagnostics = replace(diagnostics, effective_parameters=effective, residual_dof=dof,
                                      reduced_chi2=diagnostics.chi2 / dof if dof > 0 else 0.0,
                                      effective_dof_method='dense_curvature')
            elif diagnostics.valid:
                reg_full = jnp.zeros_like(curvature).at[:n_source, :n_source].set(
                    scaled_precision.astype(curvature.dtype)
                )
                inv_f = jsl.cho_solve(
                    (chol, True), jnp.eye(curvature.shape[0], dtype=curvature.dtype)
                )
                effective = float(jnp.trace(inv_f @ (curvature - lambda_reg * reg_full)))
                dof = int(self.data_1d.size) - effective
                diagnostics = replace(
                    diagnostics,
                    effective_parameters=effective,
                    residual_dof=dof,
                    reduced_chi2=diagnostics.chi2 / dof if dof > 0 else 0.0,
                    effective_dof_method="dense_curvature",
                )
            else:
                diagnostics = replace(
                    diagnostics,
                    effective_dof_reason=diagnostics.invalid_reason,
                )
        if include_components:
            source_1d = design_matrix[:, :n_source] @ result.source_pixels
            lens_1d = (
                design_matrix[:, n_source:] @ result.lens_amplitudes
                if self.has_lens_light
                else jnp.zeros_like(source_1d)
            )
            diagnostics = replace(
                diagnostics,
                source_image=self._image_from_active(source_1d),
                lens_light_image=self._image_from_active(lens_1d),
            )
        return result, diagnostics

    @ck.forward
    def forward_model(self, *, return_source: bool = False, return_components: bool = False):
        """Solve linear params and return the reconstructed model image.

        Parameters
        ----------
        return_source : bool, optional
            If ``True``, return ``(model_image, source_pixels)``.
        return_components : bool, optional
            If ``True`` and lens_light is present, return
            ``(model_image, source_pixels, lens_amplitudes)``.

        Returns
        -------
        Array or tuple
            Model image, optionally with source pixels and lens light.
        """
        result = self._evaluate(compute_evidence=False)
        if return_components and self.has_lens_light:
            return result.model_image, result.source_pixels, result.lens_amplitudes
        if return_source:
            return result.model_image, result.source_pixels
        return result.model_image

    def reconstruct_component_images(
        self, source_pixels: Array, lens_light_intensities: Array | None,
    ) -> tuple[Array, Array, tuple[Array, Array, Array, Array]]:
        """Reconstruct masked 2D source/lens images at the current physical parameters.

        Use the same parameter context and source grid as the inversion.
        This method reuses a cached design matrix where available and performs
        no linear solve or evidence evaluation. With no lens light, pass None
        or an empty vector; the lens image is zero.
        """
        if self.has_lens_light and lens_light_intensities is None:
            raise ValueError("lens_light_intensities is required when lens_light is present")
        bbox = self._inversion_source_bbox()
        if self._joint_requested:
            design_matrix, _, _ = self._joint_design(bbox)
        elif self._prepared.design is not None and self._bbox_matches_cached(bbox):
            design_matrix = self._prepared.design[0]
        else:
            stencil = self._prepared.source_stencil if self._bbox_matches_cached(bbox) else None
            design_matrix, _ = self.sim_obj.design_matrix(
                source_bbox=bbox, _source_stencil=stencil,
            )
        n_source = self.sim_obj.n_source_pixels
        source_1d = design_matrix[:, :n_source] @ jnp.asarray(source_pixels)
        lens_1d = (
            design_matrix[:, n_source:] @ jnp.asarray(lens_light_intensities)
            if self.has_lens_light else jnp.zeros_like(source_1d)
        )
        return self._image_from_active(source_1d), self._image_from_active(lens_1d), bbox

    @ck.forward
    @jax.default_matmul_precision("highest")
    def __call__(self):
        """Return scalar evidence, profiling out structured NNLS amplitudes."""
        # The joint envelope derivative assumes the scored energy equals the
        # minimized one. Omitting lens energy requires the solution tangent.
        if (not self._profile_nnls or self._joint_requested
                or (self.has_lens_light and self.evidence_mode == "source_only")):
            return self.evaluate().log_evidence
        from TinyLensGpu.utils.fast_nnls.profile_ad import fit_score

        log_lam = jnp.asarray(self.source_model.log_lambda_reg.value)
        lam = jnp.exp(log_lam)
        bbox = self._inversion_source_bbox()
        design, gram, rhs, stencil = self._design_terms(bbox)
        reg, scale = self._base_regularization_terms(bbox, source_stencil=stencil)
        h, b, w = self._normal_system(gram, rhs, reg, lam, scale)
        fit, valid = self.fast_nnls_options.dispatch(
            fit_score, h, b, design, self.data_1d, self.noise_1d, w, reg, lam,
            self.eps_reg, size=b.size,
        )
        return self._finish_evidence(fit, valid, bbox, scale, reg, log_lam, True)[0]

    @ck.forward
    @jax.default_matmul_precision('highest')
    def sampling_terms(self):
        """Return split imaging score and position separately for CPU samplers."""
        if not self._joint_requested:
            return self()
        from TinyLensGpu.Inference.build_likelihood import SamplingWords
        result = self._joint_evaluation(False, False)
        info = result.solver_info
        pos = self._position_likelihood_penalty_jax() if self._has_pos_penalty else jnp.zeros_like(result.log_evidence)
        return SamplingWords(result.log_evidence, info.correction, pos, info.converged, info.retry)

    def _position_likelihood_penalty_jax(self) -> Array:
        """Compute position-likelihood penalty via shared utility (see ``_position_likelihood``)."""
        return compute_position_penalty_jax(
            self.phys_model, self._pos_px, self._pos_py, self._pos_thr, self._pos_minl,
        )

    def likelihood(self, debug: bool = True) -> float:
        """Return the current log evidence as a Python float."""
        return float(np.asarray(self.__call__()))


__all__ = ["PixelizedImageProbModel", "InversionResult", "DenseEvidenceTerms"]
