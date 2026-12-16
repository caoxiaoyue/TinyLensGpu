"""Pixelized source-plane light model."""

# pyright: reportMissingImports=false

from __future__ import annotations

from dataclasses import asdict
from numbers import Integral

import caskade as ck
import jax
import jax.numpy as jnp
from jax import Array

from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.utils.inversion.metric_energy import (
    SourceRegularization,
    validate_source_prior,
)
from TinyLensGpu.utils.inversion.regularization import (
    _source_template_scale_from_normalized,
    VALID_REGULARIZATION_TYPES,
    validate_adaptive_reg_envelope,
)
from TinyLensGpu.utils.lensing.mixture_cdf import (
    MixtureCDFBounds,
    MixtureCDFConfig,
    MixtureCDFGrid,
)
from TinyLensGpu.utils.lensing.unstructured import UnstructuredConfig
from TinyLensGpu.utils.lensing.mapping import (
    UniformSourceGrid,
    validate_source_interpolation,
)


# Linear strength bounds from docs/validation/source-strength-calibration.md.
_CALIBRATED_STRENGTH = {
    "pixel": {order: (1e-4, 1e5) for order in VALID_REGULARIZATION_TYPES},
    "metric_energy": {
        "zero-order": (1e-2, 1e8),
        "first-order": (1e-3, 1e5),
        "second-order": (1e-5, 1e2),
    },
}


class PixelizedSourceModel(ck.Module):
    """Pixelized source light profile with external pixel amplitudes.

    Parameters
    ----------
    n : int
        Number of source pixels per side. The source grid is ``n x n``.
    n_nodes : int, optional
        Total scattered node count in place of n for unstructured grids.
    unstructured_config : UnstructuredConfig, optional
        Use zero-order metric energy or explicitly select first_order_method
        for experimental first-order metric energy. Neither graph nor MLS
        has qualified as a default for mass inference.
        Linear MLS interpolation (default) admits signed weights. Set
        mls_order=0 for nonnegative normalized Wendland weights.
    log_lambda_reg : float or ParamU or None, optional
        Natural-log of the regularization strength. Stored in
        log-space so that the optimiser works with O(1) values. Wrapped as a
        ``ParamU`` with a uniform prior over ``[log(1e-3), log(1e4)]`` when
        provided as a scalar under the historical prior.
    strength_prior : str, optional
        "historical" or "calibrated" (default) for geometry- and order-specific
        bounds on the uniform natural-log prior. A supplied ParamU takes
        precedence. Fixed values are never clipped. For unstructured grids
        "calibrated" retains the trial range [ln(1e-3), ln(1e5)].
        Check for clipping before interpreting any inference.
    regularization_type : str, optional
        Regularization family. Supported values are ``"zero-order"``,
        ``"first-order"``, and ``"second-order"``. Defaults to first order.
    regularization_geometry : str, optional
        Index differences ("pixel") or source-scale normalized
        physical energy ("metric_energy", default).
    adaptive_reg_weighting_scheme : str, optional
        Difference scaled brightness ("node") or weight physical
        differences by geometric mean local strengths ("derivative", default).
    adaptive_reg_rho : float or ParamU, optional
        Galan-style adaptive regularization strength. ``0.0`` (default)
        disables luminosity weighting while preserving grid placement. Larger
        values strengthen regularization in regions with faint projected
        reference brightness.
    adaptive_reg_envelope : str, optional
        Map projected brightness to amplitude scales with "asinh" (default)
        or "pow1". Applies to both node and derivative weighting.
    adaptive_reg_projection_n : int, optional
        Reference projection nodes per axis (at least two, defaults to n).
        Brightness is bilinearly sampled at the source nodes in computational
        coordinates before applying the regularization envelope.
        Scattered grids default to direct projection with squared Wendland
        stencil weights. An explicit size uses a uniform bilinear raster
        spanning the source nodes and fitted subrays on each physical axis.
    source_grid_type : str, optional
        "uniform" (default), "mixture_cdf" or "unstructured". Dynamic MixCDF
        defaults to brightness weighting of adapt_image even at zero rho.
        Uniform ray weighting needs no reference; SNR also uses noise_map.
    mixture_cdf_config : MixtureCDFConfig, optional
        Static kernel and seed settings for a dynamic mixture_cdf grid.
    interpolation : str, optional
        Fixed interpolation mode. ``"bilinear"`` (default) has hard-box
        support. ``"cubic_hermite"`` extends two grid spacings past the fitted
        nodes, with zero exterior node values and signed interpolation weights.
    """

    # Legacy instances may predate these explicit choices.
    regularization_geometry = "pixel"
    adaptive_reg_weighting_scheme = "node"

    @ck.forward
    def regularization(
        self,
        *,
        source_bbox=None,
        source_grid=None,
        source_axes=None,
        projected_brightness=None,
    ) -> SourceRegularization:
        """Bind the source precision, including global strength.

        Uniform metric energy takes (xmin, xmax, ymin, ymax) in source_bbox.
        MixCDF metric energy requires source_axes=(x_axis, y_axis) in
        increasing physical coordinates, or the reconstruction's source_grid
        or map-bearing source_bbox. Pixel units ignore spacings.
        For nonzero or sampled rho, supply normalized projected_brightness
        in row-major order. The returned prior exposes matrix(), matvec_free(s),
        quadratic_form_free(s) and separate interior and anchor energy_terms(s).
        """
        if self.regularization_geometry == "metric_energy":
            geometry = (source_bbox, source_grid, source_axes)
            if sum(value is not None for value in geometry) > 1:
                raise ValueError("Supply only one of source_bbox, source_grid or source_axes.")
            if isinstance(source_bbox, MixtureCDFBounds):
                source_grid = source_bbox.grid
            if source_grid is not None:
                if not isinstance(source_grid, MixtureCDFGrid):
                    raise ValueError("Supply a MixtureCDFGrid or source_axes.")
                source_axes = (source_grid.x_axis, source_grid.y_axis)
            if self.source_grid_type == "mixture_cdf":
                if source_axes is None:
                    raise ValueError("MixCDF metric energy requires physical source_axes.")
            elif source_axes is not None:
                raise ValueError("Uniform metric energy requires source_bbox.")
        rho = self.adaptive_reg_rho
        rho_value = getattr(rho, "value", rho)
        scale = None
        if projected_brightness is None:
            if (isinstance(rho, ParamU) and rho.dynamic) or rho_value != 0:
                raise ValueError("Adaptive regularization requires projected_brightness.")
        else:
            u = jnp.asarray(projected_brightness)
            if u.shape not in ((self.n**2,), (self.n, self.n)) or jnp.iscomplexobj(u):
                raise ValueError("projected_brightness must contain one real value per node.")
            valid = jnp.all((u >= 0) & (u <= 1))
            if not isinstance(valid, jax.core.Tracer) and not bool(valid):
                raise ValueError("projected_brightness must be finite and in [0, 1].")
            scale = _source_template_scale_from_normalized(
                u.astype(jnp.result_type(u, 1.0)), rho_value,
                self.adaptive_reg_envelope,
            )
        return SourceRegularization(
            self.n, self.regularization_type,
            regularization_geometry=self.regularization_geometry,
            adaptive_reg_weighting_scheme=self.adaptive_reg_weighting_scheme,
            source_bbox=source_bbox,
            source_axes=source_axes,
            scale=scale,
            strength=jnp.exp(self.log_lambda_reg.value),
        )

    def __init__(
        self,
        n: int | None = None,
        *,
        n_nodes: int | None = None,
        unstructured_config: UnstructuredConfig | None = None,
        log_lambda_reg: float | ParamU | None = None,
        strength_prior: str = "calibrated",
        regularization_type: str = "first-order",
        regularization_geometry: str = "metric_energy",
        adaptive_reg_weighting_scheme: str = "derivative",
        adaptive_reg_rho: float | ParamU = 0.0,
        adaptive_reg_projection_n: int | None = None,
        adaptive_reg_envelope: str = "asinh",
        adaptive_reg_alpha: float | ParamU | None = None,
        adaptive_reg_floor: float | ParamU | None = None,
        interpolation: str | None = None,
        source_grid_type: str = "uniform",
        mixture_cdf_config: MixtureCDFConfig | None = None,
    ) -> None:
        super().__init__()

        if adaptive_reg_alpha is not None or adaptive_reg_floor is not None:
            raise ValueError(
                "adaptive_reg_alpha and adaptive_reg_floor are retired. "
                "Use adaptive_reg_rho for image-driven adaptive regularization."
            )

        validate_source_prior(regularization_geometry, adaptive_reg_weighting_scheme)
        if regularization_type not in VALID_REGULARIZATION_TYPES:
            raise ValueError(f"Unsupported regularization_type: {regularization_type}")
        adaptive_reg_envelope = validate_adaptive_reg_envelope(adaptive_reg_envelope)

        scattered = source_grid_type == "unstructured"
        if scattered:
            if n is not None or not isinstance(n_nodes, Integral) or isinstance(n_nodes, bool) or n_nodes < 1:
                raise ValueError("Supply only a positive integer n_nodes for unstructured grids")
            if not isinstance(unstructured_config, UnstructuredConfig):
                raise ValueError("Unstructured fits require an explicit UnstructuredConfig")
            if interpolation is not None:
                raise ValueError("Unstructured fits require Wendland interpolation")
            if regularization_type not in ("zero-order", "first-order") or regularization_geometry != "metric_energy":
                raise ValueError("Unstructured fits require zero-order or first-order metric_energy regularization")
            if regularization_type == "first-order" and unstructured_config.first_order_method is None:
                raise ValueError(
                    "Unstructured first-order regularization has no qualified default. "
                    "For experiments set first_order_method='graph' or 'mls'."
                )
            n_int = None
            interpolation = "wendland"
        else:
            if n is None or n_nodes is not None or unstructured_config is not None:
                raise ValueError("Square grids require n and reject n_nodes and unstructured_config")
            interpolation = "bilinear" if interpolation is None else interpolation
            n_int = int(n)
            if n_int < 2:
                raise ValueError(
                    f"PixelizedSourceModel requires n >= 2; got n={n_int}."
                )

            if adaptive_reg_projection_n is None:
                adaptive_reg_projection_n = n_int
        if adaptive_reg_projection_n is not None:
            if not isinstance(adaptive_reg_projection_n, Integral) or adaptive_reg_projection_n < 2:
                raise ValueError("adaptive_reg_projection_n must be an integer >= 2")
            adaptive_reg_projection_n = int(adaptive_reg_projection_n)

        object.__setattr__(self, "n_nodes", n_nodes)
        object.__setattr__(self, "unstructured_config", unstructured_config)
        object.__setattr__(self, "adaptive_reg_projection_n", adaptive_reg_projection_n)
        self._validate_adaptive_reg_rho(adaptive_reg_rho)
        if source_grid_type not in ("uniform", "mixture_cdf", "unstructured"):
            raise ValueError("source_grid_type must be uniform, mixture_cdf or unstructured")
        if mixture_cdf_config is not None and (
            source_grid_type != "mixture_cdf" or not isinstance(mixture_cdf_config, MixtureCDFConfig)
        ):
            raise ValueError("mixture_cdf_config requires a MixtureCDFConfig and mixture_cdf grid")
        if source_grid_type == "mixture_cdf" and mixture_cdf_config is None:
            mixture_cdf_config = MixtureCDFConfig()
        object.__setattr__(self, "source_grid_type", source_grid_type)
        object.__setattr__(self, "mixture_cdf_config", mixture_cdf_config)

        object.__setattr__(self, "regularization_geometry", regularization_geometry)
        object.__setattr__(self, "adaptive_reg_weighting_scheme", adaptive_reg_weighting_scheme)
        object.__setattr__(self, "n", n_int)
        object.__setattr__(self, "regularization_type", regularization_type)
        object.__setattr__(self, "_adaptive_reg_envelope", adaptive_reg_envelope)
        object.__setattr__(self, "is_pixelized_source", True)
        object.__setattr__(
            self, "_interpolation", interpolation if scattered else validate_source_interpolation(interpolation)
        )

        for role, parameter in (("log_lambda_reg", log_lambda_reg),
                                ("adaptive_reg_rho", adaptive_reg_rho)):
            origin = getattr(parameter, "source_convention", None)
            if origin is not None and origin != (role, self.source_settings):
                raise ValueError(
                    "Transferred strength has a different source convention. "
                    "Specify a new strength or prior for the changed model."
                )

        if strength_prior not in ("historical", "calibrated"):
            raise ValueError("strength_prior must be historical or calibrated")
        if isinstance(log_lambda_reg, ParamU):
            self.log_lambda_reg = log_lambda_reg
        else:
            bounds = (1e-3, 1e4)
            if strength_prior == "calibrated":
                bounds = (1e-3, 1e5) if scattered else _CALIBRATED_STRENGTH[regularization_geometry][regularization_type]
            limits = [jnp.log(value) for value in bounds]
            self.log_lambda_reg = ParamU(
                "log_lambda_reg", log_lambda_reg, prior_type="uniform",
                prior_settings=limits, limits=list(limits),
            )
        self.adaptive_reg_rho = (
            adaptive_reg_rho if isinstance(adaptive_reg_rho, ParamU)
            else float(adaptive_reg_rho)
        )

    @property
    def source_settings(self) -> dict:
        """Resolved placement and prior choices, independent of sampled strengths."""
        config = self.mixture_cdf_config
        settings = dict(
            n=self.n, source_grid_type=self.source_grid_type,
            mixture_cdf_config=None if config is None else asdict(config),
            interpolation=self.interpolation,
            regularization_geometry=self.regularization_geometry,
            regularization_type=self.regularization_type,
            adaptive_reg_weighting_scheme=self.adaptive_reg_weighting_scheme,
            adaptive_reg_envelope=self.adaptive_reg_envelope,
            adaptive_reg_projection_n=self.adaptive_reg_projection_n,
        )

        if getattr(self, "unstructured_config", None) is not None:
            settings.update(n_nodes=self.n_nodes, unstructured_config=asdict(self.unstructured_config))
        return settings

    @property
    def interpolation(self) -> str:
        """Interpolation selected at construction; legacy models use bilinear."""
        return getattr(self, "_interpolation", "bilinear")

    @property
    def adaptive_reg_envelope(self) -> str:
        """Adaptive regularization envelope selected at construction."""
        return getattr(self, "_adaptive_reg_envelope", "asinh")

    @staticmethod
    def _validate_adaptive_reg_rho(adaptive_reg_rho: float | ParamU) -> None:
        rho_value = (
            adaptive_reg_rho.value
            if isinstance(adaptive_reg_rho, ParamU)
            else adaptive_reg_rho
        )
        if rho_value is not None and not 0.0 <= float(rho_value) < float("inf"):
            raise ValueError(f"adaptive_reg_rho must be >= 0 and finite, got {adaptive_reg_rho}")
        if not isinstance(adaptive_reg_rho, ParamU):
            return

        def _lower_bound(values):
            if values is None:
                return None
            return float(values[0])

        limits_lower = _lower_bound(adaptive_reg_rho.limits)
        if limits_lower is not None and limits_lower < 0.0:
            raise ValueError(
                "adaptive_reg_rho limits must have a non-negative lower bound"
            )

        prior_lower = _lower_bound(adaptive_reg_rho.prior_settings)
        if (
            adaptive_reg_rho.prior_type in ("uniform", "log_uniform")
            and prior_lower is not None
            and prior_lower < 0.0
        ):
            raise ValueError(
                "adaptive_reg_rho prior_settings must have a non-negative lower bound"
            )

        if (
            bool(getattr(adaptive_reg_rho, "dynamic", False))
            and adaptive_reg_rho.prior_type in ("gaussian", "truncated_gaussian")
            and limits_lower is None
        ):
            raise ValueError(
                "dynamic adaptive_reg_rho gaussian priors require non-negative limits"
            )

    @ck.forward
    def light(
        self,
        x: Array,
        y: Array,
        source_values: Array,
        source_bbox: tuple,
    ) -> Array:
        """Interpolate brightness at the supplied source-plane coordinates.

        Parameters
        ----------
        x, y : Array
            Source-plane coordinates.
        source_values : Array
            Source pixel intensities, shape (n * n,).
        source_bbox : tuple or MixtureCDFGrid
            Bounds (xmin, xmax, ymin, ymax) for uniform sampling. For MixCDF
            pass the reconstruction's source_grid or its original source_bbox,
            both of which carry the continuous map.
        """
        if isinstance(source_bbox, MixtureCDFBounds):
            grid = source_bbox.grid
        elif isinstance(source_bbox, MixtureCDFGrid):
            grid = source_bbox
        elif getattr(self, "source_grid_type", "uniform") == "mixture_cdf":
            raise ValueError("mixture_cdf brightness requires a MixtureCDFGrid")
        else:
            grid = UniformSourceGrid.from_bbox(self.n, source_bbox)
        weights, indices, _ = grid.stencil(x, y, interpolation=self.interpolation)
        brightness = jnp.sum(weights * jnp.ravel(source_values)[indices], axis=1)
        return brightness.reshape(jnp.shape(x))
