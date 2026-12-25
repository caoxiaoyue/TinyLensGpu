"""Shared numerical preparation for source–potential reconstruction."""

from inspect import signature
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from TinyLensGpu.ForwardSimulation import PotentialCorrectionRenderer
from TinyLensGpu.ForwardSimulation.LensImage.potential_correction import SourceMapping
from TinyLensGpu.utils.inversion.potential_regularization import PotentialRegularization
from TinyLensGpu.utils.inversion.metric_energy import SourceRegularization
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFBounds
from .potential_correction_result import PotentialCorrectionStrengths


def _dense_response_columns(action, size, dtype):
    """Materialize a dense response with bounded subpixel/image temporaries.

    Only sixteen basis responses are evaluated simultaneously. Generating each
    basis vector inside the map avoids an additional complete identity array.
    The returned dense design is intentional for the reference backend.
    """

    def column(index):
        return action(jax.nn.one_hot(index, size, dtype=dtype))

    indices = jnp.arange(size, dtype=jnp.int32)
    if "batch_size" in signature(jax.lax.map).parameters:
        return jax.lax.map(column, indices, batch_size=16).T

    # JAX 0.4.20 exposes map(f, xs). Map whole bounded panels there, with
    # a separate remainder, preserving the modern path's order and memory bound.
    full_columns = (size // 16) * 16
    parts = []
    if full_columns:
        panels = jax.lax.map(jax.vmap(column), indices[:full_columns].reshape((-1, 16)))
        parts.append(panels.reshape((full_columns,) + panels.shape[2:]))
    if full_columns < size:
        parts.append(jax.vmap(column)(indices[full_columns:]))
    columns = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
    return columns.T


def _positive(value, name):
    try:
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive scalar") from exc
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError(f"{name} must be a finite positive scalar")
    return scalar


def _integer(value, name, *, minimum=1):
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if isinstance(value, bool) or integer != value or integer < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return integer


def _nonnegative(value, name):
    try:
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not np.isfinite(scalar) or scalar < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return scalar


class PotentialLinearization(NamedTuple):
    """Current corrected interpolation and analytical pixelized-source gradients."""

    mapping: SourceMapping
    gradient_x: jax.Array
    gradient_y: jax.Array


class _PotentialCorrectionObservation:
    """Fixed observation, geometry, physical prior shapes and result products."""

    def __init__(
        self,
        renderer,
        image_data,
        noise_map,
        *,
        source_regularization="first-order",
        regularization_geometry="metric_energy",
        adaptive_reg_weighting_scheme="derivative",
        source_scale=None,
        macro_mapping=None,
        solve_rtol=None,
        solve_atol=0.0,
    ):
        if not isinstance(renderer, PotentialCorrectionRenderer):
            raise TypeError("renderer must be a PotentialCorrectionRenderer")
        self.renderer = renderer
        self.dtype = renderer.dtype
        self.solve_rtol = _positive(
            (
                (1e-8 if self.dtype == jnp.float64 else 1e-3)
                if solve_rtol is None
                else solve_rtol
            ),
            "solve_rtol",
        )
        if not np.isfinite(solve_atol) or solve_atol < 0:
            raise ValueError("solve_atol must be finite and nonnegative")
        self.solve_atol = float(solve_atol)
        self.n_source = renderer.n_source
        self.n_potential = renderer.potential_grid.n_unknown
        self.n_joint = self.n_source + self.n_potential
        self.source_scale = None
        if source_scale is not None:
            scale = np.array(source_scale, copy=True)
            if scale.shape != (self.n_source,) or not np.all(
                np.isfinite(scale) & (scale > 0)
            ):
                raise ValueError(
                    "source_scale must contain n_source finite positive values"
                )
            with jax.experimental.enable_x64(self.dtype == jnp.float64):
                self.source_scale = jnp.asarray(scale, dtype=self.dtype)
        self.regularization_geometry = regularization_geometry
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            self.source_regularizer = SourceRegularization(
                renderer.source_n,
                source_regularization,
                regularization_geometry=regularization_geometry,
                adaptive_reg_weighting_scheme=adaptive_reg_weighting_scheme,
                source_bbox=renderer.source_bbox,
                source_axes=(
                    (renderer.source_x_axis, renderer.source_y_axis)
                    if isinstance(renderer.source_bbox, MixtureCDFBounds)
                    else None
                ),
                scale=self.source_scale,
                strength=1.0,
            )
        self.potential_regularizer = PotentialRegularization(renderer.potential_grid)
        self.macro_mapping = (
            renderer.macro_mapping if macro_mapping is None else macro_mapping
        )
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            self.image_data = jnp.asarray(image_data, dtype=self.dtype)
            self.noise_map = jnp.asarray(noise_map, dtype=self.dtype)
            if (
                self.image_data.shape != renderer.image_shape
                or self.noise_map.shape != renderer.image_shape
            ):
                raise ValueError(
                    "image_data and noise_map must match the native image shape"
                )
            self.data_active = self.image_data.ravel()[renderer.flat_indices]
            self.noise_active = self.noise_map.ravel()[renderer.flat_indices]
            if not bool(jnp.all(jnp.isfinite(self.data_active))):
                raise ValueError("Selected image_data must be finite")
            if not bool(
                jnp.all(jnp.isfinite(self.noise_active) & (self.noise_active > 0))
            ):
                raise ValueError("Selected noise_map must be finite and positive")
            self.noise_logdet = 2 * jnp.sum(jnp.log(self.noise_active))

    @staticmethod
    def _initial_field(renderer, source):
        return source

    @classmethod
    def from_inversion(
        cls,
        model,
        result,
        diagnostics,
        *,
        macro_model=None,
        potential_spacing=None,
        potential_grid=None,
        **options,
    ):
        """Freeze one dense or operator inversion at its evaluated macro lens.

        Pass the pair from model.evaluate_with_diagnostics(). For sampled
        masses supply the corresponding fixed macro_model or call inside
        the same active parameter context. Recreate for each new proposal.
        Joint inversions require include_components=True for foreground
        subtraction. Supply diagnostics.lambda_reg at fit time to keep the
        original global source strength.
        """
        if not diagnostics.valid:
            raise ValueError(diagnostics.invalid_reason or "Invalid inversion")
        source = model.source_model
        adaptive = isinstance(result.source_bbox, MixtureCDFBounds)
        if adaptive != (source.source_grid_type == "mixture_cdf"):
            raise ValueError("Inversion grid does not match the source model")
        with jax.experimental.enable_x64(result.source_pixels.dtype == jnp.float64):
            image = model.image_data
            if result.lens_amplitudes is not None:
                if diagnostics.lens_light_image is None:
                    raise ValueError("Joint inversion requires include_components=True")
                image = image - diagnostics.lens_light_image
            renderer = PotentialCorrectionRenderer(
                model.phys_model if macro_model is None else macro_model,
                model.sim_obj.sim_config,
                source.n,
                result.source_bbox,
                source_interpolation=source.interpolation,
                potential_spacing=potential_spacing,
                potential_grid=potential_grid,
                dtype=result.source_pixels.dtype,
            )
            problem = cls(
                renderer,
                image,
                model.noise_map,
                cls._initial_field(renderer, result.source_pixels),
                source_regularization=source.regularization_type,
                regularization_geometry=source.regularization_geometry,
                adaptive_reg_weighting_scheme=source.adaptive_reg_weighting_scheme,
                source_scale=diagnostics.regularization_scale.ravel(),
                **options,
            )

            problem.initialization_provenance.update(
                source_initialization="inversion_source_pixels",
                upstream_lambda_source=diagnostics.lambda_reg,
                adaptive_reg_rho=diagnostics.adaptive_reg_rho,
                adaptive_reg_envelope=diagnostics.adaptive_reg_envelope,
            )
            return problem

    def _joint(self, joint_values):
        values = jnp.asarray(joint_values, dtype=self.dtype)
        if values.shape != (self.n_joint,):
            raise ValueError(f"joint_values must have shape ({self.n_joint},)")
        return values[: self.n_source], values[self.n_source :]

    def _source_mapping(self, potential, interpolation):
        if interpolation == self.renderer.source_interpolation:
            return self.renderer.source_mapping(
                potential, macro_mapping=self.macro_mapping
            )
        return self.renderer._source_mapping_for(
            interpolation, potential, macro_mapping=self.macro_mapping
        )

    def _linearize(self, values, interpolation):
        """Refresh the source map and derivatives on the same corrected rays."""
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            source, potential = self._joint(values)
            mapping = self._source_mapping(potential, interpolation)
            if interpolation == self.renderer.source_interpolation:
                gx, gy = self.renderer.source_spatial_gradient(source, mapping)
            else:
                gx, gy = self.renderer._source_spatial_gradient_for(
                    interpolation, source, mapping
                )
            return PotentialLinearization(mapping, gx, gy)

    def _jacobian_forward(self, increment, linearization):
        """Current coupled image derivative, including the lens-equation sign."""
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            source, potential = self._joint(increment)
            mapping, gx, gy = linearization
            brightness = jnp.sum(mapping.weights * source[mapping.indices], axis=1)
            ax, ay = self.renderer.potential_deflection(potential)
            return self.renderer.image_forward(brightness - gx * ax - gy * ay)

    def _jacobian_adjoint(self, image_active, linearization):
        """Exact transpose of the current coupled image derivative."""
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            mapping, gx, gy = linearization
            subpixel = self.renderer.image_adjoint(image_active)
            potential = self.renderer.potential_deflection_adjoint(
                -gx * subpixel, -gy * subpixel
            )
            return jnp.concatenate(
                (self.renderer.source_adjoint(image_active, mapping), potential)
            )

    def _apply_prior(
        self, joint_values, lambda_source, lambda_potential, lambda_amplitude
    ):
        """Apply the complete block prior without creating square matrices."""
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            source, potential = self._joint(joint_values)
            return jnp.concatenate(
                (
                    jnp.asarray(lambda_source, dtype=self.dtype)
                    * self.source_regularizer.matvec_free(source),
                    self.potential_regularizer.matvec(
                        potential,
                        lambda_potential,
                        lambda_amplitude,
                    ),
                )
            )

    def _configuration(self):
        return {
            "source_n": self.renderer.source_n,
            "source_interpolation": self.renderer.source_interpolation,
            "source_boundary": self.renderer.source_boundary,
            "gradient_policy": self.initialization_provenance["gradient_policy"],
            "source_regularization": self.source_regularizer.regularization_type,
            "regularization_geometry": self.regularization_geometry,
            "adaptive_reg_weighting_scheme": self.source_regularizer.weighting,
            "source_grid_type": (
                "mixture_cdf"
                if isinstance(self.renderer.source_bbox, MixtureCDFBounds)
                else "uniform"
            ),
            "source_adaptive_scale_fixed": self.source_scale is not None,
            "potential_spacing": self.renderer.potential_grid.spacing,
            "potential_regularization": "complete_pixel_unit_fourth_differences",
            "potential_amplitude_prior": "independent_all_unknowns",
            "nsub": self.renderer.nsub,
            "image_shape": self.renderer.image_shape,
            "psf_response": self.renderer.psf_response.convention,
            "n_render": self.renderer.psf_response.n_render,
            "n_data": self.renderer.n_active,
            "n_source": self.n_source,
            "n_potential": self.n_potential,
            "n_core": self.renderer.potential_grid.n_core,
            "solve_rtol": self.solve_rtol,
            "dtype": self.dtype.name,
        }

    def _field_products(
        self, joint_values, strengths, penalty, *, linear_image=None, fields=None
    ):
        """Render and assemble the raw products with the fit's physical penalty."""
        source, potential = self._joint(joint_values)
        finite = bool(jnp.all(jnp.isfinite(source)) & jnp.all(jnp.isfinite(potential)))
        if finite and fields is not None:
            image, active, ax, ay, kappa = fields
        elif finite:
            rendered = self.renderer.render(
                source, potential, macro_mapping=self.macro_mapping
            )
            image, active = rendered.model_image, rendered.image_active
            ax, ay, kappa = (
                rendered.deflection_x,
                rendered.deflection_y,
                rendered.convergence,
            )
        else:
            image = jnp.full(self.renderer.image_shape, jnp.nan, dtype=self.dtype)
            active = jnp.full_like(self.data_active, jnp.nan)
            ax = ay = kappa = jnp.full_like(potential, jnp.nan)
        nonlinear_residual = self.data_active - active
        linear_active = (
            None
            if linear_image is None
            else linear_image.ravel()[self.renderer.flat_indices]
        )
        linear_residual = (
            None if linear_active is None else self.data_active - linear_active
        )
        residual = nonlinear_residual if linear_residual is None else linear_residual
        chi2 = jnp.vdot(residual / self.noise_active, residual / self.noise_active)

        def full(values):
            if values is None:
                return None
            return (
                jnp.full(
                    self.renderer.image_shape[0] * self.renderer.image_shape[1],
                    jnp.nan,
                    dtype=self.dtype,
                )
                .at[self.renderer.flat_indices]
                .set(values, indices_are_sorted=True, unique_indices=True)
                .reshape(self.renderer.image_shape)
            )

        return dict(
            source_values=source,
            source_x_axis=self.renderer.source_x_axis,
            source_y_axis=self.renderer.source_y_axis,
            source_bbox=self.renderer.source_bbox,
            potential_values=potential,
            potential_grid=self.renderer.potential_grid,
            deflection_x=ax,
            deflection_y=ay,
            convergence=kappa,
            derivative_valid=self.renderer.potential_grid.derivative_valid,
            potential_window_coverage=self.potential_regularizer.window_coverage,
            linear_model_image=linear_image,
            nonlinear_model_image=image,
            linear_image_active=linear_active,
            nonlinear_image_active=active,
            linear_residual=full(linear_residual),
            nonlinear_residual=full(nonlinear_residual),
            linear_normalized_residual=full(
                None if linear_residual is None else linear_residual / self.noise_active
            ),
            nonlinear_normalized_residual=full(nonlinear_residual / self.noise_active),
            data_active=self.data_active,
            noise_active=self.noise_active,
            strengths=strengths,
            chi2=chi2,
            regularization_penalty=penalty,
            objective=0.5 * (chi2 + penalty),
            noise_logdet=self.noise_logdet,
            dtype=self.dtype.name,
        )


class _PotentialCorrectionProblem(_PotentialCorrectionObservation):
    """Shared preparation for fits with a constructor-fixed amplitude prior."""

    def __init__(self, renderer, image_data, noise_map, *, lambda_amplitude, **options):
        self.lambda_amplitude = _positive(lambda_amplitude, "lambda_amplitude")
        super().__init__(renderer, image_data, noise_map, **options)
        self._dense_source_prior = None
        self._dense_potential_roughness = None

    def prior_matvec(self, joint_values, lambda_source, lambda_potential):
        """Apply the complete block prior without creating square matrices."""
        return self._apply_prior(
            joint_values, lambda_source, lambda_potential, self.lambda_amplitude
        )

    def _result_products(
        self, joint_values, lambda_source, lambda_potential, *, linear_image=None
    ):
        strengths = PotentialCorrectionStrengths(
            lambda_source, lambda_potential, self.lambda_amplitude
        )
        penalty = jnp.vdot(
            jnp.asarray(joint_values, dtype=self.dtype),
            self.prior_matvec(joint_values, lambda_source, lambda_potential),
        )
        return self._field_products(
            joint_values, strengths, penalty, linear_image=linear_image
        )

    def dense_prior(self, lambda_source, lambda_potential):
        """Explicitly materialize Q, including the independent all-node prior."""
        with jax.experimental.enable_x64(self.dtype == jnp.float64):
            if self._dense_source_prior is None:
                self._dense_source_prior = self.source_regularizer.matrix(
                    dtype=self.dtype,
                )
                self._dense_potential_roughness = self.potential_regularizer.to_dense(
                    1, 0
                )
            prior = jnp.zeros((self.n_joint, self.n_joint), dtype=self.dtype)
            prior = prior.at[: self.n_source, : self.n_source].set(
                jnp.asarray(lambda_source, dtype=self.dtype) * self._dense_source_prior
            )
            return prior.at[self.n_source :, self.n_source :].set(
                jnp.asarray(lambda_potential, dtype=self.dtype)
                * self._dense_potential_roughness
                + jnp.asarray(self.lambda_amplitude, dtype=self.dtype)
                * jnp.eye(self.n_potential, dtype=self.dtype)
            )
