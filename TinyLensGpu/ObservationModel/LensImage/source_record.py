"""Host-side pixelized fit records for trusted stage checkpoints."""

import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.Inference.param_u import ParamU
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFConfig, MixtureCDFGrid
from TinyLensGpu.utils.lensing.unstructured import UnstructuredConfig, UnstructuredGrid
from TinyLensGpu.utils.provenance import artifact_fingerprint

from ._pixelized_regularization import adaptive_reg_enabled

_PNPG_FIELDS = (
    "pnpg_max_iter",
    "pnpg_rtol",
    "pnpg_power_iter",
    "pnpg_comp_rel_tol",
)

_OPERATOR_FIELDS = (
    "block_size",
    "preconditioner_type",
    "evidence_logdet",
    "evidence_block_size",
    "slq_seed",
    "slq_probing_stride",
    "slq_lanczos_steps",
    *_PNPG_FIELDS,
    "schur_apg_max_iter",
    "schur_apg_rtol",
    "schur_apg_polish",
    "schur_apg_comp_rel_tol",
    "schur_apg_diag_gap_tol",
    "pcg_max_iter",
    "pcg_rtol",
)


def _strength(parameter, *, fitted=True):
    if not isinstance(parameter, ParamU):
        # A linked Caskade parameter resolves inside the active fit context.
        return {"value": float(getattr(parameter, "value", parameter))}
    return {
        "value": float(parameter.value) if fitted or not parameter.dynamic else None,
        "name": parameter.name,
        "dynamic": parameter.dynamic,
        "prior_type": parameter.prior_type,
        "prior_settings": (
            None
            if parameter.prior_settings is None
            else list(map(float, parameter.prior_settings))
        ),
        "limits": (
            None if parameter.limits is None else list(map(float, parameter.limits))
        ),
    }


def source_stage_metadata(model):
    """Small model identity for stage transfer, independent of the fitted point."""
    return _stage_metadata(model, (model.sim_obj.sim_config.arc_mask,))


def matches_source_stage(model, reference):
    """Compare verified producer metadata in its original fingerprint layout."""
    record = reference["source_record"]
    if record["version"] == 1:
        # Validation has already proved that this pair is equivalent.
        observation = record["observation"]
        masks = (
            observation.get("source_seed_mask", observation["mask"]),
            observation.get("source_support_mask"),
        )
        expected = _stage_metadata(model, masks)
    else:
        expected = source_stage_metadata(model)
    return reference.get("producer_source") == expected


def _stage_metadata(model, masks):
    source = model.source_model
    config = model.sim_obj.sim_config
    strengths = {
        role: _strength(getattr(source, role), fitted=False)
        for role in ("log_lambda_reg", "adaptive_reg_rho")
    }
    return {
        "version": 1,
        "settings": source.source_settings,
        "strengths": strengths,
        "roles": {s["name"]: role for role, s in strengths.items() if s.get("dynamic")},
        "update": "fixed" if model._fixed_source_bbox is not None else "dynamic",
        "geometry": artifact_fingerprint(
            (
                model._fixed_source_bbox,
                config.fixed_source_grid,
                config.source_bbox_padding,
                config.source_bbox_outlier_frac,
                config.dpix,
                config.nsub,
                *masks,
                config.mask,
                config.noise_map,
                config.adapt_image,
            )
        ),
    }


def _profiles(components):
    return [
        (
            type(component).__qualname__,
            [(p.name, np.asarray(p.value)) for p in component.static_params],
        )
        for component in components
    ]


def source_fit_record(model, result):
    """Snapshot inside the parameter context, including the input reference arc."""
    source = model.source_model
    config = model.sim_obj.sim_config
    operator = hasattr(model, "evidence_logdet")
    solver = dict(
        solver_type=model.solver_type,
        lens_light_regularization=(
            model.lens_light_regularization if operator else model.eps_reg
        ),
        evidence_logdet="exact",
        evidence_mode=model.evidence_mode,
    )
    if not operator and model.solver_type == "nnls":
        solver.update(model.nnls_settings())
    if operator and model._unstructured:
        if model.solver_type == "pnpg":
            solver.update({name: getattr(model, name) for name in _PNPG_FIELDS})
        if model.preconditioner_type == "block":
            solver["block_size"] = model.block_size
        solver.update({
            name: getattr(model, name)
            for name in (
                "preconditioner_type", "evidence_logdet", "slq_seed",
                "slq_probe_count", "slq_lanczos_steps", "pcg_max_iter", "pcg_rtol",
            )
        })
    elif operator:
        solver.update({name: getattr(model, name) for name in _OPERATOR_FIELDS})
        if model._initial_linear is not None:
            solver["initial_source"] = np.asarray(model._initial_linear[: source.n**2])
    position = None
    if model._has_pos_penalty:
        position = dict(
            positions=np.column_stack((model._pos_px, model._pos_py)),
            threshold_arcsec=float(model._pos_thr),
            min_log_like=float(model._pos_minl),
        )
    observation = {
        key: getattr(config, key)
        for key in (
            "dpix",
            "nsub",
            "psf_kernel",
            "mask",
            "arc_mask",
            "adapt_image",
            "source_bbox_padding",
            "source_bbox_outlier_frac",
        )
    }
    if source.source_grid_type == "unstructured":
        # Capture the resolved image-plane geometry even for generated anchors.
        observation.update(
            image_plane_anchors=model.sim_obj.grid_builder.anchors,
            source_seed_image=config.source_seed_image,
            source_seed_weights=config.source_seed_weights,
        )
    observation.update(
        image_data=model.image_data,
        noise_map=model.noise_map,
        position_likelihood=position,
    )
    params = model.get_dynamic_params()
    record = dict(
        version=3,
        adaptive_reg_normalization_region="arc_mask",
        source=source.source_settings,
        update="fixed" if model._fixed_source_bbox is not None else "dynamic",
        grid=jax.tree_util.tree_map(np.asarray, result.source_grid),
        observation=jax.device_get(observation),
        strengths={
            name: _strength(getattr(source, name))
            for name in ("log_lambda_reg", "adaptive_reg_rho")
        },
        solver=solver,
        lens_mass=_profiles(model.phys_model.lens_mass),
        lens_light=_profiles(model.phys_model.lens_light),
        param_names=[p.name for p in params],
        theta=np.asarray([p.value for p in params]),
        x64=jax.config.jax_enable_x64,
    )
    return {**record, "fingerprint": artifact_fingerprint(record)}


def validate_source_record(record):
    """Verify the original fingerprint, then return normalized replay inputs."""
    if not isinstance(record, dict) or record.get("version") not in (1, 2, 3):
        raise ValueError("Missing or legacy source record. Regenerate the source fit.")
    required = {
        "n", "source_grid_type", "mixture_cdf_config", "interpolation",
        "regularization_type", "regularization_geometry",
        "adaptive_reg_envelope", "adaptive_reg_projection_n",
    }
    source = record.get("source")
    schemes = {"adaptive_reg_weighting_scheme", "adaptive_reg_weighting"}
    if (not isinstance(source, dict) or not required.issubset(source)
            or len(schemes.intersection(source)) != 1):
        raise ValueError("Incomplete source record. Regenerate with explicit settings.")
    contents = {k: v for k, v in record.items() if k != "fingerprint"}
    if record.get("fingerprint") != artifact_fingerprint(contents):
        raise ValueError("Incomplete or inconsistent source record.")
    solver = record.get("solver", {})
    if solver.get("solver_type") == "nnls" and not {
        "fast_nnls_options", "compact_psf", "structured_prior"
    }.issubset(solver):
        raise ValueError("Missing dense NNLS settings. Refit the source.")
    observation = _replay_observation(record)
    if record["version"] == 3:
        if record.get("adaptive_reg_normalization_region") != "arc_mask":
            raise ValueError("Missing or unsupported adaptive normalization region. Refit the source.")
    elif not np.array_equal(observation["mask"], observation["arc_mask"]):
        # Legacy fits normalized over all fitted pixels, not just the arc.
        rho = record["strengths"]["adaptive_reg_rho"]
        if rho.get("dynamic") or adaptive_reg_enabled(rho["value"]):
            raise ValueError("Legacy adaptive normalization differs for this arc_mask. Refit the source.")
    return observation


def _replay_observation(record):
    """Translate a verified v1 observation only when its forward model is unchanged."""
    if not isinstance(record.get("observation"), dict) or "mask" not in record["observation"]:
        raise ValueError("Incomplete source record: missing observation mask.")
    observation = dict(record["observation"])
    legacy = {"source_seed_mask", "source_support_mask"}
    if record["version"] in (2, 3):
        if observation.get("arc_mask") is None or legacy.intersection(observation):
            raise ValueError("Invalid arc_mask in source record.")
        return observation
    if "arc_mask" in observation:
        raise ValueError("Unexpected arc_mask in legacy source record.")
    fit = observation["mask"]
    seed = observation.pop("source_seed_mask", None)
    seed = fit if seed is None else seed
    support = observation.pop("source_support_mask", None)
    if np.shape(seed) != np.shape(fit):
        raise ValueError("Legacy source mask shape differs from the fit mask.")
    if support is None:
        # The old default emitted everywhere, including masked PSF halo pixels.
        from TinyLensGpu.ForwardSimulation.LensImage._pixelized_psf import _render_region

        render = _render_region(~np.asarray(fit, dtype=bool), np.asarray(observation["psf_kernel"]) != 0)
        if np.any(np.asarray(seed)[render]):
            raise ValueError("Legacy PSF rendering differs from arc_mask. Refit the source.")
    elif not np.array_equal(seed, support):
        raise ValueError("Legacy source masks differ; cannot infer one arc_mask. Refit the source.")
    return {**observation, "arc_mask": seed}


def _restore_strength(settings):
    settings = dict(settings)
    if "name" not in settings:
        return settings["value"]
    dynamic = settings.pop("dynamic")
    parameter = ParamU(**settings)
    if dynamic:
        parameter.to_dynamic()
    return parameter


def _restore_mixcdf(settings):
    """Pre-rename v1 records stored excess-SNR parameters without a mode."""
    mix = dict(settings)
    if {"seed_power", "seed_snr_threshold"}.issubset(mix):
        return MixtureCDFConfig(
            weighting="snr",
            power=mix.pop("seed_power"),
            snr_threshold=mix.pop("seed_snr_threshold"),
            **mix,
        )
    if not {"weighting", "power", "snr_threshold"}.issubset(mix):
        raise ValueError("Incomplete MixCDF weighting settings")
    return MixtureCDFConfig(**mix)


def replay_source_fit(record, *, lens_mass, lens_light=()):
    """Return (likelihood, theta) for evaluate_with_diagnostics(theta).

    Supply the original mass and foreground profiles with their parameter modes.
    Only trusted checkpoints should be unpickled. No live model is serialized.
    """
    from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel
    from .pixelized_image_model import PixelizedImageProbModel
    from .pixelized_image_model_operator import PixelizedImageProbModelOperator

    observation = validate_source_record(record)
    if record["x64"] != jax.config.jax_enable_x64:
        raise ValueError("Replay requires the original JAX precision.")
    for key, profiles in (("lens_mass", lens_mass), ("lens_light", lens_light)):
        if artifact_fingerprint(_profiles(profiles)) != artifact_fingerprint(
            record[key]
        ):
            raise ValueError(f"Replay requires matching {key} profiles.")
    options = dict(record["source"])
    # Verify the original fingerprint before translating pre-rename v1 records.
    if "adaptive_reg_weighting" in options:
        options["adaptive_reg_weighting_scheme"] = options.pop("adaptive_reg_weighting")
    if options["mixture_cdf_config"] is not None:
        options["mixture_cdf_config"] = _restore_mixcdf(options["mixture_cdf_config"])
    if options.get("unstructured_config") is not None:
        if record["update"] == "dynamic" and observation.get("image_plane_anchors") is None:
            raise ValueError("Missing original image-plane anchors. Refit the source.")
        # The constructor selects Wendland itself and forbids a user override.
        if options.pop("interpolation") != "wendland":
            raise ValueError("Invalid unstructured interpolation in source record.")
        options["unstructured_config"] = UnstructuredConfig(**options["unstructured_config"])
    source = PixelizedSourceModel(
        **options, **{k: _restore_strength(v) for k, v in record["strengths"].items()}
    )
    physical = PhysicalModel(
        lens_mass=list(lens_mass), lens_light=list(lens_light), source_light=[source]
    )
    solver = dict(record["solver"])
    # Records predating the mode switch always used the joint determinant.
    solver.setdefault("evidence_mode", "joint")
    if solver["evidence_logdet"] == "exact":
        solver.pop("evidence_logdet")
        if solver["solver_type"] == "nnls":
            from TinyLensGpu.utils.fast_nnls import FastNNLSOptions

            solver["fast_nnls_options"] = FastNNLSOptions(**solver["fast_nnls_options"])
        backend = PixelizedImageProbModel
    else:
        backend = PixelizedImageProbModelOperator
    pcg = {k: solver.pop(k) for k in ("pcg_max_iter", "pcg_rtol") if k in solver}
    if record["update"] == "fixed":
        grid = jax.tree_util.tree_map(jnp.asarray, record["grid"])
        if isinstance(grid, (MixtureCDFGrid, UnstructuredGrid)):
            solver["fixed_source_grid"] = grid
        else:
            x, y = grid
            solver["fixed_source_bbox"] = (x[0], x[-1], y[0], y[-1])
    model = backend(phys_model=physical, **observation, **solver)
    for key, value in pcg.items():
        setattr(model, key, value)
    if [p.name for p in model.get_dynamic_params()] != record["param_names"]:
        raise ValueError("Replay requires the original dynamic parameter order.")
    return model, jnp.asarray(record["theta"])
