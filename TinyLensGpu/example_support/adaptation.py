"""Reference-arc and objective provenance for pixelized example workflows."""

from __future__ import annotations

import numpy as np

from TinyLensGpu.utils.provenance import array_fingerprint, artifact_fingerprint, _json_value

from .source import (
    normalize_source_bbox,
    resolve_source_interpolation,
    source_interpolation_metadata,
)


def pixelized_observation_provenance(likelihood):
    """Describe the native observation and the geometry used by the model."""
    from TinyLensGpu.ForwardSimulation.LensImage._pixelized_psf import PIXELIZED_PSF_CONVENTION

    config = likelihood.sim_obj.sim_config
    return {
        "image_data": array_fingerprint(likelihood.image_data),
        "noise_map": array_fingerprint(likelihood.noise_map),
        "psf_kernel": array_fingerprint(config.psf_kernel),
        "psf_response": PIXELIZED_PSF_CONVENTION,
        "mask": array_fingerprint(config.mask),
        "arc_mask": array_fingerprint(config.arc_mask),
        "image_shape": list(likelihood.image_data.shape),
        "dpix": float(config.dpix),
        "nsub": int(config.nsub),
    }


def _grid_provenance(package):
    interpolation = resolve_source_interpolation(metadata=package)
    return {
        "n": int(package["n"]),
        "source_bbox": list(normalize_source_bbox(package["source_bbox"])),
        "source_x_axis": array_fingerprint(package["source_x_axis"]),
        "source_y_axis": array_fingerprint(package["source_y_axis"]),
        **source_interpolation_metadata(interpolation),
    }


def _component_parameters(components, *, fitted=False):
    return [
        {
            "profile": type(component).__qualname__,
            "parameters": [
                [param.name, float(np.asarray(param.value))]
                for param in (component.all_params if fitted else component.static_params)
            ],
        }
        for component in components
    ]


def _parent_point(likelihood, theta, param_names):
    import caskade as ck

    expected_names = [param.name for param in likelihood.get_dynamic_params()]
    if list(param_names) != expected_names:
        raise ValueError("Source reference parameters do not match the producer's order.")
    with ck.ActiveContext(likelihood):
        if expected_names:
            likelihood.fill_params(theta)
        return {
            "param_names": expected_names,
            "values": np.asarray(theta).tolist(),
            "lens_mass": _component_parameters(likelihood.phys_model.lens_mass, fitted=True),
            "lens_light": _component_parameters(likelihood.phys_model.lens_light, fitted=True),
        }


def _native_arc(arc, image_shape):
    arc = np.asarray(arc)
    if (arc.shape != tuple(image_shape) or not np.isrealobj(arc)
            or not np.all(np.isfinite(arc))):
        raise ValueError("Source reference requires a finite native adapt_image.")
    return arc


def record_source_reference(likelihood, package, result, diagnostics, theta, param_names):
    """Add the native source component and its producer identity to an export."""
    from TinyLensGpu.ObservationModel.LensImage.inversion_result import InvalidReconstructionError

    if getattr(diagnostics, "evidence_valid", None) is False:
        raise InvalidReconstructionError(
            f"Evidence failed while exporting the source reference: {diagnostics.evidence_invalid_reason}"
        )
    arc = _native_arc(diagnostics.source_image, likelihood.image_data.shape)
    package["adapt_image"] = arc
    if result.lens_amplitudes is not None:
        package["lens_light_intensities"] = np.asarray(result.lens_amplitudes)
    package["reference_provenance"] = {
        **_source_reconstruction_record(
            likelihood, package, theta, param_names, result.source_pixels.dtype,
        ),
        "source_bbox_dtype": str(np.asarray(result.source_bbox).dtype),
        "adapt_image": array_fingerprint(arc),
    }


def _source_reconstruction_record(likelihood, package, theta, param_names, source_dtype):
    from TinyLensGpu.ObservationModel.LensImage.source_record import source_stage_metadata

    intensities = package.get("lens_light_intensities")
    evidence = getattr(likelihood, "evidence_logdet", "exact")
    slq_settings = (
        {
            "probing_stride": getattr(likelihood, "slq_probing_stride", None),
            "lanczos_steps": getattr(likelihood, "slq_lanczos_steps", None),
            "seed": getattr(likelihood, "slq_seed", None),
        }
        if evidence == "slq"
        else None
    )
    return {
        "version": 1,
        "observation": pixelized_observation_provenance(likelihood),
        "grid": _grid_provenance(package),
        "parent_point": _parent_point(likelihood, theta, param_names),
        "producer_source_seed_sampling": (
            None
            if getattr(likelihood, "_fixed_source_bbox", None) is not None
            else ("subpixel" if int(likelihood.sim_obj.sim_config.nsub) > 1 else "native")
        ),
        "source_record": package.get("source_record"),
        "producer_source": source_stage_metadata(likelihood) if "source_record" in package else None,
        "producer_regularization_units": (
            package["source_record"]["source"]["regularization_geometry"]
            if "source_record" in package else None
        ),
        "producer_evidence_logdet": evidence,
        "producer_evidence_block_size": getattr(likelihood, "evidence_block_size", None),
        "producer_evidence_slq": slq_settings,
        "source_dtype": str(source_dtype),
        "source_pixels": array_fingerprint(package["source_pixels"]),
        "lens_light_intensities": None if intensities is None else array_fingerprint(intensities),
    }


def source_reconstruction_provenance(likelihood, package, medians, param_names, *, source_dtype):
    """Record the inputs of a source fit that predates native arc export.

    The caller supplies the original observation, model, and fitted point.
    Save this record separately with the historical stage to allow recovery.
    """
    import jax.numpy as jnp

    theta = jnp.asarray([medians[name] for name in param_names])
    return _source_reconstruction_record(likelihood, package, theta, param_names, source_dtype)


def _validate_reference(package, expected_n, source_interpolation=None):
    from .source import validate_source_package

    record = package.get("reference_provenance")
    if not isinstance(record, dict) or record.get("version") != 1:
        raise ValueError("Source package is missing verifiable reference provenance.")
    if not record.get("source_record"):
        raise ValueError("Missing source record. Regenerate the producer stage.")
    validate_source_package(
        package, expected_n=expected_n, rho=0.0, check_axes=True,
        require_regularization=False, source_interpolation=source_interpolation,
    )
    if record.get("producer_regularization_units") != record["source_record"]["source"]["regularization_geometry"]:
        raise ValueError("Source reference has incompatible regularization units.")
    if record.get("producer_evidence_logdet") not in ("block", "overlap", "slq", "exact"):
        raise ValueError("Source package lacks a recognized producer evidence method.")
    if record["grid"] != _grid_provenance(package):
        raise ValueError("Source package grid differs from its reference provenance.")
    pixels = np.asarray(package["source_pixels"])
    if not np.all(np.isfinite(pixels)) or record["source_pixels"] != array_fingerprint(pixels):
        raise ValueError("Source pixels differ from the verified reference producer.")
    intensities = package.get("lens_light_intensities")
    if intensities is not None and not np.all(np.isfinite(intensities)):
        raise ValueError("Source reference lens-light intensities must be finite.")
    if record["lens_light_intensities"] != (
        None if intensities is None else array_fingerprint(intensities)
    ):
        raise ValueError("Source reference lens-light intensities differ from its producer.")
    return record


def adapt_image_kwargs(
    package, *, expected_n, source_interpolation=None, use_reference_bbox=False,
):
    """Validate the native reference and return adaptation keyword arguments.

    By default (``use_reference_bbox=False``) only ``{"adapt_image": arc}`` is
    returned so downstream stages retain inferred dynamic source grids. Pass
    ``use_reference_bbox=True`` explicitly only when a stage intentionally locks
    the source coordinate frame to the producer's bbox or full MixCDF map. The package must still
    match ``expected_n`` and any supplied ``source_interpolation``.
    """
    record = _validate_reference(package, expected_n, source_interpolation)
    arc = _native_arc(package.get("adapt_image"), record["observation"]["image_shape"])
    if record.get("adapt_image") != array_fingerprint(arc):
        raise ValueError("adapt_image differs from its reference provenance.")
    if not use_reference_bbox:
        return {"adapt_image": arc}
    fitted = record["source_record"]
    if fitted["source"]["source_grid_type"] == "mixture_cdf":
        return {"adapt_image": arc, "fixed_source_grid": fitted["grid"]}
    bbox_dtype = record.get("source_bbox_dtype", record["source_dtype"])
    bbox = np.asarray(record["grid"]["source_bbox"], dtype=np.dtype(bbox_dtype))
    return {"adapt_image": arc, "fixed_source_bbox": tuple(bbox)}


def require_reference_observation(likelihood, package):
    """Require the same fitted pixels and pre-PSF arc for replay and adaptation."""
    observed = pixelized_observation_provenance(likelihood)
    recorded = package["reference_provenance"]["observation"]
    if observed["psf_response"] != recorded.get("psf_response"):
        raise ValueError(
            "Source reference uses a different PSF rendering convention. Refit the producer stage."
        )
    original = package["reference_provenance"]["source_record"]
    if original["version"] == 1:
        from TinyLensGpu.ObservationModel.LensImage.source_record import validate_source_record

        if "arc_mask" in recorded:
            raise ValueError("Conflicting legacy arc_mask provenance.")
        arc = array_fingerprint(validate_source_record(original)["arc_mask"])
        for key in ("source_seed_mask", "source_support_mask"):
            value = original["observation"].get(key)
            if recorded.get(key) != (None if value is None else array_fingerprint(value)):
                raise ValueError("Inconsistent legacy source mask provenance.")
        recorded = {**recorded, "arc_mask": arc}
    if any(value != recorded.get(key) for key, value in observed.items()):
        raise ValueError("Source reference does not match the observation, mask, PSF, or subpixel sampling.")


def matches_pixelized_objective(saved, current):
    """Match an exact objective or the verified equal-mask v2 representation."""
    if saved == current:
        return True
    if not isinstance(saved, dict) or saved.get("version") != 2 or current.get("version") != 3:
        return False
    # Recreate the entire old objective from current inputs. This checks its
    # original fingerprint and all settings without mutating the checkpoint.
    # Fingerprints alone cannot prove equivalence of an unrestricted PSF halo.
    observation = dict(current["observation"])
    arc = observation.pop("arc_mask")
    observation.update(source_seed_mask=arc, source_support_mask=arc)
    legacy = {**current, "version": 2, "observation": observation}
    legacy.pop("fingerprint")
    return saved == {**legacy, "fingerprint": artifact_fingerprint(legacy)}


def pixelized_objective_provenance(likelihood, *, reference=None, sampling=None, upstream=None):
    """Record the actual model settings used to decide whether a stage can resume.

    Supply the exported reference package for adaptive stages and upstream
    product identities for the stage transitions. Sampling may be a
    SamplingConfig or an equivalent settings dict.
    """
    from dataclasses import asdict

    import jax

    from TinyLensGpu.Inference.build_likelihood import default_vectorized_chunk_size
    from TinyLensGpu.Inference.build_prior import extract_prior_specs
    from TinyLensGpu.ObservationModel.LensImage._pixelized_regularization import (
        ADAPT_REFERENCE_FLOOR,
        ADAPT_REFERENCE_PERCENTILE,
        BILINEAR_COVERAGE_THRESHOLD,
        HERMITE_COVERAGE_OFFSET,
        adaptive_reg_enabled,
        is_fixed,
    )
    from .sampling import SamplingConfig

    config = likelihood.sim_obj.sim_config
    source = likelihood.source_model
    interpolation = getattr(source, "interpolation", "bilinear")
    evidence = getattr(likelihood, "evidence_logdet", "exact")
    if isinstance(sampling, SamplingConfig):
        sampling = {"method": "nautilus", **asdict(sampling)}
    sampling = dict(sampling or {})
    if sampling.get("vectorized") and sampling.get("vectorized_chunk_size") is None:
        chunk_size = default_vectorized_chunk_size(likelihood)
        if chunk_size is not None:
            sampling["vectorized_chunk_size"] = chunk_size

    fixed_bbox = likelihood._fixed_source_bbox
    grid = {
        "n": int(source.n),
        "source_bbox": list(normalize_source_bbox(fixed_bbox)) if fixed_bbox is not None else None,
        **source_interpolation_metadata(interpolation),
    }
    if fixed_bbox is None:
        grid.update(
            source_bbox_padding=config.source_bbox_padding,
            source_bbox_outlier_frac=config.source_bbox_outlier_frac,
            source_seed_sampling="subpixel" if int(config.nsub) > 1 else "native",
        )

    adaptation = None
    reference_id = None
    if reference is not None:
        adapt_image_kwargs(reference, expected_n=source.n, source_interpolation=interpolation)
        require_reference_observation(likelihood, reference)
        reference_id = artifact_fingerprint(reference["reference_provenance"])
        if adaptive_reg_enabled(source.adaptive_reg_rho):
            coverage = (
                {"offset": HERMITE_COVERAGE_OFFSET} if interpolation == "cubic_hermite"
                else {"threshold": BILINEAR_COVERAGE_THRESHOLD}
            )
            adaptation = {
                "recipe": "native_source_arc_v1",
                "percentile": ADAPT_REFERENCE_PERCENTILE,
                "normalization_floor": ADAPT_REFERENCE_FLOOR,
                "coverage": coverage,
            }

    fixed_strengths = {}
    for name in ("log_lambda_reg", "adaptive_reg_rho"):
        strength = getattr(source, name)
        if is_fixed(strength):
            fixed_strengths[name] = float(getattr(strength, "value", strength))

    solver = {"type": likelihood.solver_type}
    if likelihood.solver_type == "nnls":
        solver.update(likelihood.nnls_settings())
    if hasattr(likelihood, "preconditioner_type"):
        solver["preconditioner_type"] = likelihood.preconditioner_type
    for name in ("pcg_max_iter", "pcg_rtol"):
        if hasattr(likelihood, name):
            solver[name] = getattr(likelihood, name)
    if likelihood.solver_type == "pnpg":
        for name in ("pnpg_max_iter", "pnpg_rtol", "pnpg_power_iter", "pnpg_comp_rel_tol"):
            solver[name] = getattr(likelihood, name)
    elif likelihood.solver_type == "schur_apg":
        for name in (
            "schur_apg_max_iter",
            "schur_apg_rtol",
            "schur_apg_polish",
            "schur_apg_comp_rel_tol",
            "schur_apg_diag_gap_tol",
        ):
            solver[name] = getattr(likelihood, name)
    initial = getattr(likelihood, "_initial_linear", None)
    if initial is not None:
        solver["initial_linear"] = array_fingerprint(initial)
    position = None
    if likelihood._has_pos_penalty:
        position = {
            "x": np.asarray(likelihood._pos_px).tolist(),
            "y": np.asarray(likelihood._pos_py).tolist(),
            "threshold": float(likelihood._pos_thr),
            "min_log_like": float(likelihood._pos_minl),
        }

    record = {
        "version": 3,
        "source": source.source_settings,
        "update": "fixed" if fixed_bbox is not None else "dynamic",
        "fixed_source_grid": config.fixed_source_grid,
        "adapt_image": config.adapt_image,
        "observation": pixelized_observation_provenance(likelihood),
        "grid": grid,
        "regularization_type": source.regularization_type,
        "adaptive_reg_envelope": getattr(source, "adaptive_reg_envelope", "asinh"),
        "reference_id": reference_id,
        "adaptation": adaptation,
        "evidence_logdet": evidence,
        "evidence_block_size": getattr(likelihood, "evidence_block_size", None) if evidence == "overlap" else None,
        "evidence_slq": (
            {
                "probing_stride": getattr(likelihood, "slq_probing_stride", None),
                "lanczos_steps": getattr(likelihood, "slq_lanczos_steps", None),
                "seed": getattr(likelihood, "slq_seed", None),
            }
            if evidence == "slq"
            else None
        ),
        "block_size": getattr(likelihood, "block_size", None),
        "solver": solver,
        "lens_light_regularization": getattr(likelihood, "lens_light_regularization", getattr(likelihood, "eps_reg", None)),
        "position_likelihood": position,
        "precision": {
            "enable_x64": jax.config.jax_enable_x64,
            "default_matmul": jax.config.jax_default_matmul_precision,
        },
        "lens_mass": _component_parameters(likelihood.phys_model.lens_mass),
        "lens_light": _component_parameters(likelihood.phys_model.lens_light),
        "priors": [asdict(spec) for spec in extract_prior_specs(likelihood)],
        "fixed_strengths": fixed_strengths,
        "sampling": sampling,
        "upstream": dict(upstream or {}),
        "regularization_units": source.regularization_geometry,
    }
    # Without foreground bases the modes are identical. Keep those cache keys stable.
    if record["lens_light"]:
        record["evidence_mode"] = likelihood.evidence_mode
    # Older checkpoints normalized over the fit, even for a smaller arc.
    observation = record["observation"]
    if (observation["arc_mask"] != observation["mask"]
            and adaptive_reg_enabled(source.adaptive_reg_rho)):
        record["adaptive_reg_normalization_region"] = "arc_mask"
    if evidence == "slq" and source.regularization_type == "second-order" and source.n > 6:
        record["evidence_slq"]["factorization"] = likelihood.second_order_slq_factorization
    record = _json_value(record)
    return {**record, "fingerprint": artifact_fingerprint(record)}


def recover_source_reference(likelihood, package, medians, param_names, *, historical_provenance=None):
    """Verify a saved producer and render a missing arc from its fitted pixels.

    Historical packages may supply a separate reconstruction record from
    the original fit. Its observation, source grid, pixels and fitted point
    must all match before rendering.
    """
    import caskade as ck
    import jax.numpy as jnp

    from .source import source_bboxes_match

    interpolation = getattr(likelihood.source_model, "interpolation", "bilinear")
    n = int(likelihood.source_model.n)
    if "reference_provenance" not in package and historical_provenance is not None:
        package = {**package, "reference_provenance": historical_provenance}
    record = _validate_reference(package, n, interpolation)
    require_reference_observation(likelihood, package)
    theta = jnp.asarray([medians[name] for name in param_names])
    if record["parent_point"] != _parent_point(likelihood, theta, param_names):
        raise ValueError("Source reference does not match the fitted producer point.")
    if likelihood._fixed_source_bbox is None:
        expected_seed_sampling = (
            "subpixel" if int(likelihood.sim_obj.sim_config.nsub) > 1 else "native"
        )
        if record.get("producer_source_seed_sampling", "native") != expected_seed_sampling:
            raise ValueError(
                "Source reference uses a different seed sampling rule. Refit the producer stage."
            )

    from TinyLensGpu.ObservationModel.LensImage.source_record import matches_source_stage

    if not matches_source_stage(likelihood, record):
        raise ValueError("Source reference has different source model settings.")

    if package.get("adapt_image") is not None:
        adapt_image_kwargs(package, expected_n=n, source_interpolation=interpolation)
        with ck.ActiveContext(likelihood):
            if len(param_names):
                likelihood.fill_params(theta)
            bbox = likelihood.infer_source_bbox()
        if not source_bboxes_match(bbox, package["source_bbox"]):
            raise ValueError("Source grid does not match the historical source package.")
        return package

    pixels = jnp.asarray(package["source_pixels"], dtype=np.dtype(record["source_dtype"]))
    with ck.ActiveContext(likelihood):
        if len(param_names):
            likelihood.fill_params(theta)
        arc, _, bbox = likelihood.reconstruct_component_images(
            pixels, package.get("lens_light_intensities"),
        )
    if not source_bboxes_match(bbox, package["source_bbox"]):
        raise ValueError("Rendered source grid does not match the historical source package.")
    arc = _native_arc(arc, likelihood.image_data.shape)
    return {
        **package,
        "adapt_image": arc,
        "reference_provenance": {
            **record,
            "source_bbox_dtype": str(np.asarray(bbox).dtype),
            "adapt_image": array_fingerprint(arc),
        },
    }
