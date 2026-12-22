"""Recovery checks for pixelized survey stages and their reference producers."""

from numbers import Integral

from .adaptation import artifact_fingerprint, matches_pixelized_objective, recover_source_reference


def load_pixelized_checkpoint(load_stage, output_dir, tag, *, resume):
    """Read an existing stage when the workflow requested recovery."""
    if resume and (output_dir / f"stage_{tag}.pkl").exists():
        return load_stage(tag)
    return None


def pixelized_stage_identity(payload):
    """Identify the recorded stage without including elapsed wall time."""
    extra = {key: value for key, value in payload["extra"].items() if key != "time_taken"}
    return artifact_fingerprint({**payload, "extra": extra})


def matching_pixelized_checkpoint(cached, objective, tag, *, producer=False):
    """Reuse a matching fit or let the caller verify a historical producer."""
    if cached is None:
        return None
    saved = (cached.get("extra") or {}).get("objective")
    # A pre-objective producer cannot establish how fitted lens light was scored.
    legacy_producer = producer and saved is None and not objective.get("lens_light")
    if matches_pixelized_objective(saved, objective) or legacy_producer:
        return cached
    print(f"[stage-{tag.upper()}] cached objective differs; recomputing.")
    return None


def recover_pixelized_producer(likelihood, cached, source_key, medians, names):
    """Recover the reference from a verified producer without fitting pixels."""
    extra = cached["extra"]
    package = extra[source_key]
    if float(package["log_lambda_best"]) != float(medians["log_lambda_reg"]):
        raise ValueError("Saved source regularization differs from its fitted point.")
    return recover_source_reference(
        likelihood, package, medians, names,
        historical_provenance=extra.get("source_reconstruction_provenance"),
    )


def plot_cached_pixelized_stage(
    plot, output_dir, tag, likelihood, medians, names, *, producer=None,
):
    """Recreate a missing plot using the cached stage's scoring settings."""
    from TinyLensGpu.ObservationModel.LensImage.inversion_result import (
        InvalidReconstructionError,
    )

    path = output_dir / f"stage_{tag}_model.png"
    if path.exists():
        return
    try:
        if producer is not None:
            package, build = producer
            record = package["reference_provenance"]
            score = record["producer_evidence_logdet"]
            tile = record.get("producer_evidence_block_size") or likelihood.evidence_block_size
            slq = record.get("producer_evidence_slq")
            if score == "slq":
                fields_ok = isinstance(slq, dict) and all(
                    isinstance(slq.get(field), Integral)
                    and not isinstance(slq.get(field), bool)
                    for field in ("probing_stride", "lanczos_steps", "seed")
                )
                if (
                    not fields_ok
                    or slq["probing_stride"] <= 0
                    or slq["lanczos_steps"] <= 0
                    or slq["seed"] < 0
                ):
                    raise ValueError(
                        "Missing or invalid saved SLQ settings; "
                        "cannot reproduce producer plot."
                    )
            current_slq = (
                {
                    "probing_stride": getattr(likelihood, "slq_probing_stride", None),
                    "lanczos_steps": getattr(likelihood, "slq_lanczos_steps", None),
                    "seed": getattr(likelihood, "slq_seed", None),
                }
                if likelihood.evidence_logdet == "slq"
                else None
            )
            if (score, tile, slq) != (
                likelihood.evidence_logdet,
                likelihood.evidence_block_size,
                current_slq,
            ):
                kwargs = {"evidence_logdet": score, "evidence_block_size": tile}
                if score == "slq":
                    kwargs.update({
                        "slq_probing_stride": slq["probing_stride"],
                        "slq_lanczos_steps": slq["lanczos_steps"],
                        "slq_seed": slq["seed"],
                    })
                likelihood = build(**kwargs)
                if likelihood.evidence_logdet != score:
                    raise ValueError(
                        f"Producer builder did not preserve saved evidence method: "
                        f"expected {score!r}, got {likelihood.evidence_logdet!r}"
                    )
                if score == "slq":
                    rebuilt_slq = {
                        "probing_stride": getattr(likelihood, "slq_probing_stride", None),
                        "lanczos_steps": getattr(likelihood, "slq_lanczos_steps", None),
                        "seed": getattr(likelihood, "slq_seed", None),
                    }
                    if rebuilt_slq != slq:
                        raise ValueError(
                            f"Producer builder did not preserve saved SLQ settings: "
                            f"expected {slq}, got {rebuilt_slq}"
                        )
                elif score == "overlap" and likelihood.evidence_block_size != tile:
                    raise ValueError(
                        f"Producer builder did not preserve saved overlap block size: "
                        f"expected {tile}, got {likelihood.evidence_block_size}"
                    )
        plot(f"stage-{tag.upper()}", likelihood, medians, names, str(path))
    except InvalidReconstructionError:
        raise
    except Exception as err:
        print(f"[stage-{tag.upper()}] re-plotting failed (non-fatal): {err}")
