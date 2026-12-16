"""Arc selection in sampler checkpoints and producer-stage recovery."""

import numpy as np
import pytest

from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, Shear


@pytest.mark.unit
def test_legacy_m1_producer_recovery_rejects_stale_native_seed_bbox():
    """Legacy pre-objective M1 checkpoints must verify both seed sampling rule and inferred bbox."""
    from TinyLensGpu.Inference import ParamU
    from TinyLensGpu.example_support.adaptation import pixelized_objective_provenance
    from TinyLensGpu.example_support.pixelized_stage_cache import (
        matching_pixelized_checkpoint,
        recover_pixelized_producer,
    )
    from TinyLensGpu.example_support.source import export_source_package

    npix, dpix, source_n = 8, 0.16, 6
    mask = np.zeros((npix, npix), dtype=bool)
    psf = np.ones((3, 3), dtype=np.float32) / 9
    image = np.ones((npix, npix), dtype=np.float32) * 0.5
    noise = np.full_like(image, 0.05)

    def _build(nsub=4, fixed_source_bbox=None, source_bbox_padding=0.0):
        src = PixelizedSourceModel(
            n=source_n,
            interpolation="bilinear",
            regularization_type="first-order",
            log_lambda_reg=ParamU(
                "log_lambda_reg", 1.0,
                prior_type="uniform", prior_settings=[-5.0, 5.0], limits=(-5.0, 5.0),
            ),
        )
        src.log_lambda_reg.to_dynamic()
        phys = PhysicalModel(lens_mass=[], source_light=[src], lens_light=[])
        return PixelizedImageProbModelOperator(
            image_data=image,
            noise_map=noise,
            psf_kernel=psf,
            dpix=dpix,
            nsub=nsub,
            phys_model=phys,
            mask=mask,
            fixed_source_bbox=fixed_source_bbox,
            source_bbox_padding=source_bbox_padding,
            evidence_logdet="block",
        )

    medians = {"log_lambda_reg": 1.0}
    names = ["log_lambda_reg"]

    current = _build(nsub=4)
    objective = pixelized_objective_provenance(current)

    # 1. Matching dynamic subpixel producer (with recorded seed sampling rule) succeeds.
    matching_pkg = export_source_package(
        current, medians, names, n=source_n, record_adapt_image=True,
    )
    assert matching_pkg["reference_provenance"]["producer_source_seed_sampling"] == "subpixel"
    matching_pkg["log_lambda_best"] = 1.0
    matching_pkg["lambda_best"] = float(np.exp(1.0))
    matching_ckpt = {"extra": {"s1": matching_pkg}}
    assert matching_pixelized_checkpoint(matching_ckpt, objective, "m1", producer=True) is matching_ckpt
    assert recover_pixelized_producer(current, matching_ckpt, "s1", medians, names) is matching_pkg

    # Old producer metadata hashed the two masks separately. Its original
    # fingerprint must be checked before converting to a single selection.
    from copy import deepcopy

    from TinyLensGpu.utils.provenance import array_fingerprint, artifact_fingerprint

    legacy = deepcopy(matching_pkg)
    provenance = legacy["reference_provenance"]
    observation = provenance["observation"]
    fingerprint = observation.pop("arc_mask")
    observation.update(source_seed_mask=fingerprint, source_support_mask=fingerprint)
    record = provenance["source_record"]
    record["version"] = 1
    raw = record["observation"]
    arc = raw.pop("arc_mask")
    raw.update(source_seed_mask=arc, source_support_mask=arc)
    record.pop("fingerprint")
    record["fingerprint"] = artifact_fingerprint(record)
    provenance["producer_source"]["geometry"] = artifact_fingerprint(
        (None, None, 0.0, 0.0, dpix, 4, arc, arc, mask, noise, None)
    )
    checkpoint = {"extra": {"s1": legacy}}
    assert recover_pixelized_producer(current, checkpoint, "s1", medians, names) is legacy
    observation["source_support_mask"] = array_fingerprint(~arc)
    with pytest.raises(ValueError, match="mask provenance"):
        recover_pixelized_producer(current, checkpoint, "s1", medians, names)

    # 2. Legacy nsub>1 dynamic checkpoint missing producer_source_seed_sampling is rejected
    #    even when the median point's source_bbox happens to coincide.
    legacy_missing_rule_prov = dict(matching_pkg["reference_provenance"])
    legacy_missing_rule_prov.pop("producer_source_seed_sampling")
    legacy_missing_rule_pkg = {**matching_pkg, "reference_provenance": legacy_missing_rule_prov}
    legacy_missing_rule_ckpt = {"extra": {"s1": legacy_missing_rule_pkg}}
    assert (
        matching_pixelized_checkpoint(legacy_missing_rule_ckpt, objective, "m1", producer=True)
        is legacy_missing_rule_ckpt
    )
    with pytest.raises(ValueError, match="seed sampling rule"):
        recover_pixelized_producer(current, legacy_missing_rule_ckpt, "s1", medians, names)

    # 3. Legacy checkpoint with matching seed sampling rule but different bbox (e.g. old padding)
    #    is still caught by the inferred-bbox check.
    padded_producer = _build(nsub=4, source_bbox_padding=0.05)
    padded_pkg = export_source_package(
        padded_producer, medians, names, n=source_n, record_adapt_image=True,
    )
    padded_pkg["log_lambda_best"] = 1.0
    padded_pkg["lambda_best"] = float(np.exp(1.0))
    padded_ckpt = {"extra": {"s1": padded_pkg}}
    # Current producer metadata fingerprints the padding before checking bounds.
    with pytest.raises(ValueError, match="different source model settings"):
        recover_pixelized_producer(current, padded_ckpt, "s1", medians, names)
    # A stale box must still be rejected if the recorded settings match.
    padded_pkg["reference_provenance"]["producer_source"] = (
        matching_pkg["reference_provenance"]["producer_source"]
    )
    with pytest.raises(ValueError, match="Source grid does not match"):
        recover_pixelized_producer(current, padded_ckpt, "s1", medians, names)

    # 4. Legacy nsub=1 dynamic checkpoint missing producer_source_seed_sampling remains compatible.
    native_model = _build(nsub=1)
    native_pkg = export_source_package(
        native_model, medians, names, n=source_n, record_adapt_image=True,
    )
    assert native_pkg["reference_provenance"]["producer_source_seed_sampling"] == "native"
    native_legacy_prov = dict(native_pkg["reference_provenance"])
    native_legacy_prov.pop("producer_source_seed_sampling")
    native_legacy_pkg = {
        **native_pkg,
        "reference_provenance": native_legacy_prov,
        "log_lambda_best": 1.0,
        "lambda_best": float(np.exp(1.0)),
    }
    native_legacy_ckpt = {"extra": {"s1": native_legacy_pkg}}
    assert recover_pixelized_producer(native_model, native_legacy_ckpt, "s1", medians, names) is native_legacy_pkg


@pytest.mark.unit
def test_checkpoint_provenance_tracks_arc_mask_and_seed_sampling():
    """Checkpoint provenance fingerprints change when toggling arc_mask or subpixel seed."""
    from TinyLensGpu.example_support.adaptation import (
        artifact_fingerprint,
        pixelized_objective_provenance,
        pixelized_observation_provenance,
    )

    data_mask = np.eye(16, dtype=bool)
    arc_mask = data_mask | data_mask[::-1]
    psf = np.ones((3, 3), dtype=np.float32) / 9
    image = np.zeros((16, 16), dtype=np.float32)
    noise = np.full_like(image, 0.05)

    def _dyn_phys():
        phys = PhysicalModel(
            lens_mass=[Shear(0.1, 0.0)],
            source_light=[PixelizedSourceModel(n=8, log_lambda_reg=2.5)],
        )
        phys.source_light[0].log_lambda_reg.to_dynamic()
        return phys

    m_plain = PixelizedImageProbModelOperator(
        image_data=image, noise_map=noise, psf_kernel=psf, dpix=0.1, nsub=2,
        phys_model=_dyn_phys(),
        mask=data_mask,
    )
    m_support = PixelizedImageProbModelOperator(
        image_data=image, noise_map=noise, psf_kernel=psf, dpix=0.1, nsub=2,
        phys_model=_dyn_phys(),
        mask=data_mask, arc_mask=arc_mask,
    )
    obs_plain = pixelized_observation_provenance(m_plain)
    obs_support = pixelized_observation_provenance(m_support)
    assert obs_plain["arc_mask"] == obs_plain["mask"]
    assert obs_support["arc_mask"] != obs_support["mask"]
    assert artifact_fingerprint(obs_plain) != artifact_fingerprint(obs_support)

    obj_plain = pixelized_objective_provenance(m_plain)
    obj_support = pixelized_objective_provenance(m_support)
    assert obj_plain["grid"]["source_seed_sampling"] == "subpixel"
    assert artifact_fingerprint(obj_plain) != artifact_fingerprint(obj_support)

    m_native = PixelizedImageProbModelOperator(
        image_data=image, noise_map=noise, psf_kernel=psf, dpix=0.1, nsub=1,
        phys_model=_dyn_phys(),
        mask=data_mask, arc_mask=arc_mask,
    )
    assert pixelized_objective_provenance(m_native)["grid"]["source_seed_sampling"] == "native"

    from TinyLensGpu.example_support.pixelized_stage_cache import matching_pixelized_checkpoint

    def old_checkpoint(support):
        obs = dict(obs_support)
        obs["source_seed_mask"] = obs.pop("arc_mask")
        obs["source_support_mask"] = support
        old = {**obj_support, "version": 2, "observation": obs}
        old.pop("fingerprint")
        old["fingerprint"] = artifact_fingerprint(old)
        return {"extra": {"objective": old}}

    same = old_checkpoint(obs_support["arc_mask"])
    assert matching_pixelized_checkpoint(same, obj_support, "c") is same
    for different in (None, obs_plain["mask"]):
        assert matching_pixelized_checkpoint(old_checkpoint(different), obj_support, "c") is None
    same["extra"]["objective"]["fingerprint"] = "stale"
    assert matching_pixelized_checkpoint(same, obj_support, "c") is None
