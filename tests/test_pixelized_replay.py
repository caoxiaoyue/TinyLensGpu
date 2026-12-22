"""Replay actual diagnostic records at the fitted parameter point."""

import pickle

import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.Inference import StagePosterior
from TinyLensGpu.ObservationModel import PixelizedImageProbModel, replay_source_fit
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import PhysicalModel, PixelizedSourceModel, Shear
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFConfig
from TinyLensGpu.utils.provenance import artifact_fingerprint


def make_fit(adaptive, fixed=None, *, mix_config=None, rho=1.2, **solver):
    image = np.arange(36, dtype=np.float32).reshape(6, 6) / 36
    mask = np.eye(6, dtype=bool)
    source = PixelizedSourceModel(
        4,
        log_lambda_reg=0.1,
        strength_prior="calibrated" if adaptive else "historical",
        regularization_geometry="metric_energy" if adaptive else "pixel",
        regularization_type="first-order" if adaptive else "second-order",
        adaptive_reg_weighting_scheme="derivative" if adaptive else "node",
        adaptive_reg_envelope="pow1",
        adaptive_reg_rho=rho,
        source_grid_type="mixture_cdf" if adaptive else "uniform",
        mixture_cdf_config=(mix_config or MixtureCDFConfig(kernels_per_axis=5)) if adaptive else None,
        adaptive_reg_projection_n=3,
        interpolation="cubic_hermite",
    )
    source.log_lambda_reg.to_dynamic()
    backend = PixelizedImageProbModelOperator if adaptive else PixelizedImageProbModel
    options = (
        dict(slq_seed=13, fixed_source_grid=fixed)
        if adaptive
        else dict(fixed_source_bbox=(-1.0, 1.0, -1.0, 1.0))
    )
    return backend(
        image,
        np.full_like(image, 0.1),
        np.ones((1, 1)),
        0.2,
        PhysicalModel(lens_mass=[Shear(0.1, 0.03)], source_light=[source]),
        mask=mask,
        arc_mask=mask | mask[::-1],
        nsub=2,
        adapt_image=image**2,
        **options, **solver,
    )


def test_dense_nnls_replay_requires_original_settings():
    from TinyLensGpu.ObservationModel import FastNNLSOptions

    model = make_fit(
        False, solver_type="nnls", compact_psf=False, structured_prior=False,
        fast_nnls_options=FastNNLSOptions("jax", logdet_pivot_max=256.0),
    )
    assert isinstance(model, PixelizedImageProbModel)
    _, info = model.evaluate_with_diagnostics(jnp.array([0.7]))  # Caskade parameter vector
    record = info.source_record
    mass = [Shear(0.1, 0.03)]
    replay, _ = replay_source_fit(record, lens_mass=mass)
    assert isinstance(replay, PixelizedImageProbModel)
    assert replay.nnls_settings() == model.nnls_settings()
    legacy = {k: v for k, v in record.items() if k != "fingerprint"}
    legacy["solver"] = {k: v for k, v in record["solver"].items() if k not in model.nnls_settings()}
    legacy["fingerprint"] = artifact_fingerprint(legacy)
    with pytest.raises(ValueError, match="Refit"):
        replay_source_fit(legacy, lens_mass=mass)


@pytest.mark.parametrize("adaptive", [False, True])
def test_replay_fitted_source(adaptive):
    fit = make_fit(adaptive)
    result, diagnostics = fit.evaluate_with_diagnostics(jnp.array([0.7]))
    record = pickle.loads(pickle.dumps(diagnostics.source_record))

    assert record["update"] == ("dynamic" if adaptive else "fixed")
    assert record["strengths"]["log_lambda_reg"]["value"] == pytest.approx(0.7)
    if adaptive:
        np.testing.assert_allclose(
            record["strengths"]["log_lambda_reg"]["limits"], np.log([1e-3, 1e5])
        )
        assert record["solver"]["slq_seed"] == 13
    replay, theta = replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])
    repeated, check = replay.evaluate_with_diagnostics(theta)
    assert record["solver"]["evidence_mode"] == replay.evidence_mode == "source_only"
    assert diagnostics.valid and check.valid
    np.testing.assert_allclose(repeated.source_grid.x_axis, result.source_grid.x_axis)
    # Float32 CUDA reductions can differ by a few ulps on host round trips.
    np.testing.assert_allclose(repeated.source_pixels, result.source_pixels, atol=2e-6)
    np.testing.assert_allclose(repeated.log_evidence, result.log_evidence, rtol=2e-6)


def test_pre_mode_record_replays_joint_score():
    fit = make_fit(False, evidence_mode="joint", lens_light_regularization=1e-6)
    _, diag = fit.evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(diag.source_record)
    record.pop("fingerprint")
    record["solver"] = dict(record["solver"])
    assert record["solver"].pop("evidence_mode") == "joint"
    record["fingerprint"] = artifact_fingerprint(record)
    replay, _ = replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])
    assert isinstance(replay, PixelizedImageProbModel)
    assert replay.evidence_mode == "joint" and replay.eps_reg == 1e-6


def test_legacy_masks_migrate_only_when_rendering_is_identical():
    fit = make_fit(False, rho=0.0)
    _, diagnostics = fit.evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(diagnostics.source_record)
    assert record.pop("version") == 3
    record.pop("fingerprint")
    assert record.pop("adaptive_reg_normalization_region") == "arc_mask"
    observation = dict(record["observation"])
    arc = observation.pop("arc_mask")

    def replay(**changes):
        legacy = {**record, "version": 1, "observation": {**observation, **changes}}
        legacy["fingerprint"] = artifact_fingerprint(legacy)
        return replay_source_fit(legacy, lens_mass=[Shear(0.1, 0.03)])[0]

    restored = replay(source_seed_mask=arc, source_support_mask=arc)
    np.testing.assert_array_equal(restored.sim_obj.arc_mask, arc)
    # Delta PSF: no extra halo rays when the seed is the entire fit.
    np.testing.assert_array_equal(replay().sim_obj.arc_mask, observation["mask"])
    with pytest.raises(ValueError, match="masks differ"):
        replay(source_seed_mask=arc, source_support_mask=observation["mask"])
    with pytest.raises(ValueError, match="PSF rendering"):
        replay(source_seed_mask=arc)
    with pytest.raises(ValueError, match="PSF rendering"):
        replay(psf_kernel=np.ones((3, 3)) / 9)


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_adaptive_replay_requires_equal_masks(version):
    _, info = make_fit(False).evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(info.source_record)
    record.pop("fingerprint")
    assert record.pop("adaptive_reg_normalization_region") == "arc_mask"
    record["version"] = version
    obs = dict(record["observation"])
    arc = obs.pop("arc_mask")

    def replay(region):
        masks = (
            dict(arc_mask=region)
            if version == 2
            else dict(source_seed_mask=region, source_support_mask=region)
        )
        saved = {**record, "observation": {**obs, **masks}}
        saved["fingerprint"] = artifact_fingerprint(saved)
        return replay_source_fit(saved, lens_mass=[Shear(0.1, 0.03)])

    with pytest.raises(ValueError, match="Legacy adaptive normalization"):
        replay(arc)
    replay(obs["mask"])


def test_v3_replay_requires_arc_mask_normalization_region():
    _, info = make_fit(False, rho=0.0).evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(info.source_record)
    record.pop("fingerprint")
    record["adaptive_reg_normalization_region"] = "mask"
    record["fingerprint"] = artifact_fingerprint(record)
    with pytest.raises(ValueError, match="adaptive normalization region"):
        replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])


def test_stale_fingerprint_rejects_before_normalization_semantics():
    _, info = make_fit(False, rho=0.0).evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(info.source_record)
    record["adaptive_reg_normalization_region"] = "mask"
    with pytest.raises(ValueError, match="inconsistent source record"):
        replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])


def test_legacy_v2_dynamic_zero_rho_rejects_narrow_arc():
    _, info = make_fit(False, rho=0.0).evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(info.source_record)
    record.pop("fingerprint")
    assert record.pop("adaptive_reg_normalization_region") == "arc_mask"
    record["version"] = 2
    record["strengths"] = dict(record["strengths"])
    record["strengths"]["adaptive_reg_rho"] = {"value": 0.0, "dynamic": True}
    record["fingerprint"] = artifact_fingerprint(record)
    with pytest.raises(ValueError, match="Legacy adaptive normalization"):
        replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])


def test_replay_pre_rename_mixcdf_preserves_snr_weights():
    config = MixtureCDFConfig(weighting="snr", power=2, snr_threshold=1.5)
    fit = make_fit(True, mix_config=config)
    _, diagnostics = fit.evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(diagnostics.source_record)
    source = record["source"]
    source["adaptive_reg_weighting"] = source.pop("adaptive_reg_weighting_scheme")
    mix = source["mixture_cdf_config"]
    mix.pop("weighting")
    mix["seed_power"] = mix.pop("power")
    mix["seed_snr_threshold"] = mix.pop("snr_threshold")
    record.pop("fingerprint")
    record["fingerprint"] = artifact_fingerprint(record)
    replay, _ = replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])
    assert replay.source_model.mixture_cdf_config == config
    assert "seed_power" in mix


def test_strength_transfer_requires_original_convention():
    fit = make_fit(False)
    samples, weights = np.array([[0.4], [0.7]]), np.array([0.3, 0.7])
    stage = StagePosterior.from_likelihood(fit, samples, weights)
    saved = stage.schema()
    restored = StagePosterior.from_schema(samples, weights, **saved)
    for strength in (
        restored.fixed("log_lambda_reg"),
        restored.gaussian(
            "log_lambda_reg", model="PixelizedSource", attr="log_lambda_reg"
        ),
    ):
        source = PixelizedSourceModel(
            4,
            log_lambda_reg=strength,
            regularization_geometry="pixel",
            regularization_type="second-order",
            adaptive_reg_weighting_scheme="node",
            adaptive_reg_envelope="pow1",
            adaptive_reg_projection_n=3,
            interpolation="cubic_hermite",
        )
        assert source.log_lambda_reg is strength
        if strength.dynamic:
            np.testing.assert_allclose(strength.limits, np.log([1e-3, 1e4]))
        with pytest.raises(ValueError, match="convention"):
            PixelizedSourceModel(
                4, log_lambda_reg=strength, regularization_geometry="metric_energy"
            )
    with pytest.raises(ValueError, match="source metadata"):
        StagePosterior.from_schema(
            samples, weights, param_names=["log_lambda_reg"]
        ).fixed("log_lambda_reg")


def test_fixed_mixcdf_replay_preserves_map_and_rejects_incomplete_record():
    reference, _ = make_fit(True).evaluate_with_diagnostics(jnp.array([0.2]))
    result, info = make_fit(True, reference.source_grid).evaluate_with_diagnostics(
        jnp.array([0.8])
    )
    record = pickle.loads(pickle.dumps(info.source_record))
    assert record["update"] == "fixed"
    model, theta = replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])
    replay = model.evaluate(theta)
    np.testing.assert_allclose(replay.source_pixels, result.source_pixels, atol=2e-6)
    np.testing.assert_allclose(replay.log_evidence, result.log_evidence, rtol=2e-6)
    record["source"].pop("adaptive_reg_weighting_scheme")
    with pytest.raises(ValueError, match="source record"):
        replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])


@pytest.mark.parametrize("backend", [PixelizedImageProbModel, PixelizedImageProbModelOperator])
def test_fresh_uniform_fit_records_resolved_defaults(backend):
    image = np.arange(36, dtype=np.float32).reshape(6, 6) / 36
    source = PixelizedSourceModel(4, log_lambda_reg=0.1)
    source.log_lambda_reg.to_dynamic()
    model = backend(
        image, np.full_like(image, 0.1), np.ones((1, 1)), 0.2,
        PhysicalModel(lens_mass=[Shear(0.1, 0.03)], source_light=[source]),
    )
    result, info = model.evaluate_with_diagnostics(jnp.array([0.7]))
    record = info.source_record
    assert info.valid
    assert record["update"] == "dynamic"
    assert record["observation"]["nsub"] == 1
    assert record["strengths"]["adaptive_reg_rho"]["value"] == 0
    np.testing.assert_allclose(record["strengths"]["log_lambda_reg"]["limits"], np.log([1e-3, 1e5]))
    assert record["source"] == dict(
        n=4, source_grid_type="uniform", mixture_cdf_config=None,
        interpolation="bilinear", regularization_geometry="metric_energy",
        regularization_type="first-order", adaptive_reg_weighting_scheme="derivative",
        adaptive_reg_envelope="asinh", adaptive_reg_projection_n=4,
    )
    replay, theta = replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])
    repeated = replay.evaluate(theta)
    np.testing.assert_allclose(repeated.source_pixels, result.source_pixels, atol=2e-6)
    np.testing.assert_allclose(repeated.log_evidence, result.log_evidence, rtol=2e-6)


def test_legacy_record_cannot_inherit_new_defaults():
    _, info = make_fit(False).evaluate_with_diagnostics(jnp.array([0.7]))
    record = dict(info.source_record)
    record.pop("fingerprint")
    # Simulate a producer whose own intact schema omitted the convention.
    record["source"] = dict(record["source"])
    record["source"].pop("adaptive_reg_weighting_scheme")
    record["fingerprint"] = artifact_fingerprint(record)
    with pytest.raises(ValueError, match="source record"):
        replay_source_fit(record, lens_mass=[Shear(0.1, 0.03)])


def test_renamed_strength_requires_source_metadata():
    stage = StagePosterior.from_schema(
        np.array([[0.1], [0.2]]), np.ones(2), param_names=["lambda_m1"]
    )
    with pytest.raises(ValueError, match="source metadata"):
        stage.fixed("lambda_m1", target="log_lambda_reg")
    with pytest.raises(ValueError, match="source metadata"):
        stage.gaussian(
            "lambda_m1", model="PixelizedSource", attr="log_lambda_reg",
            target="log_lambda_reg",
        )
