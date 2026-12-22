"""Stage transfers and cache identity for adaptive source packages."""

import numpy as np
import pytest

from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import GaussianEllipse, PixelizedSourceModel, PhysicalModel, Shear
from TinyLensGpu.example_support import (
    adapt_image_kwargs,
    export_source_package,
    pixelized_objective_provenance,
    recover_source_reference,
    require_stage_source,
    stage_source_metadata,
)
from TinyLensGpu.example_support.pixelized_stage_cache import matching_pixelized_checkpoint
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFConfig
from TinyLensGpu.utils.provenance import artifact_fingerprint


def fit(*, fraction=0.8, reference=1.0, solver=None, backend=PixelizedImageProbModel,
        lens_light=None, **settings):
    image = np.arange(36).reshape(6, 6) / 36
    source = PixelizedSourceModel(
        4,
        **{
            "source_grid_type": "mixture_cdf",
            "mixture_cdf_config": MixtureCDFConfig(mixing_fraction=fraction),
            "regularization_geometry": "metric_energy",
            "regularization_type": "first-order",
            "adaptive_reg_weighting_scheme": "derivative",
            "log_lambda_reg": 0.5,
            **settings,
        }
    )
    source.log_lambda_reg.to_dynamic()
    return backend(
        image,
        np.full_like(image, 0.1),
        np.ones((1, 1)),
        0.2,
        PhysicalModel(lens_mass=[Shear(0.1, 0.03)], source_light=[source], lens_light=lens_light),
        adapt_image=image**2 * reference,
        **(solver or {}),
    )


def test_dense_nnls_checkpoint_identity():
    from TinyLensGpu.ObservationModel import FastNNLSOptions

    def objective(**options):
        return pixelized_objective_provenance(fit(solver=dict(solver_type="nnls", **options)))

    current = objective()
    legacy = {k: v for k, v in current.items() if k != "fingerprint"}
    legacy["solver"] = {"type": "nnls"}
    legacy["fingerprint"] = artifact_fingerprint(legacy)
    for different in (
        legacy, objective(compact_psf=False), objective(structured_prior=False),
        objective(fast_nnls_options=FastNNLSOptions("jax")),
        objective(fast_nnls_options=FastNNLSOptions(logdet_pivot_max=256.0)),
    ):
        cached = {"extra": {"objective": different}}
        assert matching_pixelized_checkpoint(cached, current, "s") is None


@pytest.mark.parametrize("backend", [PixelizedImageProbModel, PixelizedImageProbModelOperator])
def test_foreground_checkpoint_requires_matching_evidence_mode(backend):
    def build(mode):
        light = GaussianEllipse(flux=1.0, sigma=0.2, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)
        return fit(backend=backend, lens_light=[light], solver={"evidence_mode": mode})

    current = build("source_only")
    objective = pixelized_objective_provenance(current)
    same = {"extra": stage_source_metadata(build("source_only"))}
    assert matching_pixelized_checkpoint(same, objective, "s") is same
    require_stage_source(same, current)

    joint = stage_source_metadata(build("joint"))
    assert joint["objective"]["fingerprint"] != objective["fingerprint"]
    legacy = {k: v for k, v in joint["objective"].items() if k not in ("fingerprint", "evidence_mode")}
    legacy["fingerprint"] = artifact_fingerprint(legacy)
    for saved in (joint["objective"], legacy, None):
        cached = {"extra": {**joint, "objective": saved}}
        assert matching_pixelized_checkpoint(cached, objective, "s", producer=True) is None
        with pytest.raises(ValueError, match="objective"):
            require_stage_source(cached, current)


def test_export_and_freeze_physical_maps():
    model = fit()
    point = {"log_lambda_reg": 0.3}
    package = export_source_package(
        model, point, list(point), n=4, record_adapt_image=True
    )
    assert not np.allclose(
        np.diff(package["source_x_axis"]), np.diff(package["source_x_axis"])[0]
    )
    assert (
        package["reference_provenance"]["producer_regularization_units"]
        == "metric_energy"
    )
    assert recover_source_reference(model, package, point, list(point)) is package
    kwargs = adapt_image_kwargs(package, expected_n=4, use_reference_bbox=True)
    np.testing.assert_allclose(
        kwargs["fixed_source_grid"].x_axis, package["source_x_axis"]
    )
    assert "fixed_source_bbox" not in kwargs
    with pytest.raises(ValueError, match="source record"):
        package["reference_provenance"].pop("source_record")
        adapt_image_kwargs(package, expected_n=4)


@pytest.mark.parametrize(
    "change",
    [
        {"fraction": 0.3},
        {"reference": 0.5},
        {"adaptive_reg_projection_n": 3},
        {"regularization_geometry": "pixel"},
        {"adaptive_reg_weighting_scheme": "node"},
        {"strength_prior": "historical"},
    ],
)
def test_checkpoint_changes_with_source_objective(change):
    objective = pixelized_objective_provenance(fit())
    cached = {"extra": {"objective": objective}}
    assert (
        matching_pixelized_checkpoint(
            cached, pixelized_objective_provenance(fit()), "s"
        )
        is cached
    )
    changed = pixelized_objective_provenance(fit(**change))
    assert matching_pixelized_checkpoint(cached, changed, "s") is None


def test_recovery_rejects_changed_input_arc_even_with_same_bounds():
    point = {"log_lambda_reg": 0.3}
    package = export_source_package(
        fit(), point, list(point), n=4, record_adapt_image=True
    )
    with pytest.raises(ValueError, match="source model"):
        recover_source_reference(fit(reference=0.7), package, point, list(point))


@pytest.mark.parametrize("include_schema", [True, False])
def test_saved_posterior_transfers_strength_to_operator(tmp_path, include_schema):
    from TinyLensGpu.Inference import StagePosterior
    from TinyLensGpu.example_support import (
        StageStorageConfig,
        save_stage,
        load_stage,
        stage_from_payload,
    )

    model = fit()
    stage = StagePosterior.from_likelihood(model, np.array([[0.3]]), np.ones(1))
    config = StageStorageConfig(tmp_path, include_schema)
    save_stage(
        config,
        "adaptive",
        stage.samples,
        stage.weights,
        stage.param_names,
        0.0,
        stage=stage,
    )
    restored = stage_from_payload(load_stage(config, "adaptive"))
    strength = restored.fixed("log_lambda_reg")
    source = PixelizedSourceModel(
        4,
        log_lambda_reg=strength,
        regularization_geometry="metric_energy",
        regularization_type="first-order",
        adaptive_reg_weighting_scheme="derivative",
        source_grid_type="mixture_cdf",
        mixture_cdf_config=MixtureCDFConfig(mixing_fraction=0.8),
    )
    replay = PixelizedImageProbModelOperator(
        model.image_data,
        model.noise_map,
        np.ones((1, 1)),
        0.2,
        PhysicalModel(lens_mass=[Shear(0.1, 0.03)], source_light=[source]),
        adapt_image=model.image_data**2,
    )
    _, diagnostics = replay.evaluate_with_diagnostics()
    assert diagnostics.lambda_reg == pytest.approx(np.exp(0.3))


def test_resume_requires_matching_source_settings():
    current = fit()
    payload = {"extra": {
        "source_settings": current.source_model.source_settings,
        "objective": pixelized_objective_provenance(current),
    }}
    require_stage_source(payload, fit())
    for changed in (fit(strength_prior="historical"), fit(fraction=0.3)):
        with pytest.raises(ValueError, match="objective"):
            require_stage_source(payload, changed)
    del payload["extra"]["objective"]
    with pytest.raises(ValueError, match="objective"):
        require_stage_source(payload, current)


@pytest.mark.parametrize("x64,legacy,method", [
    (False, False, "paired_slq"),
    (True, False, "cyclic_reduction"),
    (False, True, "cyclic_reduction_qr_fallback"),
])
def test_second_order_slq_provenance(x64, legacy, method):
    import jax
    from TinyLensGpu.Inference import ParamU

    with jax.experimental.enable_x64(x64):
        # Traced ray coordinates can promote the precision above the image dtype.
        image = np.ones((6, 6), dtype=np.float32)
        source = PixelizedSourceModel(
            8, regularization_type="second-order",
            regularization_geometry="pixel" if legacy else "metric_energy",
            adaptive_reg_weighting_scheme="node" if legacy else "derivative",
        )
        gamma = ParamU("gamma1", 0.1, prior_settings=(-0.3, 0.3), limits=(-0.5, 0.5))
        shear = Shear(gamma, 0.03)
        shear.gamma1.to_dynamic()
        model = PixelizedImageProbModelOperator(
            image, image, image[:1, :1], 0.2,
            PhysicalModel(lens_mass=[shear], source_light=[source]),
            evidence_logdet="slq",
        )
        record = pixelized_objective_provenance(model)
        assert record["evidence_slq"]["factorization"] == method
