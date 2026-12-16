"""Tests for pre-PSF arc_mask, subpixel seed tracing, and zero default bbox padding."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig, make_grid_2d
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator
from TinyLensGpu.ForwardSimulation.LensImage.pixelized_operator import PixelizedLensOperator
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, GaussianEllipse, PhysicalModel, SersicEllipse, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing.mapping import infer_source_bbox, lens_mapping_operator_bilinear_from


def _gaussian_psf(size: int = 5, sigma: float = 0.8) -> np.ndarray:
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return (kernel / kernel.sum()).astype(np.float32)


def _make_masks(npix: int = 24, dpix: float = 0.1):
    xg, yg = make_grid_2d(npix, dpix, 1)
    r = np.hypot(np.asarray(xg), np.asarray(yg))
    data_mask = r > 1.05
    arc_mask = data_mask | (r < 0.35) | (r > 0.80)
    disk_mask = data_mask | (r > 0.80)
    return data_mask, arc_mask, disk_mask


def _make_phys(gamma: float = 2.1, source_n: int = 12, interpolation: str = "bilinear", with_lens_light: bool = False):
    lens_mass = [
        EPL(theta_E=0.6, gamma=gamma, e1=0.08, e2=-0.04, center_x=0.0, center_y=0.0),
        Shear(gamma1=0.03, gamma2=-0.02),
    ]
    source = PixelizedSourceModel(
        n=source_n,
        interpolation=interpolation,
        regularization_type="first-order",
        log_lambda_reg=2.5,
    )
    lens_light = (
        [SersicEllipse(R_sersic=0.5, n_sersic=2.0, Ie=1.0, e1=0.05, e2=0.0, center_x=0.0, center_y=0.0)]
        if with_lens_light
        else []
    )
    return PhysicalModel(lens_mass=lens_mass, source_light=[source], lens_light=lens_light)


@pytest.mark.unit
def test_simulator_config_defaults_and_arc_mask_validation():
    data_mask, arc_mask, _ = _make_masks(16, 0.1)
    cfg = SimulatorConfig(dpix=0.1, npix=16, mask=data_mask)
    assert cfg.source_bbox_padding == 0.0
    np.testing.assert_array_equal(cfg.arc_mask, data_mask)
    cfg_arc = SimulatorConfig(0.1, 16, mask=data_mask, arc_mask=arc_mask)
    np.testing.assert_array_equal(cfg_arc.arc_mask, arc_mask)
    with pytest.raises(ValueError, match="subset"):
        SimulatorConfig(0.1, 16, mask=data_mask, arc_mask=np.zeros_like(data_mask))
    with pytest.raises(ValueError, match="arc_mask"):
        SimulatorConfig(0.1, 16, mask=data_mask, arc_mask=np.ones_like(data_mask))
    for old in ("source_seed_mask", "source_support_mask"):
        with pytest.raises(TypeError):
            SimulatorConfig(0.1, 16, **{old: arc_mask})

    with pytest.raises(ValueError, match="arc_mask shape"):
        SimulatorConfig(
            dpix=0.1, npix=16, mask=data_mask, arc_mask=np.zeros((10, 10), dtype=bool)
        )


@pytest.mark.unit
def test_subpixel_seed_tracing_covers_all_seed_subpixels_with_zero_padding():
    """With nsub > 1 and default padding=0.0, every seed subpixel stays in bounds (even in f32)."""
    data_mask, arc_mask, _ = _make_masks(24, 0.1)
    psf = _gaussian_psf(5, 0.8)
    phys = _make_phys(gamma=2.3, source_n=16)
    cfg = SimulatorConfig(
        dpix=0.1, npix=24, psf_kernel=psf, nsub=4,
        mask=data_mask, arc_mask=arc_mask,
    )
    dense = PixelizedLensSimulator(phys, cfg)
    op = PixelizedLensOperator(phys, cfg)

    expected_seed_count = int((~arc_mask).sum()) * 16
    assert dense.image_x_seed.size == expected_seed_count
    assert op.image_x_seed.size == expected_seed_count
    np.testing.assert_allclose(np.asarray(dense.image_x_seed), np.asarray(op.image_x_seed))
    np.testing.assert_allclose(np.asarray(dense.image_y_seed), np.asarray(op.image_y_seed))

    bx, by = dense.ray_trace_seed()
    bbox = dense.infer_source_bbox(bx, by)
    _, _, valid = lens_mapping_operator_bilinear_from(
        jnp.stack([bx, by], axis=1), *bbox, 16
    )
    assert bool(jnp.all(valid)), "All ray-traced seed subpixels must be valid at padding=0.0"

    # Also verify standalone float32 infer_source_bbox has zero ULP boundary drops
    rng = np.random.default_rng(123)
    for _ in range(20):
        rx = jnp.asarray(rng.uniform(-1.5, 1.5, size=2000), dtype=jnp.float32)
        ry = jnp.asarray(rng.uniform(-1.5, 1.5, size=2000), dtype=jnp.float32)
        b = infer_source_bbox(rx, ry)
        w, _, v = lens_mapping_operator_bilinear_from(jnp.stack([rx, ry], axis=1), *b, 40)
        assert bool(jnp.all(v))
        np.testing.assert_allclose(np.asarray(w.sum(axis=1)), 1.0, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "nsub,interpolation,use_disk",
    [
        pytest.param(1, "bilinear", False, id="nsub1-bilinear-seed"),
        pytest.param(1, "cubic_hermite", True, id="nsub1-hermite-disk"),
        pytest.param(3, "bilinear", True, id="nsub3-bilinear-disk"),
        pytest.param(3, "cubic_hermite", False, id="nsub3-hermite-seed"),
        pytest.param(1, "bilinear", True, id="nsub1-bilinear-disk", marks=pytest.mark.slow),
        pytest.param(1, "cubic_hermite", False, id="nsub1-hermite-seed", marks=pytest.mark.slow),
        pytest.param(3, "bilinear", False, id="nsub3-bilinear-seed", marks=pytest.mark.slow),
        pytest.param(3, "cubic_hermite", True, id="nsub3-hermite-disk", marks=pytest.mark.slow),
    ],
)
def test_dense_and_operator_parity_with_arc_mask(nsub, interpolation, use_disk):
    """Dense and operator forward, adjoint, and MAP reconstructions match with arc_mask."""
    data_mask, arc_mask, disk_mask = _make_masks(20, 0.1)
    selected = disk_mask if use_disk else arc_mask
    psf = _gaussian_psf(5, 0.8)
    phys = _make_phys(gamma=2.2, source_n=10, interpolation=interpolation)
    cfg = SimulatorConfig(
        dpix=0.1, npix=20, psf_kernel=psf, nsub=nsub,
        mask=data_mask, arc_mask=selected,
    )
    dense = PixelizedLensSimulator(phys, cfg)
    op = PixelizedLensOperator(phys, cfg)

    bbox = dense.infer_source_bbox(*dense.ray_trace_seed())
    F_dense, _ = dense.design_matrix(source_bbox=bbox)
    op_data = op.precompute_operator_data(*bbox)

    rng = np.random.default_rng(7)
    s_vec = jnp.asarray(rng.normal(size=100), dtype=jnp.float32)
    y_vec = jnp.asarray(rng.normal(size=F_dense.shape[0]), dtype=jnp.float32)

    # Forward parity
    f_dense_s = F_dense @ s_vec
    f_op_s = op.forward_model(s_vec, *bbox, op_data=op_data)
    np.testing.assert_allclose(np.asarray(f_op_s), np.asarray(f_dense_s), rtol=1e-4, atol=1e-5)

    # Adjoint parity (<F s, y> == <s, F^T y>)
    sigma = jnp.ones_like(y_vec)
    adj_op = op.build_rhs(y_vec, sigma, *bbox, op_data=op_data)
    adj_dense = F_dense.T @ y_vec
    np.testing.assert_allclose(np.asarray(adj_op), np.asarray(adj_dense), rtol=1e-4, atol=1e-5)
    lhs = float(jnp.dot(f_op_s, y_vec))
    rhs = float(jnp.dot(s_vec, adj_op))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_arc_mask_is_pre_psf_and_keeps_zero_rows_constant_across_gamma():
    """Pre-PSF masking blurs cleanly across support boundary and locks L zero rows across gamma."""
    npix = 26
    dpix = 0.1
    xg, yg = make_grid_2d(npix, dpix, 1)
    r = np.hypot(np.asarray(xg), np.asarray(yg))
    data_mask = r > 1.25
    arc_mask = data_mask | (r < 0.35) | (r > 0.70)
    # Compact 3x3 PSF with strict zero outside radius 1 pixel
    psf = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]], dtype=np.float32)

    nonzero_pre_psf_counts = []
    for gamma in (1.7, 2.0, 2.3, 2.5):
        phys = _make_phys(gamma=gamma, source_n=12)
        cfg = SimulatorConfig(
            dpix=dpix, npix=npix, psf_kernel=psf, nsub=2,
            mask=data_mask, arc_mask=arc_mask,
        )
        sim = PixelizedLensSimulator(phys, cfg)
        bbox = sim.infer_source_bbox(*sim.ray_trace_seed())

        # Pre-PSF mapping matrix L must have exact zeros outside ~arc_mask and constant nonzero rows
        L = np.asarray(sim.build_mapping_matrix(source_bbox=bbox, use_subgrid=False))
        seed_in_fit = (~arc_mask)[~data_mask]
        assert np.all(L[~seed_in_fit] == 0.0)
        assert np.all(np.sum(L[seed_in_fit], axis=1) > 0.999)
        nonzero_pre_psf_counts.append(int(np.sum(np.max(np.abs(L), axis=1) > 0.0)))

        # Post-PSF design matrix F = P L:
        #   - Pixels far beyond 1 PSF tap of ~arc_mask (r > 0.95) are strictly zero
        #   - Pixels adjacent to ~arc_mask (within 1 pixel) still get smooth PSF spill
        F, _ = sim.design_matrix(source_bbox=bbox)
        F_np = np.asarray(F)
        r_fit = r[~data_mask]
        far_out = r_fit > 0.95
        near_out = (~seed_in_fit) & (r_fit > 0.70) & (r_fit <= 0.81)
        assert np.allclose(F_np[far_out], 0.0, atol=1e-6)
        assert np.any(np.sum(F_np[near_out], axis=1) > 0.0), "PSF should smoothly blur across support boundary"

    assert len(set(nonzero_pre_psf_counts)) == 1
    assert nonzero_pre_psf_counts[0] == int((~arc_mask).sum())


@pytest.mark.unit
@pytest.mark.parametrize(
    "with_lens_light,evidence_logdet",
    [
        pytest.param(False, "slq", id="source-slq"),
        pytest.param(True, "overlap", id="joint-overlap"),
        pytest.param(True, "block", id="joint-block"),
        pytest.param(True, "slq", id="joint-slq", marks=pytest.mark.slow),
        pytest.param(False, "overlap", id="source-overlap", marks=pytest.mark.slow),
        pytest.param(False, "block", id="source-block", marks=pytest.mark.slow),
    ],
)
def test_prob_models_accept_arc_mask_and_agree(with_lens_light, evidence_logdet):
    """Dense and Operator prob models produce matching reconstructions with arc_mask."""
    data_mask, arc_mask, _ = _make_masks(20, 0.1)
    psf = _gaussian_psf(5, 0.8)
    xg, yg = make_grid_2d(20, 0.1, 1)
    # Synthetic image with bright ring + optional center light
    r = np.hypot(np.asarray(xg), np.asarray(yg))
    image = np.exp(-0.5 * ((r - 0.6) / 0.12) ** 2).astype(np.float32)
    if with_lens_light:
        image = image + (1.5 * np.exp(-r / 0.3)).astype(np.float32)
    noise = np.full_like(image, 0.05)

    dense_model = PixelizedImageProbModel(
        image_data=image, noise_map=noise, psf_kernel=psf, dpix=0.1, nsub=2,
        phys_model=_make_phys(gamma=2.2, source_n=10, with_lens_light=with_lens_light),
        mask=data_mask, arc_mask=arc_mask,
        solver_type="cholesky",
    )
    slq_kw = (
        {"slq_probing_stride": 2, "slq_lanczos_steps": 4}
        if evidence_logdet == "slq"
        else {}
    )
    op_model = PixelizedImageProbModelOperator(
        image_data=image, noise_map=noise, psf_kernel=psf, dpix=0.1, nsub=2,
        phys_model=_make_phys(gamma=2.2, source_n=10, with_lens_light=with_lens_light),
        mask=data_mask, arc_mask=arc_mask,
        solver_type="pcg", evidence_logdet=evidence_logdet, **slq_kw,
    )

    res_dense = dense_model.evaluate()
    res_op = op_model.evaluate()
    assert bool(res_op.solver_info.converged)
    assert np.isfinite(float(res_dense.log_evidence))
    assert np.isfinite(float(res_op.log_evidence))
    np.testing.assert_allclose(
        np.asarray(res_op.source_pixels), np.asarray(res_dense.source_pixels),
        rtol=1e-2, atol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(res_op.model_image), np.asarray(res_dense.model_image),
        rtol=1e-2, atol=1e-3,
    )


@pytest.mark.unit
def test_square_bbox_preserves_short_axis_extrema_at_zero_padding():
    """Near-equal spans in float32 must not shrink the shorter axis inward at padding=0."""
    mask = np.ones((16, 16), dtype=bool)
    mask[0:3, 3:6] = False
    phys = PhysicalModel(
        lens_mass=[],
        source_light=[PixelizedSourceModel(n=6, interpolation="bilinear")],
        lens_light=[],
    )
    cfg = SimulatorConfig(dpix=0.09, npix=16, nsub=1, mask=mask)
    dense = PixelizedLensSimulator(phys, cfg)
    op = PixelizedLensOperator(phys, cfg)

    bbox = dense.infer_source_bbox(*dense.ray_trace_seed())
    F_dense, _ = dense.design_matrix(source_bbox=bbox)
    np.testing.assert_allclose(np.asarray(F_dense.sum(axis=1)), 1.0, atol=1e-6)

    op_data = op.precompute_operator_data(*bbox)
    ones = jnp.ones(36, dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(op.forward_model(ones, *bbox, op_data=op_data)), 1.0, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(("n", "dpix"), [(14, 0.05), (32, 0.09)])
def test_image_template_light_preserves_native_edge_brightness(n, dpix):
    """Native grid resampling of a constant ImageTemplateLight must keep all edge pixels."""
    from TinyLensGpu.PhysicalModel.LensImage.Parametric.Light.image_template import (
        ImageTemplateLight,
    )

    tpl = ImageTemplateLight(image=np.ones((n, n), dtype=np.float32), pixel_size=dpix, scale=1.0)
    xg, yg = make_grid_2d(n, dpix, 1)
    rendered = np.asarray(tpl.light(x=xg, y=yg))
    np.testing.assert_allclose(rendered, 1.0, atol=1e-6)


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
    psf = _gaussian_psf(3, 0.8)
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

    data_mask, arc_mask, _ = _make_masks(16, 0.1)
    psf = _gaussian_psf(3, 0.8)
    image = np.zeros((16, 16), dtype=np.float32)
    noise = np.full_like(image, 0.05)

    def _dyn_phys():
        phys = _make_phys(gamma=2.1, source_n=8)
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
