"""Same-host CUDA qualification for FastSLQ and ChromaticOverlap evidence.

Evaluates the integrated ``PixelizedImageProbModelOperator`` and
``make_likelihood`` paths against exact Float64 dense Cholesky references
(``PixelizedImageProbModel`` and chunked exact Float64 normal equations) using
self-contained synthetic strong-lens fixtures built solely from maintained
``TinyLensGpu`` modules.

Usage (from repository root in ``tinylens_gpu``)::

    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 \\
    OMP_NUM_THREADS=2 CASKADE_BACKEND=jax \\
      python benchmarks/qualify_fast_slq_chromatic_overlap.py \\
      --section all --output /tmp/fast_slq_chromatic_overlap_qual.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
_HLO_ARRAY = re.compile(r"\b(f\d+|bf16|c\d+|s\d+|u\d+|pred)\[([0-9,]+)\]")
_LN_LAMBDAS = (-13.3, -11.5, -9.23, -7.0, -5.0, -2.0, 0.0, 3.0)
_REF_LN_LAMBDA = -9.23
_LL_OPT_GRID = tuple(round(-10.0 + 0.25 * i, 4) for i in range(15))
_EPL_GAMMA_GRID = tuple(round(1.85 + 0.01 * i, 4) for i in range(36))
_SIE_THETA_E_GRID = tuple(round(0.85 + 0.025 * i, 4) for i in range(13))
_ACCURACY40_REGIMES = (
    ("1st_order", "ll_none_psf_0.05", "first-order", 0.0),
    ("2nd_order", "ll_none_psf_0.05", "second-order", 0.0),
    ("1st_wide_psf_0.15", "ll_none_psf_0.15", "first-order", 0.0),
    ("1st_adaptive_rho_3.0", "ll_none_psf_0.05", "first-order", 3.0),
)
_ACCURACY80_REGIMES = {
    "80x80_source_1st": ("ll_none_psf_0.05", "first-order", "none"),
    "80x80_source_2nd": ("ll_none_psf_0.05", "second-order", "none"),
    "80x80_source_1st_wide_psf_0.15": ("ll_none_psf_0.15", "first-order", "none"),
    "80x80_joint_sersic_1st": ("ll_sersic_psf_0.05", "first-order", "sersic"),
}
_PERF80_CASES = {
    "source_1st": ("ll_none_psf_0.05", "first-order", "none"),
    "source_2nd": ("ll_none_psf_0.05", "second-order", "none"),
    "joint_sersic_1st": ("ll_sersic_psf_0.05", "first-order", "sersic"),
}


def _accuracy40_regimes_spec(
    fixtures: dict[str, str],
) -> list[tuple[str, Path, str, float]]:
    return [
        (name, Path(fixtures[fixture_key]), reg_type, rho)
        for name, fixture_key, reg_type, rho in _ACCURACY40_REGIMES
    ]


def _accuracy80_regime_entry(
    fixtures: dict[str, str], regime: str,
) -> tuple[Path, str, str]:
    fixture_key, reg_type, llm = _ACCURACY80_REGIMES[regime]
    return Path(fixtures[fixture_key]), reg_type, llm


def _command_output(*command: str) -> str:
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


def _require_idle_gpu() -> None:
    procs = _command_output(
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader",
    )
    if procs:
        raise RuntimeError(f"Active CUDA compute processes before measurement: {procs}")


def _make_gaussian_psf(dpix: float, sigma_arcsec: float, size: int = 15):
    import numpy as np

    ax = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    psf = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma_arcsec**2))
    psf /= psf.sum()
    return psf.astype(np.float32)


def _generate_fixtures(fixture_dir: Path) -> dict[str, str]:
    """Generate deterministic Float32 synthetic observations once and cache as NPZ."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    import TinyLensGpu  # noqa: F401  (initializes JAX backend before caskade)
    import numpy as np
    from TinyLensGpu.ForwardSimulation.LensImage.config import SimulatorConfig
    from TinyLensGpu.ForwardSimulation.LensImage.parametric import LensSimulator
    from TinyLensGpu.PhysicalModel import (
        GaussianEllipse,
        PhysicalModel,
        SIE,
        SersicEllipse,
    )

    dpix = 0.05
    npix = 100
    coords = (np.arange(npix, dtype=np.float64) - (npix - 1) / 2.0) * dpix
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    mask = np.hypot(xx, yy) > 1.90
    bbox = np.array([-0.3, 0.5, -0.3, 0.5], dtype=np.float64)

    psf_base = _make_gaussian_psf(dpix, 0.05, size=15)
    sie_true = SIE(theta_E=1.0, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
    src_true = GaussianEllipse(
        flux=1.0, sigma=0.15, e1=0.0, e2=0.0, center_x=0.1, center_y=0.1,
    )
    ll_true = SersicEllipse(
        R_sersic=1.0, n_sersic=4.0, Ie=30.0, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0,
    )

    full_base = np.asarray(
        LensSimulator(
            PhysicalModel(lens_mass=[sie_true], source_light=[src_true], lens_light=[ll_true]),
            SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf_base, nsub=8),
        ).simulate(use_linear=False),
        dtype=np.float32,
    )
    noise = np.sqrt(np.maximum(full_base, 0.0) / 100.0 + 0.05**2).astype(np.float32)

    paths: dict[str, str] = {}
    for psf_sigma in (0.05, 0.15):
        psf_used = _make_gaussian_psf(dpix, psf_sigma, size=15)
        sim_cfg = SimulatorConfig(dpix=dpix, npix=npix, psf_kernel=psf_used, nsub=8)
        src_noiseless = np.asarray(
            LensSimulator(
                PhysicalModel(lens_mass=[sie_true], source_light=[src_true]),
                sim_cfg,
            ).simulate(use_linear=False),
            dtype=np.float32,
        )
        full_noiseless = np.asarray(
            LensSimulator(
                PhysicalModel(lens_mass=[sie_true], source_light=[src_true], lens_light=[ll_true]),
                sim_cfg,
            ).simulate(use_linear=False),
            dtype=np.float32,
        )
        rng = np.random.default_rng(42)
        noisy_src = (src_noiseless + rng.normal(0.0, noise)).astype(np.float32)
        noisy_full = (full_noiseless + rng.normal(0.0, noise)).astype(np.float32)

        for lens_light_mode, img in (("none", noisy_src), ("sersic", noisy_full)):
            key = f"ll_{lens_light_mode}_psf_{psf_sigma:.2f}"
            path = fixture_dir / f"{key}.npz"
            np.savez(
                path,
                image=img,
                noise=noise,
                psf=psf_used,
                mask=mask,
                dpix=np.array(dpix, dtype=np.float64),
                bbox=bbox,
                src_noiseless=src_noiseless,
            )
            paths[key] = str(path)
    return paths


def _build_phys_model(
    *,
    source_n: int,
    reg_type: str,
    lens_light_mode: str,
    adaptive_rho: float,
    use_epl: bool,
    fixed_mass: bool,
    fixed_lens_light: bool,
):
    import TinyLensGpu  # noqa: F401
    from TinyLensGpu.Inference.param_u import ParamU
    from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, SIE, SersicEllipse
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import (
        PixelizedSourceModel,
    )

    if use_epl:
        mass = EPL(
            theta_E=ParamU("theta_E", 1.0, prior_type="gaussian", prior_settings=[1.0, 0.1], limits=[0.3, 3.0]),
            gamma=ParamU("gamma", 2.0, prior_type="uniform", prior_settings=[1.5, 2.5], limits=[1.3, 2.8]),
            e1=ParamU("e1", 0.1),
            e2=ParamU("e2", 0.0),
            center_x=ParamU("center_x", 0.0),
            center_y=ParamU("center_y", 0.0),
        )
        if fixed_mass:
            mass.theta_E.to_static(1.0)
            mass.gamma.to_static(2.0)
        else:
            mass.theta_E.to_dynamic()
            mass.gamma.to_dynamic()
        for attr, val in (("e1", 0.1), ("e2", 0.0), ("center_x", 0.0), ("center_y", 0.0)):
            getattr(mass, attr).to_static(val)
    else:
        mass = SIE(
            theta_E=ParamU("theta_E", 1.0, prior_type="gaussian", prior_settings=[1.0, 0.1], limits=[0.3, 3.0]),
            e1=ParamU("e1", 0.1, prior_type="gaussian", prior_settings=[0.1, 0.1], limits=[-0.9, 0.9]),
            e2=ParamU("e2", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.1], limits=[-0.9, 0.9]),
            center_x=ParamU("center_x", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
            center_y=ParamU("center_y", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
        )
        for attr, val in (("theta_E", 1.0), ("e1", 0.1), ("e2", 0.0), ("center_x", 0.0), ("center_y", 0.0)):
            param = getattr(mass, attr)
            if fixed_mass:
                param.to_static(val)
            else:
                param.to_dynamic()

    lens_light = []
    if lens_light_mode == "sersic":
        ll = SersicEllipse(
            R_sersic=ParamU("R_sersic_lens", 1.0, prior_type="uniform", prior_settings=[0.5, 2.0], limits=[0.1, 5.0]),
            n_sersic=ParamU("n_sersic_lens", 4.0, prior_type="uniform", prior_settings=[2.0, 6.0], limits=[1.0, 8.0]),
            e1=ParamU("e1_lens", 0.1, prior_type="gaussian", prior_settings=[0.1, 0.1], limits=[-0.9, 0.9]),
            e2=ParamU("e2_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.1], limits=[-0.9, 0.9]),
            center_x=ParamU("center_x_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
            center_y=ParamU("center_y_lens", 0.0, prior_type="gaussian", prior_settings=[0.0, 0.05], limits=[-0.5, 0.5]),
            Ie=1.0,
        )
        ll.Ie.to_static(1.0)
        for attr, val in (
            ("R_sersic", 1.0),
            ("n_sersic", 4.0),
            ("e1", 0.1),
            ("e2", 0.0),
            ("center_x", 0.0),
            ("center_y", 0.0),
        ):
            param = getattr(ll, attr)
            if fixed_lens_light:
                param.to_static(val)
            else:
                param.to_dynamic()
        lens_light = [ll]

    source = PixelizedSourceModel(
        n=source_n,
        regularization_type=reg_type,
        interpolation="cubic_hermite",
        log_lambda_reg=ParamU(
            "log_lambda_reg",
            _REF_LN_LAMBDA,
            prior_type="uniform",
            prior_settings=[float(math.log(1e-6)), float(math.log(1e3))],
            limits=[-13.815510557964274, 13.815510557964274],
        ),
        adaptive_reg_rho=adaptive_rho,
        regularization_geometry="pixel", adaptive_reg_weighting_scheme="node", strength_prior="historical",
    )
    source.log_lambda_reg.to_dynamic()
    return PhysicalModel(lens_mass=[mass], source_light=[source], lens_light=lens_light)


def _load_fixture_arrays(fixture_path: Path, *, dtype):
    import numpy as np

    with np.load(fixture_path) as data:
        image = np.asarray(data["image"], dtype=dtype)
        noise = np.asarray(data["noise"], dtype=dtype)
        psf = np.asarray(data["psf"], dtype=dtype)
        mask = np.asarray(data["mask"], dtype=bool)
        dpix = float(data["dpix"])
        bbox = tuple(float(v) for v in data["bbox"])
        src_noiseless = np.asarray(data["src_noiseless"], dtype=dtype)
    return image, noise, psf, mask, dpix, bbox, src_noiseless


def _build_operator_model(
    fixture_path: Path,
    *,
    source_n: int,
    reg_type: str,
    lens_light_mode: str,
    adaptive_rho: float,
    evidence_logdet: str,
    use_epl: bool = False,
    fixed_mass: bool = False,
    fixed_lens_light: bool = False,
    dtype_name: str = "float32",
):
    import numpy as np
    from TinyLensGpu.ForwardSimulation.LensImage.pixelized import EPSILON_REG
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
        PixelizedImageProbModelOperator,
    )

    dtype = np.float64 if dtype_name == "float64" else np.float32
    image, noise, psf, mask, dpix, bbox, src_noiseless = _load_fixture_arrays(
        fixture_path, dtype=dtype,
    )
    phys = _build_phys_model(
        source_n=source_n,
        reg_type=reg_type,
        lens_light_mode=lens_light_mode,
        adaptive_rho=adaptive_rho,
        use_epl=use_epl,
        fixed_mass=fixed_mass,
        fixed_lens_light=fixed_lens_light,
    )
    adapt_img = src_noiseless if adaptive_rho > 0.0 else None
    return PixelizedImageProbModelOperator(
        image_data=image,
        noise_map=noise,
        psf_kernel=psf,
        dpix=dpix,
        phys_model=phys,
        mask=mask,
        nsub=4,
        fixed_source_bbox=bbox,
        adapt_image=adapt_img,
        lens_light_regularization=EPSILON_REG,
        solver_type="pcg",
        preconditioner_type="gmg",
        evidence_logdet=evidence_logdet,
        block_size=10,
        evidence_block_size=10,
    )


def _build_dense_model(
    fixture_path: Path,
    *,
    source_n: int,
    reg_type: str,
    lens_light_mode: str,
    adaptive_rho: float,
    use_epl: bool = False,
    fixed_mass: bool = False,
    fixed_lens_light: bool = False,
):
    import numpy as np
    from TinyLensGpu.ForwardSimulation.LensImage.pixelized import EPSILON_REG
    from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model import (
        PixelizedImageProbModel,
    )

    image, noise, psf, mask, dpix, bbox, src_noiseless = _load_fixture_arrays(
        fixture_path, dtype=np.float64,
    )
    phys = _build_phys_model(
        source_n=source_n,
        reg_type=reg_type,
        lens_light_mode=lens_light_mode,
        adaptive_rho=adaptive_rho,
        use_epl=use_epl,
        fixed_mass=fixed_mass,
        fixed_lens_light=fixed_lens_light,
    )
    adapt_img = src_noiseless if adaptive_rho > 0.0 else None
    return PixelizedImageProbModel(
        image_data=image,
        noise_map=noise,
        psf_kernel=psf,
        dpix=dpix,
        phys_model=phys,
        mask=mask,
        nsub=4,
        fixed_source_bbox=bbox,
        adapt_image=adapt_img,
        lens_light_regularization=EPSILON_REG,
        solver_type="cholesky",
    )


def _exact_chunked_dense_log_evidence_scan(
    fixture_path: Path,
    *,
    source_n: int,
    reg_type: str,
    lens_light_mode: str,
    adaptive_rho: float,
    log_lambdas: tuple[float, ...],
) -> list[float]:
    """Compute exact Float64 dense Cholesky log_evidence across ``log_lambdas``."""
    import caskade as ck
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    model = _build_operator_model(
        fixture_path,
        source_n=source_n,
        reg_type=reg_type,
        lens_light_mode=lens_light_mode,
        adaptive_rho=adaptive_rho,
        evidence_logdet="block",
        fixed_mass=True,
        fixed_lens_light=True,
        dtype_name="float64",
    )
    bbox = model._fixed_source_bbox
    n_src = model.sim_obj.n_source_pixels
    n_data = int(model.data_1d.size)
    noise_1d = np.asarray(model.noise_1d, dtype=np.float64)
    data_1d = np.asarray(model.data_1d, dtype=np.float64)
    logdet_c = float(model.logdet_C)
    eps_reg = float(model.lens_light_regularization)
    n_lens = int(model.n_lens_light)

    with ck.ActiveContext(model):
        model.fill_params(jnp.asarray([_REF_LN_LAMBDA], dtype=jnp.float64))
        op_data = model.sim_obj.precompute_operator_data(*bbox)
        scale = model._get_reg_scale(op_data)
        F = np.asarray(
            jax.lax.map(
                lambda e: model.sim_obj.forward_model(e, *bbox, op_data=op_data),
                jnp.eye(n_src, dtype=jnp.float64),
                batch_size=64,
            ).T,
            dtype=np.float64,
        )
        if model.has_lens_light:
            L = np.asarray(model.sim_obj.build_lens_light_matrix(), dtype=np.float64)
            M = np.concatenate((F, L), axis=1)
        else:
            M = F

    R_src = np.asarray(model.reg_builder.matrix(*bbox, scale=scale), dtype=np.float64)
    R_src = 0.5 * (R_src + R_src.T)
    _, logdet_r = np.linalg.slogdet(R_src)

    Mw = M / noise_1d[:, None]
    gram = Mw.T @ Mw
    gram = 0.5 * (gram + gram.T)
    rhs = Mw.T @ (data_1d / noise_1d)

    out: list[float] = []
    const_term = -0.5 * n_data * math.log(2.0 * math.pi) - 0.5 * logdet_c
    lens_prior_term = 0.5 * n_lens * math.log(eps_reg) if n_lens > 0 else 0.0
    for ll in log_lambdas:
        lam = math.exp(ll)
        curvature = gram.copy()
        curvature[:n_src, :n_src] += lam * R_src
        if n_lens > 0:
            curvature[n_src:, n_src:] += eps_reg * np.eye(n_lens, dtype=np.float64)
        c_fac = cho_factor(curvature, lower=True, check_finite=False)
        lin = cho_solve(c_fac, rhs, check_finite=False)
        src = lin[:n_src]
        model_1d = M @ lin
        e_d = 0.5 * float(np.sum(((data_1d - model_1d) / noise_1d) ** 2))
        e_s = 0.5 * float(src @ (R_src @ src))
        logdet_a = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        log_e = (
            -e_d
            - lam * e_s
            - 0.5 * logdet_a
            + 0.5 * n_src * ll
            + 0.5 * float(logdet_r)
            + const_term
        )
        if n_lens > 0:
            amp = lin[n_src:]
            log_e += -0.5 * eps_reg * float(np.sum(amp**2)) + lens_prior_term
        out.append(float(log_e))
    return out


def _rmse(arr) -> float:
    import numpy as np

    a = np.asarray(arr, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a)))


def _summarize_scan(method_vals: list[float], exact_vals: list[float], ref_index: int) -> dict:
    import numpy as np

    m = np.asarray(method_vals, dtype=np.float64)
    e = np.asarray(exact_vals, dtype=np.float64)
    abs_err = m - e
    rel_err = (m - m[ref_index]) - (e - e[ref_index])
    return {
        "rel_rmse": _rmse(rel_err),
        "max_abs_rel_err": float(np.max(np.abs(rel_err))),
        "abs_err_at_m133": float(abs_err[0]),
        "abs_err_at_ref": float(abs_err[ref_index]),
        "method_log_evidence": [float(v) for v in m],
    }


def _evaluate_operator_scan(
    fixture_path: Path,
    *,
    source_n: int,
    reg_type: str,
    lens_light_mode: str,
    adaptive_rho: float,
    evidence_logdet: str,
    log_lambdas: tuple[float, ...],
) -> dict:
    import jax
    import jax.numpy as jnp

    model = _build_operator_model(
        fixture_path,
        source_n=source_n,
        reg_type=reg_type,
        lens_light_mode=lens_light_mode,
        adaptive_rho=adaptive_rho,
        evidence_logdet=evidence_logdet,
        fixed_mass=True,
        fixed_lens_light=True,
        dtype_name="float32",
    )
    vals: list[float] = []
    all_valid = True
    all_converged = True
    max_iter = 0
    for ll in log_lambdas:
        res, diag = model.evaluate_with_diagnostics(jnp.asarray([ll], dtype=jnp.float32))
        jax.block_until_ready(res.log_evidence)
        vals.append(float(res.log_evidence))
        all_valid = all_valid and bool(diag.valid) and bool(diag.evidence_valid)
        all_converged = all_converged and bool(res.solver_info.converged)
        max_iter = max(max_iter, int(res.solver_info.n_iter))

    meta: dict[str, object] = {
        "all_valid": all_valid,
        "all_converged": all_converged,
        "max_pcg_iter": max_iter,
    }
    if evidence_logdet == "overlap":
        ov = model._overlap_logdet
        meta["overlap_config"] = {
            "tile": ov._tile,
            "color_stride": ov._color_stride,
            "unmasked": ov._unmasked,
            "r_in": None if math.isinf(ov._r_in) else float(ov._r_in),
            "r_out": None if math.isinf(ov._r_out) else float(ov._r_out),
            "assembly": ov._assembly,
            "compact_k": int(ov._compact_k),
        }
    elif evidence_logdet == "slq":
        meta["slq_config"] = {
            "probing_stride": int(model.slq_probing_stride),
            "lanczos_steps": int(model.slq_lanczos_steps),
            "seed": int(model.slq_seed),
        }
    return {"values": vals, **meta}


def _worker_accuracy40_exact(args) -> dict:
    import jax
    import jax.numpy as jnp

    fixtures = json.loads(args.fixtures_json)
    f_std = Path(fixtures["ll_none_psf_0.05"])
    f_wide = Path(fixtures["ll_none_psf_0.15"])
    f_joint = Path(fixtures["ll_sersic_psf_0.05"])

    # Cross-check exact chunked dense Cholesky helper vs integrated PixelizedImageProbModel (40x40)
    dense_src = _build_dense_model(
        f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
        adaptive_rho=0.0, fixed_mass=True, fixed_lens_light=True,
    )
    dense_src_val = float(dense_src(jnp.asarray([_REF_LN_LAMBDA], dtype=jnp.float64)))
    helper_src_val = _exact_chunked_dense_log_evidence_scan(
        f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
        adaptive_rho=0.0, log_lambdas=(_REF_LN_LAMBDA,),
    )[0]
    src_xcheck_diff = abs(dense_src_val - helper_src_val)

    dense_jnt = _build_dense_model(
        f_joint, source_n=40, reg_type="first-order", lens_light_mode="sersic",
        adaptive_rho=0.0, fixed_mass=True, fixed_lens_light=True,
    )
    dense_jnt_val = float(dense_jnt(jnp.asarray([_REF_LN_LAMBDA], dtype=jnp.float64)))
    helper_jnt_val = _exact_chunked_dense_log_evidence_scan(
        f_joint, source_n=40, reg_type="first-order", lens_light_mode="sersic",
        adaptive_rho=0.0, log_lambdas=(_REF_LN_LAMBDA,),
    )[0]
    jnt_xcheck_diff = abs(dense_jnt_val - helper_jnt_val)
    if max(src_xcheck_diff, jnt_xcheck_diff) > 1e-10:
        raise AssertionError(
            f"40x40 exact dense cross-check failed: src={src_xcheck_diff:.3e}, jnt={jnt_xcheck_diff:.3e}"
        )

    regimes_spec = _accuracy40_regimes_spec(fixtures)
    regimes_exact = {}
    for name, fpath, reg_type, rho in regimes_spec:
        dense_m = _build_dense_model(
            fpath, source_n=40, reg_type=reg_type, lens_light_mode="none",
            adaptive_rho=rho, fixed_mass=True, fixed_lens_light=True,
        )
        regimes_exact[name] = [
            float(dense_m(jnp.asarray([ll], dtype=jnp.float64))) for ll in _LN_LAMBDAS
        ]

    ll_grid = list(_LL_OPT_GRID)
    dense_ll = _build_dense_model(
        f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
        adaptive_rho=0.0, fixed_mass=True, fixed_lens_light=True,
    )
    exact_ll_vals = [float(dense_ll(jnp.asarray([ll], dtype=jnp.float64))) for ll in ll_grid]

    gammas = list(_EPL_GAMMA_GRID)
    dense_epl = _build_dense_model(
        f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
        adaptive_rho=0.0, use_epl=True, fixed_mass=False, fixed_lens_light=True,
    )
    dense_epl_fn = jax.jit(dense_epl)
    exact_g_vals = [
        float(dense_epl_fn(jnp.asarray([1.0, g, -8.25], dtype=jnp.float64)))
        for g in gammas
    ]

    thetas = list(_SIE_THETA_E_GRID)
    dense_sie = _build_dense_model(
        f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
        adaptive_rho=0.0, use_epl=False, fixed_mass=False, fixed_lens_light=True,
    )
    dense_sie_fn = jax.jit(dense_sie)
    exact_te_vals = [
        float(dense_sie_fn(jnp.asarray([te, 0.1, 0.0, 0.0, 0.0, _REF_LN_LAMBDA], dtype=jnp.float64)))
        for te in thetas
    ]

    return {
        "dense_crosscheck_40x40": {
            "source_only_abs_diff": float(src_xcheck_diff),
            "joint_sersic_abs_diff": float(jnt_xcheck_diff),
        },
        "regimes_exact": regimes_exact,
        "ll_grid": ll_grid,
        "exact_ll_vals": exact_ll_vals,
        "gammas": gammas,
        "exact_g_vals": exact_g_vals,
        "thetas": thetas,
        "exact_te_vals": exact_te_vals,
    }


def _worker_accuracy40_op(args) -> dict:
    import jax
    import jax.numpy as jnp

    fixtures = json.loads(args.fixtures_json)
    f_std = Path(fixtures["ll_none_psf_0.05"])

    regimes_spec = _accuracy40_regimes_spec(fixtures)
    regimes_op = {}
    for name, fpath, reg_type, rho in regimes_spec:
        regimes_op[name] = {
            ev: _evaluate_operator_scan(
                fpath,
                source_n=40,
                reg_type=reg_type,
                lens_light_mode="none",
                adaptive_rho=rho,
                evidence_logdet=ev,
                log_lambdas=_LN_LAMBDAS,
            )
            for ev in ("slq", "overlap", "block")
        }

    ll_op = {
        ev: _evaluate_operator_scan(
            f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
            adaptive_rho=0.0, evidence_logdet=ev, log_lambdas=_LL_OPT_GRID,
        )
        for ev in ("slq", "overlap", "block")
    }

    gamma_op = {}
    for ev in ("slq", "overlap", "block"):
        op_epl = _build_operator_model(
            f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
            adaptive_rho=0.0, evidence_logdet=ev, use_epl=True,
            fixed_mass=False, fixed_lens_light=True, dtype_name="float32",
        )
        op_fn = jax.jit(op_epl)
        gamma_op[ev] = [
            float(op_fn(jnp.asarray([1.0, g, -8.25], dtype=jnp.float32))) for g in _EPL_GAMMA_GRID
        ]

    theta_e_op = {}
    for ev in ("slq", "overlap", "block"):
        op_sie = _build_operator_model(
            f_std, source_n=40, reg_type="first-order", lens_light_mode="none",
            adaptive_rho=0.0, evidence_logdet=ev, use_epl=False,
            fixed_mass=False, fixed_lens_light=True, dtype_name="float32",
        )
        op_fn = jax.jit(op_sie)
        theta_e_op[ev] = [
            float(op_fn(jnp.asarray([te, 0.1, 0.0, 0.0, 0.0, _REF_LN_LAMBDA], dtype=jnp.float32)))
            for te in _SIE_THETA_E_GRID
        ]

    return {
        "regimes_op": regimes_op,
        "ll_op": ll_op,
        "gamma_op": gamma_op,
        "theta_e_op": theta_e_op,
    }


def _assemble_accuracy40(exact: dict, op: dict) -> dict:
    import numpy as np

    ref_idx = _LN_LAMBDAS.index(_REF_LN_LAMBDA)
    regimes_out = {}
    for name, exact_vals in exact["regimes_exact"].items():
        methods_out = {}
        for ev, scan in op["regimes_op"][name].items():
            scan_copy = dict(scan)
            vals = scan_copy.pop("values")
            summary = _summarize_scan(vals, exact_vals, ref_idx)
            methods_out[ev] = {**summary, **scan_copy}
        regimes_out[name] = {
            "log_lambdas": list(_LN_LAMBDAS),
            "exact_log_evidence": exact_vals,
            "methods": methods_out,
        }

    ll_grid = exact["ll_grid"]
    exact_ll_vals = exact["exact_ll_vals"]
    exact_ll_opt = ll_grid[int(np.argmax(exact_ll_vals))]
    ll_opt_out = {"grid": ll_grid, "exact_opt": exact_ll_opt, "methods": {}}
    for ev, scan in op["ll_op"].items():
        scan_copy = dict(scan)
        vals = scan_copy.pop("values")
        m_opt = ll_grid[int(np.argmax(vals))]
        summary = _summarize_scan(vals, exact_ll_vals, ll_grid.index(exact_ll_opt))
        ll_opt_out["methods"][ev] = {
            "opt": m_opt,
            "delta_opt": float(m_opt - exact_ll_opt),
            "rel_rmse": summary["rel_rmse"],
            **scan_copy,
        }

    gammas = exact["gammas"]
    exact_g_vals = exact["exact_g_vals"]
    exact_g_opt = gammas[int(np.argmax(exact_g_vals))]
    g_mid = gammas.index(2.0)
    gamma_out = {"grid": gammas, "exact_opt": exact_g_opt, "methods": {}}
    for ev, vals in op["gamma_op"].items():
        m_opt = gammas[int(np.argmax(vals))]
        summary = _summarize_scan(vals, exact_g_vals, g_mid)
        tilt = (vals[-1] - exact_g_vals[-1]) - (vals[0] - exact_g_vals[0])
        gamma_out["methods"][ev] = {
            "opt": m_opt,
            "delta_opt": float(m_opt - exact_g_opt),
            "rel_rmse": summary["rel_rmse"],
            "tilt": float(tilt),
        }

    thetas = exact["thetas"]
    exact_te_vals = exact["exact_te_vals"]
    te_mid = thetas.index(1.0)
    exact_te_opt = thetas[int(np.argmax(exact_te_vals))]
    theta_e_out = {"grid": thetas, "exact_opt": exact_te_opt, "methods": {}}
    for ev, vals in op["theta_e_op"].items():
        m_opt = thetas[int(np.argmax(vals))]
        summary = _summarize_scan(vals, exact_te_vals, te_mid)
        tilt = (vals[-1] - exact_te_vals[-1]) - (vals[0] - exact_te_vals[0])
        theta_e_out["methods"][ev] = {
            "opt": m_opt,
            "delta_opt": float(m_opt - exact_te_opt),
            "rel_rmse": summary["rel_rmse"],
            "tilt": float(tilt),
        }

    return {
        "dense_crosscheck_40x40": exact["dense_crosscheck_40x40"],
        "regimes": regimes_out,
        "parameter_recovery": {
            "log_lambda_reg": ll_opt_out,
            "epl_gamma": gamma_out,
            "sie_theta_E": theta_e_out,
        },
    }


def _worker_accuracy80_exact(args) -> dict:
    fixtures = json.loads(args.fixtures_json)
    fpath, reg_type, llm = _accuracy80_regime_entry(fixtures, args.regime)
    exact_vals = _exact_chunked_dense_log_evidence_scan(
        fpath,
        source_n=80,
        reg_type=reg_type,
        lens_light_mode=llm,
        adaptive_rho=0.0,
        log_lambdas=_LN_LAMBDAS,
    )
    return {"regime": args.regime, "exact_log_evidence": exact_vals}


def _worker_accuracy80_operator(args) -> dict:
    fixtures = json.loads(args.fixtures_json)
    fpath, reg_type, llm = _accuracy80_regime_entry(fixtures, args.regime)
    out = {}
    for ev in ("slq", "overlap", "block"):
        out[ev] = _evaluate_operator_scan(
            fpath,
            source_n=80,
            reg_type=reg_type,
            lens_light_mode=llm,
            adaptive_rho=0.0,
            evidence_logdet=ev,
            log_lambdas=_LN_LAMBDAS,
        )
    return {"regime": args.regime, "methods": out}


def _make_proposals(model, n_proposals: int):
    import numpy as np

    names = [p.name for p in model.get_dynamic_params()]
    theta0 = np.array(model.get_values("flat"), dtype=np.float32, copy=True)
    lidx = names.index("log_lambda_reg")
    theta0[lidx] = _REF_LN_LAMBDA
    proposals = np.repeat(theta0[None, :], n_proposals, axis=0)
    if n_proposals <= 1:
        return proposals

    scales = {
        "theta_E": 0.025,
        "e1": 0.015,
        "e2": 0.015,
        "center_x": 0.008,
        "center_y": 0.008,
        "R_sersic_lens": 0.04,
        "n_sersic_lens": 0.12,
        "e1_lens": 0.015,
        "e2_lens": 0.015,
        "center_x_lens": 0.008,
        "center_y_lens": 0.008,
        "log_lambda_reg": 0.45,
    }
    phases = np.linspace(0.0, 2.0 * math.pi, n_proposals, endpoint=False)
    for col, name in enumerate(names):
        amp = scales.get(name, 0.01)
        proposals[1:, col] += amp * np.sin((col + 1) * phases[1:] + 0.3 * col)
    return proposals.astype(np.float32)


def _audit_overlap_hlo(lowered, compiled, live_shapes, *, native: int, data: int, source: int, lens: int):
    from math import prod

    forbidden = {
        "full_native_psf": (native, native),
        "full_active_psf": (data, data),
        "full_native_design": (native, source),
        "full_active_design": (data, source),
        "full_source_curvature": (source, source),
    }
    if lens > 0:
        forbidden.update(
            full_joint_curvature=(source + lens, source + lens),
            full_joint_design=(data, source + lens),
            full_native_joint_design=(native, source + lens),
        )
    by_axes = {tuple(sorted(shape)): name for name, shape in forbidden.items()}
    by_elements = {prod(shape): name for name, shape in forbidden.items()}
    byte_workspaces = set()
    counts = {}
    for phase, shapes in (
        (
            "lowered",
            {
                (dtype, tuple(map(int, dims.split(","))))
                for dtype, dims in _HLO_ARRAY.findall(lowered.compiler_ir("hlo").as_hlo_text())
            },
        ),
        (
            "optimized",
            {
                (dtype, tuple(map(int, dims.split(","))))
                for dtype, dims in _HLO_ARRAY.findall(compiled.as_text())
            },
        ),
        ("live", live_shapes),
    ):
        counts[phase] = len(shapes)
        for dtype, shape in shapes:
            for axes in combinations(shape, 2):
                name = by_axes.get(tuple(sorted(axes)))
                if name is not None:
                    raise AssertionError(f"{phase} contains {name} {shape}.")
            if phase == "optimized" and dtype in {"s8", "u8"} and len(shape) == 1:
                byte_workspaces.add(shape[0])
                continue
            if prod(shape) in by_elements or any(axis in by_elements for axis in shape):
                raise AssertionError(f"{phase} contains a flattened full matrix {dtype}{shape}.")
    if counts["lowered"] == 0 or counts["optimized"] == 0:
        raise RuntimeError("HLO audit did not observe compiled array shapes.")
    return {
        "shape_counts": counts,
        "largest_optimized_byte_workspace_bytes": max(byte_workspaces, default=0),
        "violations": [],
    }


def _worker_perf80(args) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from TinyLensGpu.Inference.build_likelihood import (
        default_vectorized_chunk_size,
        make_likelihood,
    )

    device, = jax.devices()
    if device.platform != "gpu":
        raise RuntimeError(f"Expected single CUDA GPU device, got {device}")
    if jax.config.x64_enabled:
        raise RuntimeError("Float32 CUDA qualification expected x64=False")

    fixtures = json.loads(args.fixtures_json)
    fixture_key, reg_type, llm = _PERF80_CASES[args.case]
    fpath = Path(fixtures[fixture_key])

    t_prep0 = perf_counter()
    model = _build_operator_model(
        fpath,
        source_n=80,
        reg_type=reg_type,
        lens_light_mode=llm,
        adaptive_rho=0.0,
        evidence_logdet=args.evidence,
        fixed_mass=False,
        fixed_lens_light=False,
        dtype_name="float32",
    )
    jax.block_until_ready(jax.live_arrays())
    prep_s = perf_counter() - t_prep0
    prep_peak_bytes = int(device.memory_stats()["peak_bytes_in_use"])

    eff_chunk = default_vectorized_chunk_size(model)
    n_batch = args.outer_batch if args.phase == "batch" else (args.vmap_grad_batch if args.phase == "vmap_grad" else 1)
    proposals_np = _make_proposals(model, max(n_batch, 11))
    theta0 = jnp.asarray(proposals_np[0], dtype=jnp.float32)

    if args.phase == "batch":
        # Directly compile, warm, and time the public make_likelihood callable.
        ll_fn = make_likelihood(model, vectorized=True)
        arg = jnp.asarray(proposals_np[: args.outer_batch], dtype=jnp.float32)
        jax.block_until_ready(arg)

        t_first0 = perf_counter()
        first_out = jax.block_until_ready(ll_fn(arg))
        first_call_s = perf_counter() - t_first0

        # Warmup (3 synchronized calls after first execution) + synchronized repeats
        for _ in range(3):
            jax.block_until_ready(ll_fn(arg))
        warm_times_s = []
        for _ in range(args.repeats):
            t0 = perf_counter()
            jax.block_until_ready(ll_fn(arg))
            warm_times_s.append(perf_counter() - t0)

        mem_stats = device.memory_stats()
        compile_s = None
        first_exec_s = None
        compiled_temp_mib = None
        live_shapes = {(str(a.dtype), tuple(a.shape)) for a in jax.live_arrays()}
    else:
        if args.phase == "single":
            fn = lambda th: model(th)
            arg = theta0
        elif args.phase == "grad":
            fn = jax.value_and_grad(lambda th: model(th))
            arg = theta0
        elif args.phase == "vmap_grad":
            fn = jax.vmap(jax.value_and_grad(lambda th: model(th)))
            arg = jnp.asarray(proposals_np[: args.vmap_grad_batch], dtype=jnp.float32)
        else:
            raise ValueError(f"Unknown phase {args.phase}")

        jax.block_until_ready(arg)
        t_comp0 = perf_counter()
        lowered = jax.jit(fn).lower(arg)
        compiled = lowered.compile()
        compile_s = perf_counter() - t_comp0

        t_first0 = perf_counter()
        first_out = jax.block_until_ready(compiled(arg))
        first_exec_s = perf_counter() - t_first0
        first_call_s = compile_s + first_exec_s

        # Warmup (3 synchronized calls after first execution) + synchronized repeats
        for _ in range(3):
            jax.block_until_ready(compiled(arg))
        warm_times_s = []
        for _ in range(args.repeats):
            t0 = perf_counter()
            jax.block_until_ready(compiled(arg))
            warm_times_s.append(perf_counter() - t0)

        mem_stats = device.memory_stats()
        mem_analysis = compiled.memory_analysis()
        compiled_temp_mib = float(mem_analysis.temp_size_in_bytes / 2**20)
        live_shapes = {(str(a.dtype), tuple(a.shape)) for a in jax.live_arrays()}

    diagnostics_info = None
    workspace_audit = None
    remainder_parity = None
    grad_payload = None
    if args.phase == "single":
        res, diag = model.evaluate_with_diagnostics(theta0)
        jax.block_until_ready(res.log_evidence)
        diagnostics_info = {
            "valid": bool(diag.valid),
            "evidence_valid": bool(diag.evidence_valid),
            "evidence_logdet": diag.evidence_logdet,
            "evidence_invalid_reason": diag.evidence_invalid_reason,
            "converged": bool(res.solver_info.converged),
            "n_iter": int(res.solver_info.n_iter),
            "score": float(first_out),
        }
        if not (diag.valid and diag.evidence_valid and res.solver_info.converged):
            raise AssertionError(f"Invalid single evaluation for {args.case}/{args.evidence}: {diagnostics_info}")

    if args.phase == "batch":
        scores_np = np.asarray(first_out, dtype=np.float64)
        if scores_np.shape != (args.outer_batch,) or not np.all(np.isfinite(scores_np)) or np.any(scores_np <= -1e9):
            raise AssertionError(f"Invalid batch scores for {args.case}/{args.evidence}")
        # Verify remainder batch (size 11) and scalar parity via the same make_likelihood callable
        rem_np = proposals_np[:11]
        rem_batch = np.asarray(
            jax.block_until_ready(ll_fn(jnp.asarray(rem_np, dtype=jnp.float32))),
            dtype=np.float64,
        )
        rem_scalar = np.asarray(
            [float(ll_fn(jnp.asarray(p, dtype=jnp.float32))) for p in rem_np],
            dtype=np.float64,
        )
        remainder_parity = {
            "batch_len": 11,
            "max_abs_diff": float(np.max(np.abs(rem_batch - rem_scalar))),
            "first_batch_vs_first_scalar_diff": float(abs(scores_np[0] - rem_scalar[0])),
        }
        scores_out = [float(scores_np[0])]
    elif args.phase in ("grad", "vmap_grad"):
        vals, grads = first_out
        vals_np = np.asarray(vals, dtype=np.float64)
        grads_np = np.asarray(grads, dtype=np.float64)
        if not np.all(np.isfinite(vals_np)) or np.any(vals_np <= -1e9):
            raise AssertionError(f"Non-finite/invalid value in {args.phase} for {args.case}/{args.evidence}")
        if not np.all(np.isfinite(grads_np)):
            raise AssertionError(f"Non-finite gradient in {args.phase} for {args.case}/{args.evidence}")
        grad0 = grads_np if args.phase == "grad" else grads_np[0]
        val0 = float(vals_np) if args.phase == "grad" else float(vals_np[0])
        grad_payload = {
            "score0": val0,
            "grad0": [float(g) for g in grad0],
            "grad_norm0": float(np.linalg.norm(grad0)),
        }
        scores_out = [val0]
    else:
        scores_out = [float(first_out)]

    if args.evidence == "overlap" and args.phase in ("single", "vmap_grad"):
        native = int(model.image_data.size)
        data = int(model.data_1d.size)
        source = int(model.sim_obj.n_source_pixels)
        lens = int(model.n_lens_light)
        workspace_audit = _audit_overlap_hlo(
            lowered, compiled, live_shapes, native=native, data=data, source=source, lens=lens,
        )
        workspace_audit["color_stride"] = int(model._overlap_logdet._color_stride)
        workspace_audit["source_n"] = int(model.sim_obj.source_n)
        workspace_audit["channel_ratio_p2_over_n2"] = float(
            (model._overlap_logdet._color_stride ** 2) / (model.sim_obj.source_n ** 2)
        )
        workspace_audit["assembly"] = model._overlap_logdet._assembly
        workspace_audit["compact_k"] = int(model._overlap_logdet._compact_k)

    warm_median_s = float(statistics.median(warm_times_s))
    warm_min_s = float(min(warm_times_s))
    throughput = float(n_batch / warm_median_s)

    return {
        "case": args.case,
        "evidence": args.evidence,
        "phase": args.phase,
        "n_proposals": int(n_batch),
        "effective_chunk": eff_chunk,
        "device": device.device_kind,
        "preparation_seconds": float(prep_s),
        "first_compilation_seconds": None if compile_s is None else float(compile_s),
        "first_execution_seconds": None if first_exec_s is None else float(first_exec_s),
        "first_call_seconds": float(first_call_s),
        "warm_median_ms": float(warm_median_s * 1e3),
        "warm_min_ms": float(warm_min_s * 1e3),
        "throughput_prop_s": throughput,
        "prep_live_peak_mib": float(prep_peak_bytes / 2**20),
        "jax_live_peak_mib": float(mem_stats["peak_bytes_in_use"] / 2**20),
        "device_pool_peak_mib": float(mem_stats["peak_pool_bytes"] / 2**20),
        "compiled_temp_mib": compiled_temp_mib,
        "diagnostics": diagnostics_info,
        "remainder_parity": remainder_parity,
        "grad_info": grad_payload,
        "workspace_audit": workspace_audit,
        "score0": scores_out[0],
    }


def _run_subprocess_worker(
    *,
    worker_kind: str,
    fixtures: dict[str, str],
    out_file: Path,
    use_x64: bool,
    extra_args: list[str],
) -> dict:
    _require_idle_gpu()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        worker_kind,
        "--fixtures-json",
        json.dumps(fixtures),
        "--worker-out",
        str(out_file),
        *extra_args,
    ]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cuda",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "CASKADE_BACKEND": "jax",
        "JAX_ENABLE_X64": "true" if use_x64 else "false",
    }
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    return _read_json(out_file)


def _run_environment_probe() -> dict:
    import jax
    import jaxlib
    import numpy as np
    import scipy

    return {
        "git_commit": _command_output("git", "rev-parse", "HEAD"),
        "gpu": _command_output(
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ),
        "python_version": sys.version.split()[0],
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=("all", "accuracy40", "accuracy80", "perf80"),
        default="all",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--outer-batch", type=int, default=48)
    parser.add_argument("--vmap-grad-batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)

    parser.add_argument("--worker", choices=("fixture", "accuracy40_exact", "accuracy40_op", "accuracy80_exact", "accuracy80_op", "perf80"), help=argparse.SUPPRESS)
    parser.add_argument("--fixtures-json", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--regime", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--case", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--evidence", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--phase", type=str, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        if args.worker == "fixture":
            fixtures = _generate_fixtures(args.fixture_dir)
            env_info = _run_environment_probe()
            res = {"fixtures": fixtures, "provenance": env_info}
        elif args.worker == "accuracy40_exact":
            res = _worker_accuracy40_exact(args)
        elif args.worker == "accuracy40_op":
            res = _worker_accuracy40_op(args)
        elif args.worker == "accuracy80_exact":
            res = _worker_accuracy80_exact(args)
        elif args.worker == "accuracy80_op":
            res = _worker_accuracy80_operator(args)
        elif args.worker == "perf80":
            res = _worker_perf80(args)
        else:
            raise ValueError(args.worker)
        _write_json(args.worker_out, res)
        return

    if args.output is None:
        parser.error("--output is required")
    args.output = args.output.resolve()
    with TemporaryDirectory(prefix="qualify-fast-slq-overlap-") as tmpdir:
        tmp = Path(tmpdir)
        worker_out = tmp / "worker.json"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "fixture",
                "--fixture-dir",
                str(tmp / "fixtures"),
                "--worker-out",
                str(worker_out),
            ],
            cwd=ROOT,
            check=True,
            env={
                **os.environ,
                "JAX_PLATFORMS": "cpu",
                "JAX_ENABLE_X64": "false",
                "CASKADE_BACKEND": "jax",
            },
        )
        fixture_payload = _read_json(worker_out)
        fixtures = fixture_payload["fixtures"]
        env_info = fixture_payload["provenance"]
        report: dict[str, object] = {
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "command": [sys.executable, *sys.argv],
            "section": args.section,
            "outer_batch": args.outer_batch,
            "vmap_grad_batch": args.vmap_grad_batch,
            "repeats": args.repeats,
            "provenance": env_info,
        }

        if args.section in ("all", "accuracy40"):
            print("=== Section 1: 40x40 Exact Dense Cholesky Comparisons ===", flush=True)
            acc40_exact = _run_subprocess_worker(
                worker_kind="accuracy40_exact",
                fixtures=fixtures,
                out_file=worker_out,
                use_x64=True,
                extra_args=[],
            )
            acc40_op = _run_subprocess_worker(
                worker_kind="accuracy40_op",
                fixtures=fixtures,
                out_file=worker_out,
                use_x64=False,
                extra_args=[],
            )
            acc40 = _assemble_accuracy40(acc40_exact, acc40_op)
            for rname, rdata in acc40["regimes"].items():
                for ev, mdata in rdata["methods"].items():
                    print(
                        f"  40x40 {rname} [{ev}]: rel_rmse={mdata['rel_rmse']:.3f}, "
                        f"err@-13.3={mdata['abs_err_at_m133']:+.2f}, "
                        f"err@-9.23={mdata['abs_err_at_ref']:+.2f}, "
                        f"valid={mdata['all_valid']}",
                        flush=True,
                    )
            report["accuracy40"] = acc40
            _write_json(args.output, report)

        if args.section in ("all", "accuracy80"):
            print("=== Section 2: 80x80 Exact Dense Cholesky Comparisons ===", flush=True)
            acc80 = {}
            regimes = tuple(_ACCURACY80_REGIMES)
            ref_idx = _LN_LAMBDAS.index(_REF_LN_LAMBDA)
            for regime in regimes:
                exact_res = _run_subprocess_worker(
                    worker_kind="accuracy80_exact",
                    fixtures=fixtures,
                    out_file=worker_out,
                    use_x64=True,
                    extra_args=["--regime", regime],
                )
                op_res = _run_subprocess_worker(
                    worker_kind="accuracy80_op",
                    fixtures=fixtures,
                    out_file=worker_out,
                    use_x64=False,
                    extra_args=["--regime", regime],
                )
                exact_vals = exact_res["exact_log_evidence"]
                methods_out = {}
                for ev, scan in op_res["methods"].items():
                    vals = scan.pop("values")
                    summary = _summarize_scan(vals, exact_vals, ref_idx)
                    methods_out[ev] = {**summary, **scan}
                    print(
                        f"  {regime} [{ev}]: rel_rmse={summary['rel_rmse']:.3f}, "
                        f"err@-13.3={summary['abs_err_at_m133']:+.2f}, "
                        f"err@-9.23={summary['abs_err_at_ref']:+.2f}, "
                        f"valid={methods_out[ev]['all_valid']}",
                        flush=True,
                    )
                acc80[regime] = {
                    "log_lambdas": list(_LN_LAMBDAS),
                    "exact_log_evidence": exact_vals,
                    "methods": methods_out,
                }
            report["accuracy80"] = acc80
            _write_json(args.output, report)

        if args.section in ("all", "perf80"):
            print("=== Section 3: 80x80 GPU Throughput, Timing & VRAM ===", flush=True)
            perf_rows = []
            for case in _PERF80_CASES:
                for ev in ("slq", "overlap", "block"):
                    for phase in ("single", "batch", "grad", "vmap_grad"):
                        row = _run_subprocess_worker(
                            worker_kind="perf80",
                            fixtures=fixtures,
                            out_file=worker_out,
                            use_x64=False,
                            extra_args=[
                                "--case", case,
                                "--evidence", ev,
                                "--phase", phase,
                                "--outer-batch", str(args.outer_batch),
                                "--vmap-grad-batch", str(args.vmap_grad_batch),
                                "--repeats", str(args.repeats),
                            ],
                        )
                        perf_rows.append(row)
                        print(
                            f"  {case:16s} {ev:7s} {phase:9s}: "
                            f"warm={row['warm_median_ms']:7.2f} ms, "
                            f"tput={row['throughput_prop_s']:6.2f} prop/s, "
                            f"live={row['jax_live_peak_mib']:7.1f} MiB, "
                            f"pool={row['device_pool_peak_mib']:7.1f} MiB",
                            flush=True,
                        )
                # Cross-check grad vs vmap_grad consistency per method within case
                for ev in ("slq", "overlap", "block"):
                    g_row = next(r for r in perf_rows if (r["case"], r["evidence"], r["phase"]) == (case, ev, "grad"))
                    vg_row = next(r for r in perf_rows if (r["case"], r["evidence"], r["phase"]) == (case, ev, "vmap_grad"))
                    max_g_diff = max(
                        abs(a - b)
                        for a, b in zip(g_row["grad_info"]["grad0"], vg_row["grad_info"]["grad0"], strict=True)
                    )
                    vg_row["grad_info"]["max_abs_diff_vs_scalar_grad"] = float(max_g_diff)
            report["perf80"] = perf_rows
            _write_json(args.output, report)

    print(f"Qualification complete. Saved report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
