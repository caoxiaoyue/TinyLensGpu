"""Self-contained Pareto accuracy, smoothness, autodiff, and speed reproduction.

Usage:
  python .scratch/fast-slq-chromatic-overlap/experiments/reproduce_pareto.py --mode quick
  python .scratch/fast-slq-chromatic-overlap/experiments/reproduce_pareto.py --mode full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(1, str(EXP_DIR))

import TinyLensGpu  # noqa: E402, F401
import caskade as ck  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from TinyLensGpu.ObservationModel.LensImage._overlap_logdet import OverlapLogdet  # noqa: E402
from TinyLensGpu.ObservationModel.LensImage._slq_block_factors import (  # noqa: E402
    unit_uniform_prior_stats,
)
from prototypes import (  # noqa: E402
    block10_logdet_ratio,
    chromatic_overlap_logdet_ratio,
    fast_slq_logdet_ratio,
    max_active_pixels_per_window,
    prepare_chromatic_overlap,
    prepare_fast_slq,
)
from synthetic_fixture import bench_fn, build_synthetic_model  # noqa: E402


def _rmse(arr) -> float:
    a = np.asarray(arr, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a)))


def _exact_gram_dense(model, bbox, op_data, *, col_batch: int = 64) -> jax.Array:
    n_src = model.sim_obj.n_source_pixels
    F = jax.lax.map(
        lambda e: model.sim_obj.forward_model(e, *bbox, op_data=op_data),
        jnp.eye(n_src, dtype=jnp.float32),
        batch_size=col_batch,
    ).T
    Fw = F / model.noise_1d[:, None]
    return Fw.T @ Fw


def _exact_logdet_spd(mat: jax.Array, ld_unit_r: float, n_src: int, span: float, reg_type: str, ll: float) -> float:
    m64 = np.asarray(mat, dtype=np.float64)
    m64 = 0.5 * (m64 + m64.T)
    _, ld = np.linalg.slogdet(m64)
    sf = ((n_src ** 0.5 - 1.0) / span) ** (2 if reg_type == "first-order" else 4)
    ld_lam_r = n_src * (ll + np.log(sf)) + ld_unit_r
    return float(ld - ld_lam_r)


def check_unit_parity_40x40() -> float:
    print("\n=== 1. Unit Parity: Unmasked Full-Color ChrOv(b=5, p=40) vs OverlapLogdet(b=5) ===")
    m = build_synthetic_model(source_n=40, reg_type="first-order", evidence_logdet="overlap")
    bbox = m._fixed_source_bbox
    ov5 = OverlapLogdet(m.sim_obj, m.reg_builder, m.noise_1d, 5)
    with ck.ActiveContext(m):
        m.fill_params(m.get_values())
        op_d = m.sim_obj.precompute_operator_data(*bbox)
        rd_d, _ = m._build_regularization(bbox, None)
        lam = jnp.exp(jnp.asarray(-9.23, dtype=jnp.float32))
        ref = float(ov5(op_d, bbox, rd_d, lam))
        sp = prepare_chromatic_overlap(
            m.sim_obj, tile=5, color_stride=40, r_in=1e6, r_out=1e6,
            assembly="masked_gemm", gemm_precision="highest", win_batch=16,
        )
        est, ovf = chromatic_overlap_logdet_ratio(m, op_d, bbox, rd_d, lam, sp, return_overflow=True)
        diff = abs(float(est) - ref)
    print(f"  ChrOv={float(est):.6f}, Overlap5={ref:.6f}, |diff|={diff:.3e}, overflow={bool(ovf)}")
    assert diff < 1e-3, f"Unmasked full-color mismatch: {diff}"
    return diff


def run_accuracy_suite(source_n: int, regimes: list[tuple[str, dict, list[float]]]) -> dict:
    out = {}
    for rname, kw, lls in regimes:
        print(f"\n=== Accuracy ({source_n}x{source_n} {rname}, rel vs ln_lam=-9.23) ===")
        m = build_synthetic_model(source_n=source_n, **kw, evidence_logdet="block")
        bbox = m._fixed_source_bbox
        span = float(bbox[1] - bbox[0])
        reg_type = kw["reg_type"]
        ld_unit, _ = unit_uniform_prior_stats(source_n, reg_type)
        th0 = m.get_values()
        lidx = [p.name for p in m.get_dynamic_params()].index("log_lambda_reg")

        with ck.ActiveContext(m):
            m.fill_params(th0.at[lidx].set(-9.23))
            op0 = m.sim_obj.precompute_operator_data(*bbox)
            scale0 = m._get_reg_scale(op0)
            rd0, rblk0 = m._build_regularization(bbox, scale0)
            dblk0 = m.sim_obj.build_data_blocks(m.noise_1d, *bbox, 10, m._prepared.noise_weights)
            bx0, by0 = m.phys_model.deflection(x=m.sim_obj.image_x_active, y=m.sim_obj.image_y_active)
            ba0 = (bx0, by0)
            G_ex = _exact_gram_dense(m, bbox, op0)
            R_ex = np.asarray(m.reg_builder.matrix(*bbox, scale=scale0), dtype=np.float64)
            _, ldR_abs = np.linalg.slogdet(0.5 * (R_ex + R_ex.T))

        ov10 = OverlapLogdet(m.sim_obj, m.reg_builder, m.noise_1d, 10)
        if source_n == 40:
            chrov_cfgs = [
                ("ChrOv(5,14)", dict(tile=5, color_stride=14, r_in=1.5, r_out=3.0, assembly="masked_gemm")),
                ("ChrOv(8,20)", dict(tile=8, color_stride=20, r_in=1.5, r_out=3.0, assembly="masked_gemm")),
            ]
        else:
            chrov_cfgs = [
                ("ChrOv(5,18)", dict(tile=5, color_stride=18, r_in=3.0, r_out=5.5, assembly="compact_gemm", compact_k=1024)),
                ("ChrOv(8,22)", dict(tile=8, color_stride=22, r_in=2.5, r_out=4.5, assembly="compact_gemm", compact_k=1024)),
            ]
        chrov_sps = [(n, prepare_chromatic_overlap(m.sim_obj, **ckw)) for n, ckw in chrov_cfgs]
        slq_sps = [
            ("FastSLQ_P3(9,k8)", prepare_fast_slq(m, stride=3, lanczos_steps=8, fixed_scale=scale0)),
            ("FastSLQ_P3(9,k12)", prepare_fast_slq(m, stride=3, lanczos_steps=12, fixed_scale=scale0)),
        ]

        @jax.jit
        def eval_lam(lam):
            vals = {
                "Block10": block10_logdet_ratio(m, bbox, rd0, lam, block_size=10, data_blocks=dblk0, reg_blocks=rblk0),
                "Overlap10": ov10(op0, bbox, rd0, lam),
            }
            for cn, csp in chrov_sps:
                vals[cn] = chromatic_overlap_logdet_ratio(m, op0, bbox, rd0, lam, csp, beta_active=ba0)
            for sn, ssp in slq_sps:
                vals[sn] = fast_slq_logdet_ratio(m, op0, rd0, lam, ssp, bbox=bbox)
            return vals

        ex_vals, cand_vals = [], {}
        G64 = np.asarray(G_ex, dtype=np.float64)
        for ll in lls:
            lam_f = float(np.exp(ll))
            if scale0 is None:
                ex_vals.append(_exact_logdet_spd(G64 + lam_f * R_ex, ld_unit, source_n**2, span, reg_type, ll))
            else:
                _, ldA = np.linalg.slogdet(0.5 * ((G64 + lam_f * R_ex) + (G64 + lam_f * R_ex).T))
                ex_vals.append(float(ldA - (source_n**2 * ll + ldR_abs)))
            d = eval_lam(jnp.asarray(lam_f, dtype=jnp.float32))
            for k, v in d.items():
                cand_vals.setdefault(k, []).append(float(v))

        ex_arr = np.asarray(ex_vals)
        ref_i = lls.index(-9.23)
        print(f"  {'Method':20s} | {'rel RMSE':>9s} | {'err@-13.3':>10s} | {'err@-9.23':>10s}")
        print("  " + "-" * 58)
        rm = {}
        for k, vs in cand_vals.items():
            v = np.asarray(vs)
            abs_e = -0.5 * (v - ex_arr)
            rel_e = -0.5 * ((v - v[ref_i]) - (ex_arr - ex_arr[ref_i]))
            rm[k] = {"rel_rmse": _rmse(rel_e), "err_m133": float(abs_e[0]), "err_m923": float(abs_e[ref_i])}
            print(f"  {k:20s} | {rm[k]['rel_rmse']:9.3f} | {abs_e[0]:+10.2f} | {abs_e[ref_i]:+10.2f}")
        out[rname] = rm
    return out


def check_smoothness_and_autodiff(source_n: int = 40) -> dict:
    print(f"\n=== Autodiff & Untruncated Smoothness ({source_n}x{source_n} EPL) ===")
    m = build_synthetic_model(source_n=source_n, nsub=2, reg_type="first-order", use_epl=True)
    bbox = m._fixed_source_bbox
    tile, p, r_in, r_out = (5, 14, 1.5, 3.0) if source_n == 40 else (5, 18, 3.0, 5.5)
    sp_tmp = prepare_chromatic_overlap(m.sim_obj, tile=tile, color_stride=p, r_in=r_in, r_out=r_out)
    th_base = m.get_values()
    with ck.ActiveContext(m):
        mx = 0
        for g in (1.85, 2.00, 2.15):
            m.fill_params(jnp.asarray([1.0, g, -9.23], dtype=jnp.float32))
            ux_c, uy_c = m.phys_model.deflection(x=m.sim_obj.image_x_active, y=m.sim_obj.image_y_active)
            dx = (bbox[1] - bbox[0]) / float(source_n - 1)
            mx = max(mx, max_active_pixels_per_window(
                jnp.clip((ux_c - bbox[0]) / dx, 0.0, float(source_n - 1)),
                jnp.clip((uy_c - bbox[2]) / dx, 0.0, float(source_n - 1)),
                sp_tmp,
            ))
    safe_k = int(((mx * 1.2 + 127) // 128) * 128)
    sp = prepare_chromatic_overlap(
        m.sim_obj, tile=tile, color_stride=p, r_in=r_in, r_out=r_out,
        assembly="compact_gemm", compact_k=safe_k, gemm_precision="default",
    )

    @jax.jit
    def ratio_and_ovf(theta):
        with ck.ActiveContext(m):
            m.fill_params(theta)
            op_d = m.sim_obj.precompute_operator_data(*bbox)
            rd_d, _ = m._build_regularization(bbox, None)
            lam_v = jnp.exp(m.source_model.log_lambda_reg.value)
            bx, by = m.phys_model.deflection(x=m.sim_obj.image_x_active, y=m.sim_obj.image_y_active)
            return chromatic_overlap_logdet_ratio(m, op_d, bbox, rd_d, lam_v, sp, beta_active=(bx, by), return_overflow=True)

    ratio_fn = lambda th: ratio_and_ovf(th)[0]
    gs = np.linspace(1.990, 2.015, 26)
    vals = []
    any_ovf = False
    for g in gs:
        r, ovf = ratio_and_ovf(jnp.asarray([1.0, g, -8.25], dtype=jnp.float32))
        vals.append(-0.5 * float(r))
        any_ovf = any_ovf or bool(ovf)
    max_d2 = float(np.max(np.abs(np.diff(np.asarray(vals), 2))))

    th0 = jnp.asarray([1.0, 2.0, -9.23], dtype=jnp.float32)
    g_ad = np.asarray(jax.grad(ratio_fn)(th0))
    eps = 1e-3
    g_fd = np.array([(float(ratio_fn(th0.at[i].add(eps))) - float(ratio_fn(th0.at[i].add(-eps)))) / (2.0 * eps) for i in range(3)])
    rel_diff = float(np.linalg.norm(g_ad - g_fd) / np.maximum(np.linalg.norm(g_fd), 1e-12))
    all_fin = bool(np.all(np.isfinite(g_ad)))
    assert all_fin and not any_ovf, f"Autodiff/overflow issue: finite={all_fin}, overflow={any_ovf}"
    print(f"  max_nnz={mx} (compact_k={safe_k}), overflow={any_ovf}, max_d2_kink={max_d2:.4f}, AD vs FD rel_diff={rel_diff:.3e}")
    return {"max_nnz": mx, "compact_k": safe_k, "overflow": any_ovf, "max_d2_kink": max_d2, "rel_diff_ad_fd": rel_diff}


def run_standalone_timing(source_n: int = 80) -> dict:
    print(f"\n=== Standalone Logdet Timing ({source_n}x{source_n} 1st-order) ===")
    m_slq = build_synthetic_model(source_n=source_n, reg_type="first-order", evidence_logdet="slq")
    m_blk = build_synthetic_model(source_n=source_n, reg_type="first-order", evidence_logdet="block")
    bbox = m_slq._fixed_source_bbox
    ov10 = OverlapLogdet(m_slq.sim_obj, m_slq.reg_builder, m_slq.noise_1d, 10)
    sp_chrov5 = prepare_chromatic_overlap(m_slq.sim_obj, tile=5, color_stride=18, r_in=3.0, r_out=5.5, assembly="compact_gemm", compact_k=1024)
    sp_chrov8 = prepare_chromatic_overlap(m_slq.sim_obj, tile=8, color_stride=22, r_in=2.5, r_out=4.5, assembly="compact_gemm", compact_k=1024)
    sp_slq8 = prepare_fast_slq(m_slq, stride=3, lanczos_steps=8)
    sp_slq12 = prepare_fast_slq(m_slq, stride=3, lanczos_steps=12)

    th0 = m_slq.get_values()
    lidx = [p.name for p in m_slq.get_dynamic_params()].index("log_lambda_reg")
    th_one = th0.at[lidx].set(-9.23)
    with ck.ActiveContext(m_slq):
        m_slq.fill_params(th_one)
        op1 = m_slq.sim_obj.precompute_operator_data(*bbox)
        rd1, _ = m_slq._build_regularization(bbox, None)
        l1 = jnp.exp(m_slq.source_model.log_lambda_reg.value)
        ba1 = m_slq.phys_model.deflection(x=m_slq.sim_obj.image_x_active, y=m_slq.sim_obj.image_y_active)

    cases = [
        ("Block10", lambda o, r, l, b: block10_logdet_ratio(m_blk, bbox, r, l, block_size=10)),
        ("ChrOv(5,18,h3-5.5)", lambda o, r, l, b: chromatic_overlap_logdet_ratio(m_slq, o, bbox, r, l, sp_chrov5, beta_active=b)),
        ("ChrOv(8,22,h2.5-4.5)", lambda o, r, l, b: chromatic_overlap_logdet_ratio(m_slq, o, bbox, r, l, sp_chrov8, beta_active=b)),
        ("FastSLQ_P3(9,k8)", lambda o, r, l, b: fast_slq_logdet_ratio(m_slq, o, r, l, sp_slq8, bbox=bbox)),
        ("FastSLQ_P3(9,k12)", lambda o, r, l, b: fast_slq_logdet_ratio(m_slq, o, r, l, sp_slq12, bbox=bbox)),
        ("HEAD_SLQ(P6,k16)", lambda o, r, l, b: m_slq._slq_logdet(
            m_slq.sim_obj.build_source_curvature_operator(m_slq.noise_1d, *bbox, l, r, op_data=o),
            o, bbox, r, l,
            m_slq.sim_obj.compute_lumped_data_diagonal(o, m_slq._prepared.lumped_noise_weights),
            prior_diagonal=m_slq._get_slq_prior_state(jnp.float32),
            log_lambda=jnp.log(l),
        )),
        ("Overlap10(legacy)", lambda o, r, l, b: ov10(o, bbox, r, l)),
    ]
    res = {}
    for name, fn in cases:
        t1, _, _ = bench_fn(jax.jit(fn), op1, rd1, l1, ba1, warmup=2, repeats=6)
        res[name] = t1
        print(f"  {name:24s}: {t1:7.3f} ms (single)")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    results = {"mode": args.mode}
    results["unit_parity_40x40"] = check_unit_parity_40x40()
    lls_40 = [-13.3, -11.5, -9.23, -7.0, -5.0, -2.0, 0.0, 3.0]
    regimes_40 = [
        ("1st_order", dict(nsub=4, interpolation="cubic_hermite", reg_type="first-order", lens_light_mode="none"), lls_40),
        ("2nd_order", dict(nsub=4, interpolation="cubic_hermite", reg_type="second-order", lens_light_mode="none"), lls_40),
    ]
    if args.mode == "full":
        regimes_40.extend([
            ("1st_WidePSF0.15", dict(nsub=4, interpolation="cubic_hermite", reg_type="first-order", lens_light_mode="none", psf_sigma_override=0.15), lls_40),
            ("1st_AdaptRho3", dict(nsub=4, interpolation="cubic_hermite", reg_type="first-order", lens_light_mode="none", adaptive_rho=3.0), lls_40),
        ])
    results["acc_40x40"] = run_accuracy_suite(40, regimes_40)
    results["ad_40x40"] = check_smoothness_and_autodiff(40)
    results["timing_80x80"] = run_standalone_timing(80)

    if args.mode == "full":
        lls_80 = [-13.3, -11.5, -9.23, -7.0, -5.0, -2.0, 0.0, 3.0]
        results["acc_80x80"] = run_accuracy_suite(80, [
            ("1st_order", dict(nsub=4, interpolation="cubic_hermite", reg_type="first-order", lens_light_mode="none"), lls_80),
            ("2nd_order", dict(nsub=4, interpolation="cubic_hermite", reg_type="second-order", lens_light_mode="none"), lls_80),
            ("1st_WidePSF0.15", dict(nsub=4, interpolation="cubic_hermite", reg_type="first-order", lens_light_mode="none", psf_sigma_override=0.15), lls_80),
        ])
        results["ad_80x80"] = check_smoothness_and_autodiff(80)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON to {out_path}")


if __name__ == "__main__":
    main()
