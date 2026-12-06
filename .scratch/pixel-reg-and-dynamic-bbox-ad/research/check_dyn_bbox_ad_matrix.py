"""Matrix verification of dynamic source-bbox autodiff vs central finite differences
across all dense/operator solvers, evidence_logdet modes, reg orders, units,
adaptive rho, interpolation modes, and outlier_frac.
"""

from __future__ import annotations

import os
import traceback

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["JAX_ENABLE_X64"] = "true"

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import TinyLensGpu  # noqa: E402, F401
from TinyLensGpu.ForwardSimulation import SimulatorConfig  # noqa: E402
from TinyLensGpu.ForwardSimulation.LensImage.pixelized import PixelizedLensSimulator  # noqa: E402
from TinyLensGpu.Inference import ParamU  # noqa: E402
from TinyLensGpu.ObservationModel import PixelizedImageProbModel  # noqa: E402
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (  # noqa: E402
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, SersicEllipse, Shear  # noqa: E402
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel  # noqa: E402


def make_synthetic(joint=False, source_n=8):
    npix, dpix, nsub = 18, 0.10, 2
    axis = (np.arange(npix) - (npix - 1) / 2) * dpix
    radius = np.hypot(axis[:, None], axis[None, :])
    mask = radius > 0.85
    seed_mask = mask | (radius < 0.23)
    psf = np.array([[0.0, 0.03, 0.0], [0.11, 0.67, 0.08], [0.0, 0.11, 0.0]], dtype=np.float64)
    geometry = dict(
        dpix=dpix, nsub=nsub, psf_kernel=psf, mask=mask,
        source_seed_mask=seed_mask, source_support_mask=seed_mask,
    )
    mass = EPL(theta_E=0.47, gamma=2.25, e1=0.11, e2=-0.041, center_x=0.019, center_y=-0.016)
    shear = Shear(gamma1=0.041, gamma2=0.027)
    src = PixelizedSourceModel(n=source_n, log_lambda_reg=0.0, regularization_type="first-order")
    lens_light = []
    if joint:
        ll = SersicEllipse(R_sersic=0.19, n_sersic=1.4, Ie=1.0, e1=0.08, e2=0.025, center_x=-0.012, center_y=0.016)
        ll.Ie.to_static(1.0)
        lens_light.append(ll)
    phys = PhysicalModel(lens_mass=[mass, shear], source_light=[src], lens_light=lens_light)
    sim = PixelizedLensSimulator(phys, SimulatorConfig(npix=npix, **geometry))
    yy, xx = np.indices((source_n, source_n))
    source_pixels = np.exp(-0.5 * (((xx - (source_n - 1) / 2) / (0.12 * source_n)) ** 2 + ((yy - (source_n - 1) / 2) / (0.14 * source_n)) ** 2))
    arc = sim.simulate(jnp.asarray(source_pixels.ravel()))
    if joint:
        image = sim.simulate(jnp.asarray(source_pixels.ravel()), lens_light_amplitudes=jnp.array([0.35]))
    else:
        image = arc
    noise = jnp.full_like(image, 0.024)
    return image, noise, arc, geometry


def check_case(
    name, *, backend, solver_type, evidence_logdet=None, reg_type="first-order",
    reg_units="pixel", rho=0.0, interp="bilinear", joint=False, outlier_frac=0.0, source_n=8,
):
    image, noise, arc, geometry = make_synthetic(joint=joint, source_n=source_n)
    theta_e = ParamU("theta_E", 0.49, limits=(0.36, 0.57))
    gamma = ParamU("gamma", 2.13, limits=(1.8, 2.6))
    log_lam_val = 0.5 if reg_units == "pixel" else (-3.2 if reg_type == "first-order" else (-6.0 if reg_type == "second-order" else 0.5))
    log_lam = ParamU("log_lambda_reg", log_lam_val, limits=(-15.0, 10.0))
    for p in (theta_e, gamma, log_lam):
        p.to_dynamic()
    mass = EPL(theta_E=theta_e, gamma=gamma, e1=0.11, e2=-0.041, center_x=0.019, center_y=-0.016)
    shear = Shear(gamma1=0.041, gamma2=0.027)
    src = PixelizedSourceModel(
        n=source_n,
        log_lambda_reg=log_lam,
        regularization_type=reg_type,
        regularization_units=reg_units,
        adaptive_reg_rho=rho,
        interpolation=interp,
    )
    lens_light = []
    if joint:
        ll = SersicEllipse(R_sersic=0.19, n_sersic=1.4, Ie=1.0, e1=0.08, e2=0.025, center_x=-0.012, center_y=0.016)
        ll.Ie.to_static(1.0)
        lens_light.append(ll)
    phys = PhysicalModel(lens_mass=[mass, shear], source_light=[src], lens_light=lens_light)

    shared = dict(
        image_data=image,
        noise_map=noise,
        phys_model=phys,
        differentiate_source_bbox=True,
        source_bbox_outlier_frac=outlier_frac,
        adapt_image=arc if rho > 0 else None,
        **geometry,
    )
    if backend == "dense":
        model = PixelizedImageProbModel(**shared, solver_type=solver_type)
    else:
        kw = dict(solver_type=solver_type, evidence_logdet=evidence_logdet)
        if solver_type == "pnpg":
            kw.update(pnpg_max_iter=2000, pnpg_rtol=1e-7)
        elif solver_type == "schur_apg":
            kw.update(schur_apg_max_iter=1500, schur_apg_rtol=1e-7)
        model = PixelizedImageProbModelOperator(**shared, **kw)
        model.pcg_rtol = 1e-11
        model.pcg_max_iter = 600

    theta = model.get_values()
    try:
        vg = jax.jit(jax.value_and_grad(model))
        val, grad = vg(theta)
        val_f = float(val)
        grad_np = np.asarray(grad, dtype=np.float64)
        step = 1e-6
        fd = np.array([
            (float(vg(theta + off)[0]) - float(vg(theta - off)[0])) / (2 * step)
            for off in step * jnp.eye(theta.size)
        ], dtype=np.float64)
        if not np.all(np.isfinite(grad_np)):
            print(f"  FAIL-NAN  | {name:42s} | grad={grad_np} | fd={fd}")
            return False
        abs_err = np.max(np.abs(grad_np - fd))
        rel_err = np.linalg.norm(grad_np - fd) / max(np.linalg.norm(fd), 1e-12)
        status = "PASS" if (rel_err < 1e-3 or abs_err < 1e-3) else "DIFF"
        print(f"  {status:9s} | {name:42s} | rel={rel_err:.2e} | abs={abs_err:.2e} | val={val_f:.2f}")
        if status != "PASS":
            print(f"              AD={grad_np}")
            print(f"              FD={fd}")
        return status == "PASS"
    except Exception as exc:
        print(f"  ERROR     | {name:42s} | {type(exc).__name__}: {exc}")
        return False


def main():
    cases = [
        # Dense paths
        ("dense_chol_0th_pix", dict(backend="dense", solver_type="cholesky", reg_type="zero-order")),
        ("dense_chol_1st_pix", dict(backend="dense", solver_type="cholesky", reg_type="first-order")),
        ("dense_chol_2nd_pix", dict(backend="dense", solver_type="cholesky", reg_type="second-order")),
        ("dense_chol_2nd_ang", dict(backend="dense", solver_type="cholesky", reg_type="second-order", reg_units="angular")),
        ("dense_chol_1st_rho2", dict(backend="dense", solver_type="cholesky", reg_type="first-order", rho=2.0)),
        ("dense_chol_2nd_rho2", dict(backend="dense", solver_type="cholesky", reg_type="second-order", rho=2.0)),
        ("dense_chol_1st_hermite", dict(backend="dense", solver_type="cholesky", reg_type="first-order", interp="cubic_hermite")),
        ("dense_chol_1st_joint", dict(backend="dense", solver_type="cholesky", reg_type="first-order", joint=True)),
        ("dense_chol_1st_outlier002", dict(backend="dense", solver_type="cholesky", reg_type="first-order", outlier_frac=0.02)),
        # Operator PCG + SLQ
        ("op_pcg_slq_0th_pix", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="zero-order")),
        ("op_pcg_slq_1st_pix", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="first-order")),
        ("op_pcg_slq_2nd_pix", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="second-order")),
        ("op_pcg_slq_2nd_ang", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="second-order", reg_units="angular")),
        ("op_pcg_slq_1st_rho2", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="first-order", rho=2.0)),
        ("op_pcg_slq_2nd_rho2", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="second-order", rho=2.0)),
        ("op_pcg_slq_1st_hermite", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="first-order", interp="cubic_hermite")),
        ("op_pcg_slq_1st_joint", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="first-order", joint=True)),
        ("op_pcg_slq_1st_outlier002", dict(backend="op", solver_type="pcg", evidence_logdet="slq", reg_type="first-order", outlier_frac=0.02)),
        # Operator Overlap & Block
        ("op_pcg_overlap_1st_pix", dict(backend="op", solver_type="pcg", evidence_logdet="overlap", reg_type="first-order")),
        ("op_pcg_overlap_2nd_pix", dict(backend="op", solver_type="pcg", evidence_logdet="overlap", reg_type="second-order")),
        ("op_pcg_block_1st_pix", dict(backend="op", solver_type="pcg", evidence_logdet="block", reg_type="first-order")),
        ("op_pcg_block_2nd_pix", dict(backend="op", solver_type="pcg", evidence_logdet="block", reg_type="second-order")),
        # Constrained solvers
        ("op_pnpg_slq_1st_pix", dict(backend="op", solver_type="pnpg", evidence_logdet="slq", reg_type="first-order")),
        ("op_schur_apg_slq_1st_joint", dict(backend="op", solver_type="schur_apg", evidence_logdet="slq", reg_type="first-order", joint=True)),
    ]
    print("Checking dynamic source-bbox autodiff across all paths:")
    passed = 0
    for name, kw in cases:
        if check_case(name, **kw):
            passed += 1
    print(f"\nSummary: {passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
