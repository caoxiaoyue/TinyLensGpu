"""Issue 26. Run one named configuration and backend per process."""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from gradient_report import jobs
from scipy.optimize import brentq

from tests.test_unstructured_joint import ANCHORS, MASK, NOISE, PSF
from tests.test_unstructured_joint import fit as sis
from tests.test_unstructured_joint_positive import scene
from tests.test_unstructured_operator_joint import DATA, joint_shear_fit
from tests.test_unstructured_operator_luminosity import dynamic_rho, weighted
from tests.test_unstructured_slq import fit
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.ObservationModel.LensImage.pixelized_image_model_operator import (
    PixelizedImageProbModelOperator,
)
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel, Shear
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.lensing import UnstructuredConfig


def build_geometry_case(case, method, opts):
    cls = (
        PixelizedImageProbModel
        if opts.pop("dense", False)
        else PixelizedImageProbModelOperator
    )
    if case in ("boundary", "stationary"):
        return sis(dynamic=True, backend=cls, order=0, **opts)
    ramp = case.startswith("rho")
    if ramp:
        masses = [Shear(0.0, 0.0)]
        # At zero shear the reference nodes are precisely the image anchors.
        with jax.experimental.enable_x64():
            anchors = np.asarray(
                weighted("graph", "derivative", projection=4, dense=True)
                .evaluate(jnp.array([1.2]))
                .source_grid.nodes
            )
    else:
        masses = [EPL(0.31, 2.07, 0.12, -0.08, 0.018, -0.027), Shear(0.037, 0.021)]
        for mass, names in zip(
            masses, ["theta_E gamma e1 e2 center_x center_y", "gamma1 gamma2"]
        ):
            for name in names.split():
                getattr(mass, name).to_dynamic()
        anchors = (np.indices((3, 4)).reshape(2, -1).T - [1, 1.5]) * 0.55
        anchors += np.random.default_rng(7).normal(size=anchors.shape) * 0.04
    config = UnstructuredConfig(
        first_order_method=method,
        first_order_damping=0.001 if case.endswith("weak") else 0.1,
        bandwidth_scale=5,
        reg_bandwidth_scale=8,
        max_neighbors=16,
        max_reg_neighbors=16,
        chunk_size=16,
    )
    if case.endswith("defaults"):
        config = UnstructuredConfig(first_order_method=method)
    src = PixelizedSourceModel(
        source_grid_type="unstructured",
        n_nodes=len(anchors),
        unstructured_config=config,
        regularization_type="first-order",
        log_lambda_reg=np.log(2.5),
        adaptive_reg_rho=dynamic_rho(),
        adaptive_reg_weighting_scheme="derivative",
        adaptive_reg_projection_n=4 if ramp else None,
    )
    if not ramp:
        src.log_lambda_reg.to_dynamic()
    return cls(
        DATA,
        np.full_like(DATA, 0.2) if ramp else NOISE,
        np.ones((1, 1)) if ramp else PSF,
        0.4,
        PhysicalModel(lens_mass=masses, source_light=[src]),
        mask=None if ramp else MASK,
        adapt_image=DATA[::-1],
        nsub=1 if ramp else 2,
        image_plane_anchors=anchors,
        **opts,
    )


def support_gap(b):
    # Independent SIS trace and all-node KDE for a required subray.
    def trace(x):
        return x - b * x / np.linalg.norm(x, axis=-1, keepdims=True)

    nodes = trace(ANCHORS)
    h = 3 * np.linalg.norm(nodes - nodes.mean(axis=0)) / len(nodes)

    def kernel(q):
        return np.maximum(1 - q, 0) ** 4 * (4 * q + 1)

    density = kernel(np.linalg.norm(nodes[:, None] - nodes, axis=-1) / h).sum(axis=1)
    base = 3 * np.sqrt(np.mean(np.pi * h * h / (7 * density)))
    d = np.linalg.norm(trace(np.array([0.7, 0.3])) - nodes, axis=-1)
    deficit = max(0, 1 - kernel(d / (1.2 * base)).sum() / 0.25)
    return d - base * (1 + 0.18 * deficit**3)


STEPS = (4e-5, 2e-5, 1e-5, 5e-6)


def build(case, backend, x64):
    dense = backend == "dense"
    opts = (
        {"dense": True}
        if dense
        else {"slq_seed": 9, "slq_probe_count": 16, "slq_lanczos_steps": 12}
    )
    if backend == "low":
        opts.update(slq_probe_count=4, slq_lanczos_steps=6)
    if backend == "default":
        opts = {}
    method = "mls" if "mls" in case else "graph"
    if "wide" in case:
        opts.update(damping=0.1, reg_width=8)
    if case == "rho":
        return weighted("graph", "derivative", projection=4, **opts)
    if case == "positive":
        if dense:
            kw = {"solver_type": "nnls"}
        else:
            kw = dict(
                backend=PixelizedImageProbModelOperator,
                solver_type="pnpg",
                pnpg_rtol=1e-9 if x64 else 1e-5,
                preconditioner_type="block",
                block_size=3,
                **opts,
            )
        return sis(dynamic=True, order=1, data=scene(1, True)[2], **kw)
    if case.startswith("positive"):
        if dense:
            opts.update(solver_type="nnls")
        else:
            opts.update(
                solver_type="pnpg",
                pnpg_max_iter=1000
                if backend == "short" or case == "positivegraph"
                else 20000,
                pnpg_rtol=1e-9 if x64 else 1e-5,
            )
        return joint_shear_fit(method, rho=1.2, adapt_image=DATA[::-1], **opts)
    if case.startswith("joint"):
        if not dense:
            opts.update(preconditioner_type="block", block_size=5)
        return joint_shear_fit(method, **opts)
    if case.startswith("source"):
        return fit(method, **opts)
    return build_geometry_case(case, method, opts)


def run(case, backend, x64):
    model = build(case, backend, x64)

    def score(t):
        r = model.evaluate(t)
        return r.log_evidence, (
            r.source_pixels,
            r.lens_amplitudes,
            r.solver_info,
            r.source_grid.nodes,
        )

    theta = model.get_values()
    call = jax.jit(jax.value_and_grad(score, has_aux=True))
    if case in ("boundary", "stationary"):
        root = brentq(lambda b: support_gap(b)[2], 0.85, 0.90)
        # The first stationary point was bracketed by the dense FP64
        # Einstein-radius gradient at 0.2 and 0.25. Replay it unchanged.
        if case == "stationary" and x64 and backend == "dense":
            zero = brentq(lambda b: float(call(theta.at[0].set(b))[1][0]), 0.2, 0.25)
            np.testing.assert_allclose(zero, 0.23844242239476654, atol=1e-10, rtol=0)
        for b in (
            (0.23844242239476654,)
            if case == "stationary"
            else (0.25, 0.499, 0.49999, 0.5, 0.50001, 0.501, root)
        ):
            yield measure(case, backend, x64, call, theta.at[0].set(b))
    else:
        yield measure(case, backend, x64, call, theta)


def measure(case, backend, x64, call, theta):
    (v, aux), g = call(theta)
    info = aux[2]

    def active(aux):
        src, lens = aux[:2]
        return (
            np.flatnonzero(np.r_[src, lens] == 0).tolist()
            if case.startswith("positive")
            else []
        )

    row = {
        "case": case,
        "backend": backend,
        "bits": 64 if x64 else 32,
        "theta": np.array(theta).tolist(),
        "score": float(v),
        "ad": [float(x) if np.isfinite(x) else None for x in np.asarray(g)],
        "active": active(aux),
        "info": str(info),
    }
    if np.all(np.isfinite(g)) and v > -1e10:
        move = np.full(len(theta), 0.001)
        if len(theta) == 2:
            move = np.array([0.015, -0.12])
        if case == "rho":
            move[0] = 0.2
        (other, a), _ = call(theta + move)
        row.update(delta=float(other - v), shift_active=active(a))
        if x64:
            fd = []
            for h in (
                (3.2e-4, 1.6e-4, 8e-5) + STEPS
                if case == "positivemls" and backend == "full"
                else STEPS
            ):
                estimates = []
                for d in h * np.eye(len(theta)):
                    (vp, ap), gp = call(theta + d)
                    (vm, am), gm = call(theta - d)
                    if (
                        min(vp, vm) <= -1e10
                        or not np.isfinite([gp, gm]).all()
                        or active(ap) != active(am)
                        or active(ap) != active(aux)
                    ):
                        row.setdefault("invalid_stencils", []).append(
                            [h, len(estimates), active(ap), active(am)]
                        )
                    estimates.append(float((vp - vm) / (2 * h)))
                fd.append(estimates)
            row.update(fd=fd)
    return row


if __name__ == "__main__":
    if tuple(sys.argv[1:]) not in set(jobs()):
        sys.exit("Choose a pair from gradient_report.py --jobs")
    for bits in (64, 32):
        with jax.experimental.enable_x64(bits == 64):
            for result in run(*sys.argv[1:], bits == 64):
                print(json.dumps(result, allow_nan=False), flush=True)
        jax.clear_caches()
