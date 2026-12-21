"""Public dense NNLS contract and first-order derivative checks."""

import os
from pathlib import Path
import subprocess
import sys

import jax
from TinyLensGpu.utils.fast_nnls.precision import enable_x64
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls

from TinyLensGpu.ObservationModel import FastNNLSOptions, PixelizedImageProbModel
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light.pixelized_source import (
    PixelizedSourceModel,
)
from TinyLensGpu.PhysicalModel.LensImage.Parametric.Mass import SIE
from TinyLensGpu.PhysicalModel.LensImage.composite import PhysicalModel
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.utils import fast_nnls


@pytest.mark.parametrize("backend", ["auto", "jax"])
def test_spd_value_and_free_set_derivative(backend):
    opts = FastNNLSOptions(backend)
    rng = np.random.default_rng(372)
    a = rng.normal(size=(83, 37))
    y = rng.normal(size=83)
    h, b = jnp.asarray(a.T @ a, "f4"), jnp.asarray(a.T @ y, "f4")
    expected = nnls(a, y)[0]
    x, chol, info = jax.jit(lambda h, b: fast_nnls.solve(h, b, opts))(h, b)
    assert info.converged and not info.refactored
    assert np.min(x) >= 0
    np.testing.assert_allclose(x, expected, atol=3e-6)
    factor = np.asarray(chol, dtype=float)
    np.testing.assert_allclose(factor @ factor.T, h, atol=5e-5, rtol=5e-6)
    free = np.ix_(expected > 0, expected > 0)
    inverse = np.zeros_like(a.T @ a)
    inverse[free] = np.linalg.inv((a.T @ a)[free])

    def fn(v):
        return fast_nnls.solve(h, v, opts)[0]

    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(derivative(fn))(b), inverse, atol=1e-7)


def test_options_and_cuda_unavailability(monkeypatch):
    with pytest.raises(ValueError, match="backend"):
        FastNNLSOptions("unknown")
    with pytest.raises(ValueError, match="logdet_pivot_max"):
        FastNNLSOptions(logdet_pivot_max=0.5)
    monkeypatch.setattr(fast_nnls, "_cuda_error", lambda: "missing compiler")
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    with pytest.warns(RuntimeWarning, match="missing compiler"):
        assert FastNNLSOptions().resolve(jnp.float32, 10).backend == "jax"
    with pytest.raises(RuntimeError, match="missing compiler"):
        FastNNLSOptions("cuda").resolve(jnp.float32, 10)
    assert FastNNLSOptions().resolve(jnp.float32, 8193).backend == "jax"
    with pytest.raises(RuntimeError, match="float32"):
        FastNNLSOptions("cuda").resolve(jnp.float64, 10)


def test_device_dispatch_in_subprocess():
    # A CUDA FFI call in a CPU executable can crash the interpreter.
    if jax.default_backend() != "gpu":
        pytest.skip("requires both GPU and CPU")
    subprocess.run(
        [sys.executable, "-c", "from test_fast_nnls import _check_devices; _check_devices()"],
        cwd=Path(__file__).parent,
        env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        check=True,
        timeout=120,
    )


def _check_devices():
    cpu = jax.devices("cpu")[0]
    fn = jax.jit(lambda h, b: fast_nnls.solve(h, b)[0])
    for device in (cpu, jax.devices("gpu")[0], cpu):
        with jax.default_device(device):
            h = jnp.eye(3, dtype="f4")
            b = jnp.ones(3, dtype="f4")
            ir = fn.lower(h, b).as_text()
            assert ("tinylens_nnls_" in ir) == (device != cpu and fast_nnls._cuda_error() is None)
            np.testing.assert_allclose(fn(h, b), 1.0)
    h, b = jax.device_put((h, b), cpu)
    np.testing.assert_allclose(fast_nnls.solve(h, b)[0], 1.0)
    with jax.disable_jit():
        assert FastNNLSOptions().resolve(h.dtype, b.size).backend == "jax"
    with pytest.raises((NotImplementedError, RuntimeError), match="cuda|CUDA"):
        jax.jit(lambda a, v: fast_nnls.solve(a, v, FastNNLSOptions("cuda")))(h, b)
    with jax.default_device(cpu):
        model = _model()
        theta = jnp.asarray(model.get_values(), "f4")
        grad = jax.jit(jax.value_and_grad(model))
        assert "tinylens_nnls_" not in grad.lower(theta).as_text()
        value, g = grad(theta)
        assert np.isfinite(value) and np.isfinite(g).all()


def test_fp64_compatibility_and_invalid_system():
    with enable_x64():
        h = jnp.diag(jnp.asarray([1.0, 2.0], jnp.float64))
        b = jnp.asarray([-1.0, 1.0], jnp.float64)
        x, _, info = jax.jit(fast_nnls.solve)(h, b)
        assert x.dtype == jnp.float64 and info.converged
        np.testing.assert_allclose(x, [0.0, 0.5], atol=1e-10)
        _, _, info = fast_nnls.solve(-h, b)
        assert not info.converged


def _model(solver="nnls", **kwargs):
    lens = SIE(theta_E=0.12, e1=0.05, e2=0.03, center_x=0.01, center_y=0.005)
    lens.theta_E.to_dynamic()
    for p in (lens.e1, lens.e2, lens.center_x, lens.center_y):
        p.to_static()
    strength = ParamU(
        "log_lambda_reg",
        0.0,
        prior_type="uniform",
        prior_settings=[-2.0, 2.0],
        limits=[-3.0, 3.0],
    )
    strength.to_dynamic()
    source = PixelizedSourceModel(n=5, log_lambda_reg=strength)
    model = PhysicalModel(lens_mass=[lens], source_light=[source], lens_light=[])
    y, x = np.indices((10, 10))
    return PixelizedImageProbModel(
        image_data=np.exp(-((x - 5) ** 2 + (y - 4) ** 2) / 6).astype("f4"),
        noise_map=np.full(x.shape, 0.1, "f4"),
        dpix=0.08,
        phys_model=model,
        psf_kernel=np.array([[0, 0.1, 0], [0.1, 0.5, 0.2], [0, 0.1, 0]], "f4"),
        mask=(x + y < 2),
        arc_mask=(x + y < 4),
        nsub=2,
        solver_type=solver,
        **kwargs,
    )


@pytest.mark.integration
def test_profile_reconstruction_batch_and_compatibility():
    m = _model()
    assert m._compact is not None
    t = jnp.asarray(m.get_values(), "f4")
    batch = jnp.stack([t, t.at[-1].add(0.1)])
    v, g = jax.jit(jax.vmap(jax.value_and_grad(m)))(batch)
    result = jax.jit(m.evaluate)(t)
    assert result.solver_info is None and np.all(np.isfinite(g))
    assert np.isfinite(result.source_pixels).all() and np.min(result.source_pixels) >= 0
    np.testing.assert_allclose(result.log_evidence, v[0], atol=2e-4)
    direct = _model(
        compact_psf=False,
        structured_prior=False,
        fast_nnls_options=FastNNLSOptions("jax"),
    )
    assert direct._compact is None
    vd, gd = jax.jit(jax.value_and_grad(direct))(t)
    np.testing.assert_allclose(v[0], vd, atol=5e-4)
    np.testing.assert_allclose(g[0], gd, rtol=2e-3, atol=5e-3)
    legacy = _model("jaxnnls")
    assert legacy._compact is None
    np.testing.assert_allclose(jax.jit(legacy)(t), vd, atol=2e-3)
    reconstruct = jax.jit(m.evaluate)
    assert np.isfinite(
        jax.jit(jax.grad(lambda q: reconstruct(q).source_pixels.sum()))(t)
    ).all()
