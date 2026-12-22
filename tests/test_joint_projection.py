"""Projection and transpose parity against independent dense FP64 arrays."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from TinyLensGpu.ForwardSimulation.LensImage import _ordered as ordered

def require(condition, message):
    assert condition, message

@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA only")
@pytest.mark.parametrize("e,d,n", [(1,1,1),(33,77,19),(4096,128,32)])
def test_projection(e,d,n):
    synthetic(np.random.default_rng(107), e,d,n,4)


def native64(weights, indices, parent, n):
    # Unordered subpixel support in a dense, uncompressed FP64 array.
    a = np.zeros((len(parent) // 16, n + 1), np.float64)
    np.add.at(a, (parent[:, None], indices), weights.astype(float) / 16)
    return a[:, :n]


def relative(x, truth):
    return float(np.linalg.norm(x - truth) / max(1e-20, np.linalg.norm(truth)))


def synthetic(rng, e, d, n, batch):
    parent = rng.permutation(np.repeat(np.arange(e, dtype="i"), 16))
    psf = rng.normal(size=(d, e)).astype("f")
    psf *= rng.random(size=psf.shape) < 0.21
    psf[-1, :] = 1.0
    if d > 64:
        psf[32:64, :] = 0.0
        psf[:, ::4] = 0.0
    psf[0, -1] = 1e-12
    project = ordered.make_projection(jnp.asarray(psf), parent, n)
    w = rng.random((batch, 16 * e, 4), dtype=np.float32)
    idx = rng.integers(0, n, size=w.shape, dtype="i")
    # All 64 coefficients at the uppermost source corner. Includes
    # the worst case in which one column touches every emitting pixel.
    idx[0] = n - 1
    w[0, :, :3] = 0
    if batch > 1:
        w[1] = 0  # many zero weights, but a nonzero tangent
    if batch > 2:
        idx[2, ::10, 0] = n  # omitted support sentinel
    dw = rng.normal(size=w.shape).astype("f")
    g = rng.normal(size=(batch, d, n)).astype("f")

    def diff(val, ids, delta, cot):
        def f(raw):
            return project(raw, ids)

        y, dy = jax.jvp(f, (val,), (delta,))
        return y, dy, jax.vjp(f, val)[1](cot)[0]

    execute = jax.jit(jax.vmap(diff))
    args = jax.device_put((w, idx, dw, g))
    outputs = jax.device_get(execute(*args))
    for _ in range(3):
        for x, y in zip(outputs, jax.device_get(execute(*args)), strict=True):
            np.testing.assert_array_equal(x.view("u4"), y.view("u4"))
    observed = []
    for i in range(batch):
        base = native64(w[i], idx[i], parent, n)
        y64 = psf.astype(float) @ base
        t64 = psf.astype(float) @ native64(dw[i], idx[i], parent, n)
        grad64 = (
            np.pad(psf.astype(float).T @ g[i], ((0, 0), (0, 1)))[
                parent[:, None], idx[i]
            ]
            / 16.0
        )
        y, t, grad = (o[i] for o in outputs)
        require(
            np.isfinite(y).all() and np.isfinite(t).all() and np.isfinite(grad).all(),
            "nonfinite projection",
        )
        if i == 1:
            require(
                np.all(y == 0) and np.any(t != 0),
                "lost the derivative at a zero weight",
            )
        observed.append([relative(y, y64), relative(t, t64), relative(grad, grad64)])
    err = np.max(observed, axis=0)
    print("synthetic", e, d, n, batch, "max rel", err, flush=True)
    require(err[0] < 2e-6 and max(err) < 1e-5, "synthetic sparse PSF or derivative")
    return dict(shape=[e, d, n], batch=batch, errors=err.tolist())


