"""Synthetic checks for the tuned profile derivative and CUDA kernels."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.fast_nnls import _cuda_error
from TinyLensGpu.utils.fast_nnls.solver import FP32, Options, solve, solve_logdet
from TinyLensGpu.utils.fast_nnls.profile_ad import fit_score


@pytest.fixture(scope="module", autouse=True)
def highest_precision():
    with jax.default_matmul_precision("highest"):
        yield


@pytest.fixture(scope="module")
def cuda():
    reason = _cuda_error()
    if reason:
        pytest.skip(reason)


CUDA = pytest.mark.usefixtures("cuda")
CONFIGS = pytest.mark.parametrize("opts", [Options(backend="jax"), FP32], indirect=True)


@pytest.fixture
def opts(request):
    if request.param == FP32:
        request.getfixturevalue("cuda")
    return request.param


def system():
    h = jnp.array([[1.5, -0.3, 0.1], [-0.1, 1.0, 0.3], [0.5, 0.2, 0.8]], "f4")
    x = jnp.array([0.6, 0.0, 1.7], "f4")
    b = ((h + h.T) / 2) @ x - jnp.array([0.0, 0.2, 0.0], "f4")
    return h, b


def block_matrix(n, seed=5143):
    rng = np.random.default_rng(seed + n)
    t = np.zeros((n * n, n * n))
    for i in range(n):
        row = slice(i * n, (i + 1) * n)
        t[row, row] = rng.normal(size=(n, n))
        if i:
            t[row, slice((i - 1) * n, i * n)] = rng.normal(size=(n, n))
    a = t @ t.T / n + np.eye(n * n) * 0.05
    return ((a + a.T) * 0.5).astype("f4")


@CONFIGS
def test_profile_derivative_at_a_changing_constraint(opts):
    # At t=0 the first coefficient changes status, but its contribution
    # to the fitted energy vanishes quadratically. Both logdet terms remain.
    def score(t):
        a = jnp.array([jnp.exp(0.5 * t), 1.2 - 0.1 * t], dtype=t.dtype)
        y = jnp.array([t, 1.25], dtype=t.dtype)
        r = jnp.array([1.3, 0.7], dtype=t.dtype)
        value, good = fit_score(
            jnp.diag(a * a + r),
            a * y,
            jnp.diag(a),
            y,
            jnp.ones_like(y),
            None,
            jnp.diag(r),
            jnp.ones((), t.dtype),
            0.0,
            opts,
            "auto",
        )
        return jnp.where(good, value, jnp.nan)

    t = jnp.array([-0.2, -1e-4, -1e-7, 0.0, 1e-7, 1e-4, 0.2], dtype="f4")
    values, gradient = jax.jit(jax.vmap(jax.value_and_grad(score)))(t)
    _, forward = jax.jit(lambda t: jax.jvp(jax.vmap(score), (t,), (jnp.ones_like(t),)))(
        t
    )
    u = np.array(t, dtype=float)
    a = np.column_stack([np.exp(0.5 * u), 1.2 - 0.1 * u])
    da = np.column_stack([0.5 * a[:, 0], np.full_like(u, -0.1)])
    y = np.column_stack([u, np.full_like(u, 1.25)])
    h = a * a + [1.3, 0.7]
    b = a * y
    z = np.maximum(b, 0) / h
    value = -0.5 * np.sum(y * y - b * z + np.log(h), axis=1)
    slope = -u + np.sum(
        z * (a * [1.0, 0.0] + da * y) - (z * z + 1 / h) * (a * da), axis=1
    )
    np.testing.assert_allclose(values, value, atol=3e-6, rtol=2e-5)
    np.testing.assert_allclose(gradient, slope, atol=3e-6, rtol=2e-5)
    np.testing.assert_allclose(forward, slope, atol=3e-6, rtol=2e-5)


@CONFIGS
def test_independent_logdet_gradient_and_pivot_guard(opts):
    assert opts.logdet_pivot_max is None
    h = jnp.asarray([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.9995], [0.9995, 1.0]]], "f4")
    b = jnp.array([-1.0, -0.5], "f4")  # no free coefficients
    for threshold in [None, 256.0]:
        cfg = replace(opts, logdet_pivot_max=threshold)

        def fn(a):
            x, half, info = solve_logdet(a, b, cfg)
            return half, (x, info.refactored)

        (_, (x, flag)), grad = jax.jit(jax.vmap(jax.value_and_grad(fn, has_aux=True)))(
            h
        )
        assert flag.tolist() == [False, threshold is not None]
        assert np.all(x == 0)
        np.testing.assert_allclose(
            grad,
            0.5 * np.linalg.inv(np.asarray(h, float)),
            rtol=2e-4 if threshold is None else 2e-6,
            atol=5e-6,
        )


def _synthetic(t, opts, mode, truth):
    # Joint fit, dynamic scale, nonuniform noise, one binding source and
    # two lens-light coefficients, one of which is also binding.
    design = jnp.asarray(
        [
            [1, 0, 0.1, 0.05],
            [0.1, 1, 0, 0.05],
            [0, 0.1, 1, 0.1],
            [0, 0, 0.2, 1],
            [0.13, 0.2, 0.1, 0.2],
        ],
        t.dtype,
    )
    design = design + 0.1 * t[0] + t[1] * design**2
    data = jnp.array([1.4, -1.0, 2.1, -1.2, 0.3], t.dtype) + 0.3 * t[2]
    noise = jnp.linspace(0.4, 1.1, 5, dtype=t.dtype) + t[3] * 0.05
    w = jnp.array([0.5, 0.7, 1, 1], t.dtype).at[:2].multiply(jnp.exp(t[4]))
    reg = jnp.array([[2.0, -0.4], [-0.4, 1.0]], t.dtype) + t[5] * 0.1
    lam, eps = jnp.exp(t[6]), 0.07
    a = design * w / noise[:, None]
    r = jax.scipy.linalg.block_diag(lam * reg, jnp.eye(2, dtype=t.dtype) * eps)
    y = data / noise
    h, b = a.T @ a + r, a.T @ y
    if truth:
        ix = jnp.array([0, 2])
        z = jnp.zeros_like(b).at[ix].set(jnp.linalg.solve(h[jnp.ix_(ix, ix)], b[ix]))
        residual = y - a @ z
        return -0.5 * (residual @ residual + z @ r @ z + jnp.linalg.slogdet(h)[1])
    score, good = fit_score(h, b, design, data, noise, w, reg, lam, eps, opts, mode)
    return jnp.where(good, score, jnp.nan)


@pytest.mark.parametrize("mode", ["auto", "envelope", "refined"])
@CONFIGS
def test_envelope_in_original_image_coordinates(opts, mode):
    t = jnp.linspace(-0.2, 0.2, 7, dtype="f4")
    u = jnp.linspace(1.0, -0.2, 7, dtype=t.dtype)

    def run(truth):
        def value(v):
            return _synthetic(v, opts, mode, truth)

        y, g = jax.jit(jax.value_and_grad(value))(t)
        _, gt = jax.jit(lambda v: jax.jvp(value, (v,), (u,)))(t)
        np.testing.assert_allclose(gt, u @ g, rtol=2e-5, atol=3e-6)
        return y, g

    for v, ref in zip(run(False), run(True)):
        np.testing.assert_allclose(v, ref, rtol=3e-5, atol=5e-6)


@pytest.mark.slow
@CUDA
def test_inner_map_joint_gradients_and_irregular_chunk():
    n = 1801
    t = jnp.linspace(0.4, 1.5, n, dtype="f4")
    h = jnp.diag(t)
    b = jnp.array([0.1, -0.3, 0.4], t.dtype)[:, None] * t
    opts = FP32

    def fn(h, b):
        x, ld, _ = solve_logdet(h, b, opts)
        return ld + jnp.mean(x)

    g = jax.jit(jax.vmap(jax.grad(fn, (0, 1)), in_axes=(None, 0)))(h, b)
    np.testing.assert_allclose(
        g[1], np.where(b > 0, 1 / (n * t), 0), rtol=2e-5, atol=1e-8
    )
    diag = np.diagonal(np.asarray(g[0]), axis1=1, axis2=2)
    np.testing.assert_allclose(
        diag, 0.5 / t - jnp.maximum(b, 0) / (n * t * t), rtol=2e-5, atol=1e-6
    )


@CONFIGS
def test_polish_reoptimizes_after_a_pixel_hits_zero(opts):
    from TinyLensGpu.utils.fast_nnls.profile_ad import _polish

    a = jnp.array([[1.0, 1.0], [0.0, 0.2]], "f4")
    y = jnp.array([1.0, -0.002], "f4")
    r = jnp.eye(2, dtype="f4") * 1.0e-4
    h = a.T @ a + r
    x = jnp.array([0.999, 0.001], "f4")
    z = jax.jit(lambda v: _polish(a, y, r, h, v, opts))(x)
    np.testing.assert_allclose(z, [1 / 1.0001, 0.0], atol=2e-7, rtol=1e-6)
    g = h @ z - a.T @ y
    assert g[1] > 0 and abs(g[0]) < 3e-7


def test_do_not_expose_incomplete_hessians():
    opts = Options(backend="jax")
    h, b = system()
    with pytest.raises(NotImplementedError, match="first derivatives"):
        jax.jacfwd(jax.grad(lambda c: solve(h, c, opts)[0].sum()))(b)
    t = jnp.zeros(7, "f4")
    with pytest.raises(NotImplementedError, match="first derivatives"):
        jax.jacfwd(jax.grad(lambda p: _synthetic(p, opts, "auto", False)))(t)


@CUDA
@pytest.mark.parametrize("n", [3, 4, 30, 50])
def test_fixed_band_prior_and_dense_fallback(n):
    from TinyLensGpu.ObservationModel.LensImage._structured_prior import (
        first_order_prior32,
    )

    a = block_matrix(n)
    band = np.abs(np.arange(n * n)[:, None] // n - np.arange(n * n) // n) <= 1
    tangent = np.where(
        band, np.random.default_rng(4).standard_normal(a.shape), 0.0
    ).astype("f4")
    f = jax.jit(jax.value_and_grad(first_order_prior32))
    value, grad = f(a)
    inverse = np.linalg.inv(a.astype(float))
    np.testing.assert_allclose(
        value, np.linalg.slogdet(a.astype(float))[1], rtol=1.0e-5, atol=1.0e-4
    )
    assert np.linalg.norm((grad - inverse)[band]) / np.linalg.norm(inverse[band]) < 1e-5
    _, actual = jax.jit(lambda q, d: jax.jvp(first_order_prior32, (q,), (d,)))(
        a, tangent
    )
    np.testing.assert_allclose(actual, np.sum(inverse * tangent), rtol=3e-4, atol=1e-4)
    if n < 10:
        off = a.copy()
        off[0, -1] = 0.001
        group = np.stack([a, off])
        v, g = jax.jit(jax.vmap(jax.value_and_grad(first_order_prior32)))(group)
        np.testing.assert_allclose(v, np.linalg.slogdet(group)[1], atol=5e-5)
        np.testing.assert_allclose(
            g, np.linalg.inv(group).transpose(0, 2, 1), atol=4e-5, rtol=2e-5
        )


@pytest.mark.parametrize("kernel_shape", [(2, 4), (5, 3), (1, 1)])
def test_direct_psf_includes_asymmetric_kernels_and_native_mask(kernel_shape):
    from TinyLensGpu.ForwardSimulation.LensImage._compact_psf import response_matrix
    from scipy.signal import convolve2d

    rng = np.random.default_rng(411)
    shape = (9, 13)
    k = rng.normal(size=kernel_shape)
    src = rng.choice(9 * 13, size=41, replace=False)
    fit = rng.choice(9 * 13, size=37, replace=False)
    image = np.zeros(shape)
    image.flat[src] = rng.normal(size=len(src))
    op = response_matrix(k, shape, fit, src)
    np.testing.assert_allclose(
        op @ image.flat[src], convolve2d(image, k, mode="same").flat[fit], atol=1e-14
    )


@CUDA
def test_schur_correction_and_capacity_fallback():
    from TinyLensGpu.utils.fast_nnls.profile_ad import _correction

    rng = np.random.default_rng(316520)
    n, capacity = 256, 64
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    h = a.T @ a + 0.2 * np.eye(n)
    v = rng.standard_normal((4, n))
    free = np.stack([rng.permutation(np.arange(n) >= k) for k in (0, 17, 64, 110)])
    expected = np.zeros_like(v)
    for row, active in enumerate(free):
        expected[row, active] = np.linalg.solve(
            h[np.ix_(active, active)], v[row, active]
        )
    f = jax.jit(jax.vmap(_correction(FP32, capacity), in_axes=(None, 0, 0, None)))
    for rows in (3, 4):
        result = f(
            h.astype("f4"),
            free[:rows],
            v[:rows].astype("f4"),
            np.linalg.inv(h).astype("f4"),
        )
        np.testing.assert_allclose(result, expected[:rows], atol=3.0e-6, rtol=2.0e-5)
        np.testing.assert_array_equal(np.asarray(result)[~free[:rows]], 0.0)


@CUDA
@pytest.mark.parametrize(
    "n,k",
    [
        (1, 1),
        (61, 39),
        (64, 64),
        (67, 67),
        (900, 900),
        (902, 902),
        (1801, 113),
        (2500, 2500),
    ],
)
def test_symmetric_product_skips_only_structural_zeros(n, k):
    from TinyLensGpu.utils.fast_nnls.gpu import symmetric_product

    rng = np.random.default_rng(n + 192)
    a = rng.standard_normal((2, n, k), dtype=np.float32)
    upper = n == k
    if upper:
        a = np.triu(a)
    out = np.asarray(jax.jit(jax.vmap(lambda x: symmetric_product(x, upper=upper)))(a))
    assert out.shape == (2, n, n)
    np.testing.assert_array_equal(out, out.transpose(0, 2, 1))
    assert np.isfinite(out).all()
    # Test rows on either side of each tile boundary against FP64, including
    # both the mirror and partial edge tiles of a non-aligned final block.
    rows = np.unique(np.r_[np.arange(0, n, 64), np.arange(63, n, 64), n - 1])
    ref = a[:, rows, :].astype(float) @ a.transpose(0, 2, 1).astype(float)
    diff = np.linalg.norm(out[:, rows, :] - ref) / np.linalg.norm(ref)
    assert diff < 4e-6


@CUDA
def test_dense_gram_has_a_transposable_jvp():
    from TinyLensGpu.ForwardSimulation.LensImage._compact_psf import _gram

    rng = np.random.default_rng(3401)
    design, tangent = rng.normal(size=(2, 73, 195)).astype("f4")
    u = rng.normal(size=(195, 195)).astype("f4")

    def both(a, da, c):
        y, dy = jax.jvp(_gram, (a,), (da,))
        reverse = jax.grad(lambda x: jnp.sum(_gram(x) * c))(a)
        return y, dy, reverse

    y, dy, grad = jax.jit(both)(design, tangent, u)
    a = design.astype("f8")
    da = tangent.astype("f8")
    np.testing.assert_allclose(y, a.T @ a, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dy, a.T @ da + da.T @ a, rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(grad, a @ (u.astype("f8") + u.T), rtol=1e-5, atol=4e-5)
