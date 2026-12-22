"""Small design NNLS, independent of the pixelized Gram and Schur solvers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import nnls

from TinyLensGpu.ForwardSimulation import LensSimulator, SimulatorConfig
from TinyLensGpu.Inference import ParamU
from TinyLensGpu.ObservationModel import ImageProbModel
from TinyLensGpu.PhysicalModel import SIE, GaussianEllipse, PhysicalModel, SersicEllipse
from TinyLensGpu.utils.linear_solver import LinearSolver, fnnls_jax, solve_linear_system


@pytest.fixture
def cuda():
    if jax.default_backend() != "gpu" or len(jax.local_devices()) != 1:
        pytest.skip("requires one visible CUDA GPU")
    if not hasattr(jax.local_devices()[0], "compute_capability"):
        pytest.skip("requires NVIDIA CUDA")
    # The simulator also builds grids and augmented rows from Python scalars.
    with jax.experimental.enable_x64(False):
        yield


def fast(A, b):
    return solve_linear_system(A, b, "fast_nnls")[0]


def test_selection_and_legacy_compatibility():
    cfg = SimulatorConfig(dpix=0.1, npix=10, nsub=1, psf_kernel=jnp.ones((1, 1)))
    lens = GaussianEllipse(flux=1.0, sigma=0.2)
    mge = PhysicalModel(lens_light=[lens])
    mixed = PhysicalModel(
        lens_light=[GaussianEllipse(flux=1.0, sigma=0.2), SersicEllipse(Ie=1.0)]
    )
    assert LensSimulator(mge, cfg).linear_solver.solver_type == "nnls"
    assert LensSimulator(mixed, cfg).linear_solver.solver_type == "jaxnnls"
    with pytest.raises(ValueError, match="solver_type"):
        LinearSolver("invalid")
    A, b = jnp.eye(2, dtype=jnp.float32), jnp.array([1.0, -1.0], dtype=jnp.float32)
    expected = fnnls_jax(A, b)
    np.testing.assert_allclose(LinearSolver("jaxnnls").solve(A, b)[0], expected[0])
    with jax.default_device(jax.devices("cpu")[0]):
        with pytest.raises(ValueError, match="fast_nnls"):
            fast(A, b)
        np.testing.assert_allclose(
            LinearSolver().solve(A, b)[0], expected[0], atol=1e-6
        )
    with pytest.raises(ValueError, match="128 columns"):
        fast(jnp.zeros((2, 129), dtype=jnp.float32), b)
    with jax.experimental.enable_x64():
        with pytest.raises(ValueError, match="float32"):
            fast(A.astype(jnp.float64), b.astype(jnp.float64))
        assert (
            LinearSolver().solve(A.astype(jnp.float64), b.astype(jnp.float64))[0].dtype
            == jnp.float64
        )


def test_auto_respects_explicit_cpu_arrays_on_cuda_host(cuda):
    cpu = jax.devices("cpu")[0]
    A, b = jax.device_put((np.eye(3, dtype="f"), np.array([1, -2, 3], "f")), cpu)
    expected = fnnls_jax(A, b)
    for solve in (solve_linear_system, jax.jit(solve_linear_system)):
        x, residual = solve(A, b)
        assert x.device == cpu
        np.testing.assert_allclose(x, expected[0], atol=1e-6)
        np.testing.assert_allclose(residual, expected[1], atol=1e-6)


@pytest.mark.parametrize("n", [1, 20, 32, 40, 60, 64, 80, 120, 128])
def test_cuda_batch_repeated_columns_and_partial_tiles(cuda, n):
    radius = np.linspace(0, 2, 257)
    widths = np.geomspace(0.025, 3.5, (n + 1) // 2)
    block = np.exp(-0.5 * (radius[:, None] / widths) ** 2) / widths**2
    design = np.vstack([np.tile(block, (1, 2))[:, :n], 0.001 * np.eye(n)]).astype("f")
    target = np.pad(np.exp(-radius * 2.4), (0, n)).astype("f")
    batch = jnp.asarray(np.stack([target, -target, target * 0.01]))
    fn = jax.jit(jax.vmap(fast, in_axes=(None, 0)))
    x = np.asarray(fn(jnp.asarray(design), batch))
    assert np.isfinite(x).all() and np.all(x >= 0)
    np.testing.assert_array_equal(x[1], 0)
    ref = nnls(design.astype(float), target.astype(float), maxiter=3000)[0]
    # Degenerate coefficients aren't identifiable; check their prediction.
    np.testing.assert_allclose(design @ x[0], design @ ref, atol=3e-4, rtol=2e-4)
    np.testing.assert_allclose(
        design @ x[2], 0.01 * (design @ ref), atol=3e-6, rtol=2e-4
    )


def test_lens_only_default_matches_fast_batch(cuda):
    lens = [
        GaussianEllipse(flux=1.0, sigma=w, e1=0.1, e2=0.0, center_x=0.0, center_y=0.0)
        for w in (0.1, 0.3)
    ]
    cfg = SimulatorConfig(dpix=0.1, npix=16, nsub=2, psf_kernel=jnp.ones((1, 1)))
    model = PhysicalModel(lens_light=lens)
    images = jnp.broadcast_to(jnp.ones((16, 16)), (128, 16, 16))

    def run(mode):
        sim = LensSimulator(model, cfg, solver_type=mode)

        def fit(image):
            return sim.simulate(
                use_linear=True, image_map=image, noise_map=jnp.ones_like(image),
                return_intensity=True,
            )[1]

        return jax.jit(jax.vmap(fit))(images)

    auto = run("nnls")
    assert auto.shape == (128, 2) and np.all(np.isfinite(auto))
    np.testing.assert_array_equal(auto, run("fast_nnls"))


def test_cuda_failure_is_local_and_scaling_is_relative(cuda):
    A = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    b = jnp.array([1.0, 2.0], dtype=jnp.float32)
    x, residual = solve_linear_system(A * 1e-7, b * 1e-7, "fast_nnls")
    np.testing.assert_allclose(x, [1.0, 0.0], atol=1e-6)
    assert residual is not None
    assert float(residual) == pytest.approx(2e-7)
    z = jax.jit(jax.vmap(fast, in_axes=(0, None)))(jnp.stack([A, A * jnp.nan]), b)
    assert np.isfinite(z[0]).all() and not np.isfinite(z[1]).any()


def test_cuda_reverse_mode_free_face(cuda):
    A = jnp.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.2, 0.4, 0.1]],
        dtype=jnp.float32,
    )
    b = jnp.array([1.0, -0.4, 0.5, 0.1], dtype=jnp.float32)

    def reference(a, y):
        free = a[:, ::2]
        h = free.T @ free
        return jnp.linalg.solve(h + 1.5e-7 * jnp.diag(jnp.diag(h)), free.T @ y).sum()

    actual = jax.jit(jax.grad(lambda a, y: fast(a, y).sum(), (0, 1)))(A, b)
    expected = jax.grad(reference, (0, 1))(A, b)
    for v, w in zip(actual, expected, strict=True):
        np.testing.assert_allclose(v, w, rtol=2e-5, atol=2e-6)


@pytest.mark.integration
def test_mge_likelihood_mass_gradient_and_image_psf(cuda):
    theta = ParamU("theta_E", 0.5)
    theta.to_dynamic()
    mass = SIE(theta_E=theta, e1=0.12, e2=0.02, center_x=0.0, center_y=0.0)

    def gaussian(width, cx):
        return GaussianEllipse(
            flux=1.0, sigma=width, e1=0.05, e2=0.02, center_x=cx, center_y=0.02
        )

    physical = PhysicalModel(
        lens_mass=[mass],
        source_light=[gaussian(0.13, 0.08)],
        lens_light=[gaussian(0.3, 0.0), gaussian(0.6, 0.01)],
    )
    y, x = np.indices((20, 20)) - 9.5
    image = np.exp(-(((np.hypot(x, y) - 5.0) / 2.0) ** 2)) + np.exp(
        -0.09 * (x * x + y * y)
    )
    model = ImageProbModel(
        image.astype("f"),
        np.ones_like(image, dtype="f"),
        np.array([[0, 0.1, 0], [0.1, 0.55, 0.05], [0, 0.2, 0]], "f"),
        0.1,
        2,
        physical,
        use_linear=True,
    )
    q = jnp.array([[0.46], [0.48]], dtype=jnp.float32)
    evaluate = jax.jit(jax.vmap(jax.value_and_grad(model)))
    values, grads = evaluate(q)
    assert np.isfinite(values).all() and np.all(np.abs(grads) > 1.0)
    h = 0.0005
    fd = (evaluate(q + h)[0] - evaluate(q - h)[0]) / (2 * h)
    np.testing.assert_allclose(grads[:, 0], fd, rtol=0.01, atol=0.05)
