"""Partial and full panel signed elimination checks."""
import jax
import numpy as np
import pytest
import jax.numpy as jnp
from TinyLensGpu.utils.fast_nnls.joint import bridge, core, signed, solve


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')
def test_signed_add_drop_and_capacity_fallback():
    if not bridge.can_predict():
        pytest.skip('requires opt-in shared memory')
    n = 67
    design = jnp.eye(n + 2).at[-1, :n].set(.01)
    y = jnp.where(jnp.arange(n+2) % 2 == 0, 1., -1.)
    system = core.assemble(design, jnp.eye(n), 1., y, jnp.ones_like(y))
    red = core.reduced(system, 1)
    state = core.initial_state(system, red)
    # Wrong on six positive and six negative coordinates, in opposite directions.
    seed = state._replace(mask=state.mask ^ (jnp.arange(n) < 12))
    full = signed.anchored(seed, system, red, 64, k=32)
    assert core.audit(system, red, full).success
    short = signed.anchored(seed, system, red, 64, k=1)
    np.testing.assert_array_equal(short.mask, seed.mask)
    direct = solve.solve(system, cap=n)
    assert direct.success
    np.testing.assert_allclose(full.s, direct.x[:n], atol=1e-6)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA only")
def test_signed_panels():
    rng = np.random.default_rng(42531)
    for n in [17, 32, 47, 64, 96, 128, 160, 224, 333, 480]:
        hs = []
        for p in [0, 1, n // 3, n // 2, n - 1, n]:
            a = rng.normal(size=(n, n)) / np.sqrt(n)
            h = a @ a.T + 0.15 * np.eye(n)
            h[:p, :p] *= -1
            ix = rng.permutation(n)
            hs.append(h[np.ix_(ix, ix)].astype("f"))
        hs = np.array(hs)
        out, d = jax.device_get(
            jax.jit(jax.vmap(lambda h: bridge.inverse(h, 2, 3)))(hs)
        )
        ref = np.linalg.inv(hs.astype(float))
        rel = np.linalg.norm(out - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
        err = np.max(
            abs(
                np.log(abs(d.astype(float))).sum(axis=1)
                - 0.5 * np.linalg.slogdet(hs.astype(float))[1]
            )
        )
        print(n, rel.max(), err, flush=True)
        assert rel.max() < 2.0e-5 and err < 0.0005
        assert np.array_equal(np.sign(d), np.sign(np.diagonal(hs, axis1=1, axis2=2)))
