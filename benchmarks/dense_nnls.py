"""Synchronized forward and first-derivative timings on synthetic SPD systems.

Run `python benchmarks/dense_nnls.py --backend cuda` on an idle GPU.
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from TinyLensGpu.utils.fast_nnls import FastNNLSOptions, solve


def measure(n, batch, options):
    rng = np.random.default_rng(n)
    a = rng.standard_normal((batch, n, n), dtype=np.float32) / np.sqrt(np.float32(n))
    h = jnp.asarray(a @ a.transpose(0, 2, 1) + np.eye(n, dtype="f4") * 0.1)
    b = jnp.asarray(rng.standard_normal((batch, n), dtype=np.float32))

    def forward(matrix, rhs):
        x, chol, info = solve(matrix, rhs, options)
        half_logdet = jnp.log(jnp.diag(chol)).sum()
        return x, half_logdet, info.converged

    def projection(matrix, rhs):
        return solve(matrix, rhs, options)[0].sum()

    for name, fn in [
        ("forward", forward),
        ("solution_vjp", jax.value_and_grad(projection, (0, 1))),
    ]:
        run = jax.jit(jax.vmap(fn))
        warm = jax.device_get(run(h, b))
        if not all(np.all(np.isfinite(x)) for x in jax.tree.leaves(warm)):
            raise RuntimeError("Nonfinite output")
        if name == "forward" and not warm[-1].all():
            raise RuntimeError("Non-converged solve")
        times = []
        for _ in range(15):
            start = time.perf_counter()
            jax.block_until_ready(run(h, b))
            times.append((time.perf_counter() - start) * 1e3 / batch)
        print(f"n={n} batch={batch} {name}: {np.median(times):.4f} ms/system")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "cuda", "jax"), default="auto")
    parser.add_argument("--size", type=int, nargs="+", default=[900, 2500])
    args = parser.parse_args()
    print(jax.devices())
    for size in args.size:
        for batch_size in (1, 4):
            measure(size, batch_size, FastNNLSOptions(args.backend))
