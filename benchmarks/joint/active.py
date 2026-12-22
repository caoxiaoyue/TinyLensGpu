"""Paired solver-only ablation on the same device-resident systems."""
from time import perf_counter
import numpy as np
from epl_mock import build, jax
from nine import ref
from TinyLensGpu.utils.fast_nnls.joint import solve, bridge, adaptive
from TinyLensGpu.utils.fast_nnls import gpu
from unittest.mock import patch
from functools import partial


def main():
    model = build()
    data, noise = model.data_1d, model.noise_1d
    render = jax.jit(lambda t: model.matrices(t))
    engines: dict = dict(wide=jax.jit(lambda s: solve.solve(s, cap=len(s.f), source_only=True)),
                   adaptive=jax.jit(partial(solve.solve, source_only=True)))
    rng = np.random.default_rng(703)
    points = [model.point(log_lambda_reg=np.log(s), center_x=o)
              for s, o in [(100, 0), (1, 0), (.01, 0), (.001, 0), (.001, .3)]]
    for index, point in enumerate([*points, *model.nine()]):
        design, reg, lam, _ = render(point)
        system = solve.assemble(design, reg, lam, data, noise, model.eps_reg)
        reg = np.asarray(reg, dtype=float)
        lam = float(lam)
        h, b, a, y = ref.normal(np.asarray(design), reg, lam, np.asarray(data),
                                np.asarray(noise), eps=model.eps_reg)
        x = ref.chol_nnls(h, b)
        ld = ref.halfdet(h[:len(reg), :len(reg)])
        # The joint gap includes the lens penalty. Only the residual and source
        # penalty enter the score; prior and noise normalizations cancel.
        reference_energy = ref.energy(a, y, reg, lam, x, eps=0.0)
        print('case', index, 'zeros', np.sum(x[:len(reg)] == 0))
        if not index:
            inverse = bridge.inverse
            def immediate(matrix, depth=3, method=2):
                return inverse(matrix, depth, method)
            with patch.object(bridge, 'inverse', immediate), patch.object(
                adaptive, '_predict', partial(gpu.evolve, predictor=True)
            ):
                engines['previous'] = jax.jit(partial(solve.solve, source_only=True)).lower(system).compile()
            jax.clear_caches()
        baseline = jax.device_get(engines['previous'](system))
        for key, fn in engines.items():
            result = jax.device_get(fn(system))
            assert result.success and np.min(result.x) >= 0
            if key == 'adaptive':
                np.testing.assert_array_equal(result.x, baseline.x)
                assert result.halfdet == baseline.halfdet
            err = ref.errors(h, b, a, result.x, x, len(reg))
            err['halfdet'] = abs(ld-result.halfdet)
            energy = ref.energy(a, y, reg, lam, result.x.astype(float), eps=0.0)
            err['score'] = abs((reference_energy + ld) - (energy + result.halfdet))
            for name in ('gap', 'source', 'arc', 'lens', 'total', 'halfdet', 'score', 'kkt'):
                assert abs(err[name]) <= ref.LIMITS[name], (name, err[name])
            print(key, 'steps', result.steps, 'kkt', err['kkt'], 'energy', err['gap'])
        times = {key: [] for key in engines}
        for i in range(35):
            for key in rng.permutation(list(engines)):
                start = perf_counter()
                jax.block_until_ready(engines[key](system))
                if i >= 4:
                    times[key].append(1e3*(perf_counter()-start))
        print('median ms', {key: round(float(np.median(t)), 4) for key, t in times.items()})


if __name__ == '__main__':
    main()
