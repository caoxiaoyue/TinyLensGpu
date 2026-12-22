"""Paired solver-only ablation on the same device-resident systems."""
from time import perf_counter
import numpy as np
from epl_mock import build, jax
from nine import ref
from TinyLensGpu.utils.fast_nnls.joint import solve


def main():
    model = build()
    data, noise = model.data_1d, model.noise_1d
    render = jax.jit(lambda t: model.matrices(t))
    engines = dict(wide=jax.jit(lambda s: solve.solve(s, cap=len(s.f))),
                   adaptive=jax.jit(solve.solve))
    rng = np.random.default_rng(703)
    for strength, offset in [(100, 0), (1, 0), (.01, 0), (.001, 0), (.001, .3)]:
        design, reg, lam, _ = render(model.point(log_lambda_reg=np.log(strength), center_x=offset))
        system = solve.assemble(design, reg, lam, data, noise)
        h, b, a, _ = ref.normal(*map(np.asarray, (design, reg, lam, data, noise)))
        x = ref.chol_nnls(h, b)
        ld = ref.augmented_light_logdet(h, a, len(reg))
        print('lambda', strength, 'zeros', np.sum(x[:len(reg)] == 0))
        for key, fn in engines.items():
            result = jax.device_get(fn(system))
            assert result.success and np.min(result.x) >= 0
            err = ref.errors(h, b, a, result.x, x, len(reg))
            err['halfdet'] = abs(ld-result.halfdet)
            err['score'] = abs(ld-result.halfdet-err['gap'])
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
