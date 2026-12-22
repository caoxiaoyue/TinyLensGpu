"""Isolate the fixed-order projection from changes in NNLS algorithm."""
from time import perf_counter
import numpy as np
from epl_mock import build, Joint, ck, jax, jnp, FastNNLSOptions


class Projection(Joint):
    @ck.forward
    def grid_at(self):
        return getattr(self._inversion_source_bbox(), 'grid')


def measure(count, fixed):
    options = FastNNLSOptions('cuda', algorithm='standard')
    model = build(m=count, cls=Projection, options=options, smin=.15)
    t = jnp.asarray(model.point())
    if fixed:
        model = build(m=count, cls=Projection, options=options, smin=.15,
                      fixed_source_grid=model.grid_at(t))
    assert model._ordered_projection is not None
    rng = np.random.default_rng(901)
    direction = jnp.asarray(rng.normal(size=t.shape), dtype=t.dtype)
    calls, results = {}, {}
    for path in ['ordered','original']:
        if path == 'original':
            object.__setattr__(model,'_ordered_projection',None)
        for stage, fn in [('projection', lambda x: model.matrices(x)[0][:,:900]),
                          ('likelihood', lambda x: model(x))]:
            run = jax.jit(fn)
            calls[path,stage] = run
            value = jax.device_get(run(t))
            assert np.isfinite(value).all() and (stage != 'likelihood' or value > -1e9)
            if path == 'ordered':
                np.testing.assert_array_equal(value, jax.device_get(run(t)))
            _, diff = jax.jit(lambda x: jax.jvp(fn,(x,),(direction,)))(t)
            results[path,stage] = value,np.asarray(diff)
    times = {key: [] for key in calls}
    for i in range(35):
        for index in rng.permutation(len(calls)):
            key = list(calls)[index]
            start = perf_counter()
            jax.block_until_ready(calls[key](t))
            if i >= 4:
                times[key].append(1000*(perf_counter()-start))
    for stage in ['projection','likelihood']:
        errors = [float(np.linalg.norm(x-y)/np.linalg.norm(x)) for x,y in zip(
            results['ordered',stage], results['original',stage])]
        print('columns',2*count,'fixed',fixed,stage,'relative value/JVP',errors,
              'ms original/ordered',*[round(float(np.median(times[key,stage])),4)
                                     for key in ('original','ordered')],flush=True)
        assert errors[0] < 2e-5 and errors[1] < 1e-3


if __name__ == '__main__':
    for fixed in [False,True]:
        for count in [0,2]:
            measure(count,fixed)
