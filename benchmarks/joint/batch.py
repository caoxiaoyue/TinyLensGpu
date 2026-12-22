"""Batched public reconstruction/likelihood parity and failure isolation."""
import numpy as np
from epl_mock import build, jax, ck, Joint


class BatchModel(Joint):
    @ck.forward
    def components(self):
        r = self.evaluate()
        arc, light, _ = self.reconstruct_component_images(r.source_pixels, r.lens_amplitudes)
        return r, arc, light


def main():
    m = build(cls=BatchModel)
    points = np.vstack([m.nine(),m.point('weak',center_x=.3),m.point(log_lambda_reg=np.nan)])
    single = jax.jit(m.components)
    batch = jax.jit(jax.vmap(m.components))
    scores = jax.jit(jax.vmap(m))
    truth = [jax.device_get(single(t)) for t in points]
    rng = np.random.default_rng(317)
    for size in [1,4,8,16]:
        order = np.resize(rng.permutation(len(points)),(len(points)+size-1)//size*size)
        worst = np.zeros(3)
        for ids in order.reshape(-1,size):
            result, arc, light = jax.device_get(batch(points[ids]))
            values = np.asarray(scores(points[ids]))
            info = result.solver_info
            np.testing.assert_array_equal(info.converged,ids != len(points)-1)
            np.testing.assert_array_equal(np.isfinite(values),info.converged)
            for j,i in enumerate(ids):
                if not info.converged[j]:
                    assert np.isneginf(values[j]) and np.isneginf(result.log_evidence[j])
                    continue
                assert info.kkt[j] <= 2e-6 and 0 <= info.gap[j] <= 2e-4
                r,a,l = truth[i]
                diff = max(abs(float(v)-float(r.log_evidence)) for v in [values[j],result.log_evidence[j]])
                src = np.linalg.norm(result.source_pixels[j]-r.source_pixels)/np.linalg.norm(r.source_pixels)
                rms = max(np.mean(((x-y)[m.unmask]/np.asarray(m.noise_1d))**2)**.5
                          for x,y in [(arc[j],a),(light[j],l),(result.model_image[j],r.model_image)])
                worst = np.maximum(worst, np.array([diff,float(src),float(rms)]))
        print(size,'max score, source relative, component rms',worst,flush=True)
        assert np.all(worst <= [.004,3e-4,4e-4])


if __name__ == '__main__':
    main()
