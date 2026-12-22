"""Check implicit derivatives against cold FP64 differences on a fixed local ray branch."""
import numpy as np
from epl_mock import Joint, build, jax, jnp, ck
from nine import ref


class Local(Joint):
    @ck.forward
    def columns(self):
        bbox = self._inversion_source_bbox()
        a, low, stencil = self._joint_design(bbox)
        reg, _ = self._base_regularization_terms(bbox, source_stencil=stencil)
        return a,low,reg,jnp.exp(getattr(self.source_model,'log_lambda_reg').value)


def main():
    model = build(cls=Local)
    data, noise = map(np.asarray,(model.data_1d,model.noise_1d))
    def fit(theta):
        result = model.evaluate(theta)
        return result.log_evidence, result.source_pixels, result.lens_amplitudes

    @jax.jit
    def diff(theta, direction):
        values, dots = jax.jvp(fit, (theta,), (direction,))
        _, pull = jax.vjp(fit, theta)
        cot = jax.tree.map(lambda x: jnp.cos(jnp.arange(x.size,dtype=x.dtype)).reshape(x.shape), values)
        return values, dots, pull(cot)[0] @ direction, sum(jnp.vdot(v,w) for v,w in zip(cot,dots))

    columns = jax.jit(lambda t,v: jax.jvp(model.columns,(t,),(v,)))
    for kind in ['mass','prior','light','near','equal']:
        t = model.point(delta={'near':.002,'equal':0}.get(kind,.08))
        v = np.zeros_like(t)
        if kind=='mass':
            v[0]=.001
        elif kind=='prior':
            v[8]=.1
        else:
            v[9],v[11]=.01,-.01
        values, dots, rev, fwd = jax.device_get(diff(t,v))
        print(kind,'adjoints',rev,fwd,flush=True)
        np.testing.assert_allclose(rev,fwd,rtol=.003,atol=.005)
        assert np.any(values[1]==0)
        if kind=='equal':
            assert abs(dots[0]) < 1e-6 and np.linalg.norm(dots[1]) < 1e-6
            left_flux, right_flux = np.split(values[2],2)
            left_dot, right_dot = np.split(dots[2],2)
            np.testing.assert_allclose(left_flux, right_flux)
            np.testing.assert_allclose(left_dot, -right_dot)
            continue
        base,delta = jax.device_get(columns(t,v))
        a,lo,r,lam = [np.asarray(z,float) for z in base]
        a[:,len(r):] += lo
        da,_,dr,dlam = [np.asarray(z,float) for z in delta]
        def cold(step):
            design, reg, strength = a+step*da,r+step*dr,lam+step*dlam
            h,b,M,y=ref.normal(design,reg,strength,data,noise)
            x=ref.chol_nnls(h,b)
            half=ref.augmented_light_logdet(h,M,len(r))
            return ref.score(h,M,y,reg,strength,x,noise,half_h=half), x
        step=1e-4
        left,x0=cold(-step)
        right,x1=cold(step)
        ds=(right-left)/(2*step)
        dx=(x1-x0)/(2*step)
        assert np.array_equal(x0>0,x1>0), 'difference crossed an active face'
        src=np.linalg.norm(dx[:len(r)]-dots[1])/np.linalg.norm(dx[:len(r)])
        lens=a[:,len(r):]
        image=np.linalg.norm(lens@(dx[len(r):]-dots[2]))/np.linalg.norm(lens@dx[len(r):])
        print('score',float(dots[0]),ds,'source/light image relative',src,image,flush=True)
        np.testing.assert_allclose(dots[0],ds,rtol=.003,atol=.002)
        assert src < .01 and image < .01


if __name__=='__main__':
    main()
