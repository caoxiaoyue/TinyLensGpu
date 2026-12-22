import jax
import numpy as np
import pytest
from scipy.signal import convolve2d  # type: ignore[import-untyped]
from TinyLensGpu.ForwardSimulation.LensImage._gaussian_basis import prepare


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')
@pytest.mark.parametrize('sub,k', [(1,1), (2,3), (3,7), (4,5), (4,21)])
def test_split_columns(sub,k):
    before = jax.config.x64_enabled
    size = 37
    axis = np.linspace(-1, 1, size*sub, dtype='f')
    x,y = np.meshgrid(axis,axis)
    kernel = np.random.default_rng(111).normal(size=(k,k)).astype('f')
    ids = np.arange(0,size*size,2)
    if k == 21:
        line = np.exp(-np.arange(-10.,11.)**2/4)
        kernel = np.outer(line,line).astype('f')
        ids = np.arange(size*size).reshape(size,size)[10:-10,10:-10].ravel()
    kernel /= kernel.sum()
    geom = np.array([[.1,.05,0,0], [.1000001,.05,0,0], [-.2,.1,.83,-.92]],'f')
    groups = [0,1,2,0,2,2]
    widths = np.array([.1,.1,.3,.06,.5,.05],'f')
    render = prepare(x,y,kernel,ids,sub,groups)
    hi,lo = jax.device_get(jax.jit(render)(geom,widths))
    for j,g in enumerate(groups):
        e,f,cx,cy = geom[g].astype(float)
        angle = .5*np.arctan2(f,e)
        q = (1-np.hypot(e,f))/(1+np.hypot(e,f))
        u,v = x.astype(float)-cx,y.astype(float)-cy
        a,b = np.cos(angle),np.sin(angle)
        r2 = q*(a*u+b*v)**2 + (a*v-b*u)**2/q
        s2 = 2*float(widths[j])**2
        pixels = (np.exp(-r2/s2)/(np.pi*s2)).reshape(size,sub,size,sub).mean((1,3))
        target = convolve2d(pixels,kernel,mode='same').ravel()[ids]
        error = np.linalg.norm(hi[:,j].astype(float)+lo[:,j]-target)
        assert error < 1e-12*np.linalg.norm(target)
    assert jax.config.x64_enabled == before
