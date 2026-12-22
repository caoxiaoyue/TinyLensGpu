"""Unit-flux elliptical Gaussian quadrature with split FP32 output."""
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np


@lru_cache(None)
def register():
    from TinyLensGpu.utils.fast_nnls.joint.cuda_build import HERE, load
    return load(HERE / 'render.cc', (HERE / 'render.cu').read_bytes(), ['Render'])


def _prepare_psf(kernel, ids, h, w):
    # Specialize only the interior. Keep the residual, including signed tails.
    if kernel.shape != (21, 21) or np.any((ids // w < 10) | (ids // w >= h-10)
                                          | (ids % w < 10) | (ids % w >= w-10)):
        return kernel
    psf = kernel.astype(float)
    c = psf[10, 10]
    if abs(c) < 1e-12:
        return kernel
    delta = psf - np.outer(psf[:, 10], psf[10, :]) / c
    if np.linalg.norm(delta) > 1e-6 * np.linalg.norm(psf):
        return kernel
    return np.stack([kernel, delta.astype('f')])


def prepare(x, y, kernel, ids, nsub, group):
    """Build a renderer over fixed observing geometry, without inspecting proposals."""
    x, y, kernel = map(np.asarray, (x, y, kernel))
    if any(t.dtype != np.float32 for t in (x, y, kernel)):
        raise TypeError('Gaussian CUDA rendering requires float32 grids and PSF')
    if not 1 <= nsub <= 256 or x.ndim != 2 or x.shape != y.shape or kernel.ndim != 2:
        raise ValueError('Invalid subgrid or PSF shape')
    h, w = (k // nsub for k in x.shape)
    ids = np.asarray(ids, np.int32)
    group = np.asarray(group, np.int32)
    if (ids.ndim != 1 or not 0 < ids.size <= h*w or np.any((ids < 0) | (ids >= h*w))
            or group.ndim != 1 or not 1 <= group.size <= 64 or np.any(group < 0)
            or np.max(group) >= group.size or not kernel.size):
        raise ValueError('Invalid Gaussian groups, fitted indices or PSF')
    groups, m = int(group.max())+1, len(group)
    xy = np.stack([a.reshape(h,nsub,w,nsub).transpose(0,2,1,3) for a in (x,y)])
    kh, kw = kernel.shape
    psf = _prepare_psf(kernel, ids, h, w)
    planes = groups*nsub**2 + (3 if psf.ndim == 3 else 1)*m
    shapes = (jax.ShapeDtypeStruct((2,m,len(ids)), jnp.float32),
              jax.ShapeDtypeStruct((2,planes,h,w), jnp.float32))

    def render(geometry, sigma):
        if geometry.shape != (groups,4) or sigma.shape != (m,):
            raise ValueError('Expected (e1,e2,cx,cy) per group and one width per column')
        if geometry.dtype != jnp.float32 or sigma.dtype != jnp.float32:
            raise TypeError('Gaussian parameters must be float32')
        register()
        theta = jnp.concatenate([geometry.ravel(), sigma])
        out, _ = jax.ffi.ffi_call('mj_Render', shapes, vmap_method='expand_dims')(
            theta, xy, group, psf, ids, width=np.int32(w), groups=np.int32(groups),
            samples=np.int32(nsub**2), kh=np.int32(kh), kw=np.int32(kw))
        return out[0].T, out[1].T
    return render


@jax.custom_jvp
def with_tangent(value, analytic):
    return value


@with_tangent.defjvp
def _render_jvp(primals, tangents):
    return primals[0], tangents[1]


def for_simulator(sim):
    """Bind geometry by parameter identity, never by sample position."""
    from TinyLensGpu.PhysicalModel import GaussianEllipse
    lights = list(sim.phys_model.lens_light)
    columns = [i for i, light in enumerate(lights) if type(light) is GaussianEllipse]
    if not columns or len(columns) > 64:
        return None
    groups = {}
    rows = []
    mapping = []
    for index in columns:
        light = lights[index]
        params = (light.e1, light.e2, light.center_x, light.center_y)
        key = tuple(map(id, params))
        if key not in groups:
            groups[key] = len(rows)
            rows.append(params)
        mapping.append(groups[key])
    grid = sim.sim_config
    x, y = ((grid.xgrid_sub, grid.ygrid_sub) if sim.nsub > 1 else (grid.xgrid, grid.ygrid))
    if any(np.asarray(a).dtype != np.float32 for a in (x, y, sim.psf_kernel)) or sim.nsub > 256:
        return None
    render = prepare(x, y, sim.psf_kernel, sim.flat_indices, sim.nsub, mapping)

    def replace(design):
        geom = jnp.stack([jnp.stack([p.value for p in row]) for row in rows])
        sigma = jnp.stack([lights[i].sigma.value for i in columns])
        n = sim.n_source_pixels
        original = design[:, n:]
        def standard(g, s):
            light = jax.lax.stop_gradient(original[:, jnp.asarray(columns)])
            return light, jnp.zeros_like(light)
        hi, lo = jax.lax.platform_dependent(jax.lax.stop_gradient(geom),
                                            jax.lax.stop_gradient(sigma),
                                            cuda=render, default=standard)
        if len(columns) != len(lights):
            idx = jnp.asarray(columns)
            hi = original.at[:, idx].set(hi)
            lo = jnp.zeros_like(original).at[:, idx].set(lo)
        return jnp.concatenate([design[:, :n], with_tangent(hi, original)], axis=1), lo
    return replace
