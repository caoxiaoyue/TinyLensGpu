"""Small public-model controls, without example imports."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from TinyLensGpu.ObservationModel import FastNNLSOptions, PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, SersicEllipse
from . import joint_reference as ref
from .test_pixelized_inversion import _static_sie, _regularized_source, _unit_lens_light


def make_model(kind, *, algorithm='block_schur', backend='auto', dynamic=False, **options):
    lights = []
    if kind != 'sersic':
        lights.append(_unit_lens_light(sigma_dynamic=dynamic))
    if kind != 'gaussian':
        s = SersicEllipse(R_sersic=.3, n_sersic=1., Ie=1., e1=.1, e2=-.05,
                          center_x=.1, center_y=.03)
        for p in (s.R_sersic,s.n_sersic,s.Ie,s.e1,s.e2,s.center_x,s.center_y):
            p.to_static()
        lights.append(s)
    physical = PhysicalModel(lens_mass=[_static_sie()], lens_light=lights,
                             source_light=[_regularized_source('first-order')])
    return PixelizedImageProbModel(
        jnp.full((10,10), .05, jnp.float32), jnp.full((10,10), .1, jnp.float32),
        jnp.ones((3,3),jnp.float32)/9, .08, physical, nsub=2,
        fixed_source_bbox=(-1.,1.,-1.,1.), solver_type='nnls',
        fast_nnls_options=FastNNLSOptions(backend, algorithm=algorithm), **options)


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA only')
@pytest.mark.parametrize('kind',['gaussian','sersic','mixed'])
@pytest.mark.parametrize('mode', ['source_only', 'joint'])
def test_joint_components(kind, mode):
    model = make_model(kind, evidence_mode=mode)
    r,d = model.evaluate_with_diagnostics(include_components=True)
    assert d.valid and d.evidence_valid
    design, low, stencil = model._joint_design(model._inversion_source_bbox())
    reg,_ = model._base_regularization_terms(model._inversion_source_bbox(),source_stencil=stencil)
    a,reg,data,noise = map(np.asarray,(design,reg,model.data_1d,model.noise_1d))
    n = len(reg)
    a = a.astype(float)
    if low is not None:
        a[:,n:] += np.asarray(low)
    h,b,weighted,y = ref.normal(a,reg,d.lambda_reg,data,noise,eps=model.eps_reg)
    x = ref.chol_nnls(h,b)
    if mode == 'source_only':
        half, score = ref.source_score(h, weighted, y, reg, d.lambda_reg, x, noise)
    else:
        half = ref.halfdet(h)
        score = ref.score(h, weighted, y, reg, d.lambda_reg, x, noise, eps=model.eps_reg)
    value = model()
    assert value is not None and abs(float(value)-score) < ref.LIMITS['score']
    assert d.scaled_curvature_logdet is not None and r.lens_amplitudes is not None
    assert d.source_image is not None and d.lens_light_image is not None
    assert abs(d.scaled_curvature_logdet/2-half) < ref.LIMITS['halfdet']
    np.testing.assert_allclose(r.lens_amplitudes,x[n:],rtol=3e-4,atol=1e-6)
    np.testing.assert_allclose(d.source_image.ravel(),a[:,:n]@x[:n],atol=4e-5)
    np.testing.assert_allclose(d.lens_light_image.ravel(),a[:,n:]@x[n:],atol=4e-5)
