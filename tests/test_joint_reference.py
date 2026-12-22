import numpy as np
from . import joint_reference as ref


def test_active_source_duplicate_light_full_determinant():
    design = np.array([[1, 0, 0], [0, 1, 1]], dtype='f')
    reg = np.array([[2.0]])
    data = np.array([-1., 6.])
    noise = np.ones(2)
    h, b, a, y = ref.normal(design, reg, 1., data, noise, eps=1.)
    x, ld = ref.augmented(a, y, reg, 1., eps=1.)
    np.testing.assert_allclose(x, [0, 2, 2])
    np.testing.assert_allclose(ref.chol_nnls(h, b), x)
    np.testing.assert_allclose(ld, np.log(3))
    np.testing.assert_allclose(ref.augmented_light_logdet(h, a, 1, eps=1.), ld)
    np.testing.assert_allclose(ref.score(h, a, y, reg, 1., x, noise, eps=1.),
                               -6.5 - ld + .5*np.log(2) - np.log(2*np.pi))
