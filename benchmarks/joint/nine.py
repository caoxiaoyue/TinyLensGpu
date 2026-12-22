"""Regenerate nine standard NNLS failures and cold CPU reference images."""
from pathlib import Path
from importlib import import_module
import numpy as np
from epl_mock import build, jax, FastNNLSOptions

ref = import_module('joint_reference')


def main(output):
    output.mkdir(exist_ok=True, parents=True)
    backend = 'cuda' if jax.default_backend() == 'gpu' else 'jax'
    model = build(options=FastNNLSOptions(backend, algorithm='standard'))
    render = jax.jit(lambda p: model.matrices(p))
    standard = jax.jit(lambda p: model(p))
    data, noise = map(np.asarray, (model.data_1d, model.noise_1d))
    print(backend, model.names)
    print('case standard min_light_eigenvalue objective kkt gap logdet score')
    for i, theta in enumerate(model.nine()):
        design, reg, lam, pos = map(np.asarray, render(theta))
        h, b, a, y = ref.normal(design, reg, lam, data, noise)
        x = ref.chol_nnls(h, b)
        n = len(reg)
        ld = ref.augmented_light_logdet(h, a, n)
        score = ref.score(h, a, y, reg, lam, x, noise, pos, half_h=ld)
        grad = h @ x - b
        mu = np.where(x == 0, np.maximum(grad, 0), 0)
        gap = x @ mu + 0.5 * (grad-mu) @ np.linalg.solve(h, grad-mu)
        light = design[:, n:] / noise[:, None]
        c = light.T @ light + np.eye(light.shape[1], dtype='f') * 1e-6
        eigen = np.linalg.eigvalsh(c.astype(float))[0]
        energy = ref.energy(a, y, reg.astype(float), lam, x)
        kkt = ref.certify(h, b, x)
        value = float(standard(theta))
        print(i, value, eigen, energy, kkt, gap, 2*ld, score, flush=True)
        arc = design[:, :n] @ x[:n]
        lens = design[:, n:] @ x[n:]
        np.savez(output / f'{i}.npz', theta=theta, x=x, arc=arc, lens=lens,
                 total=arc+lens, energy=energy, kkt=kkt, gap=gap, logdet=2*ld,
                 score=score, standard=value)


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
