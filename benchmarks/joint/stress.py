"""Recreate the fixed 51,712-proposal population, never using a solver output as input."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from epl_mock import build, jax, jnp

MODES = ('prior','sweep','close','duplicate','weakprior','upper','edge','near')
RUNS = [('s21',30,2048,981147,8), ('heldout4',30,4096,937502,4),
        ('replay50',50,64,34692,2), ('scale50',50,256,328462,2)]


def inputs(m, mode, n, seed):
    if mode == 'duplicate':
        ts = m.draw(n, seed, 'near')
        ts[:,11:13] = ts[:,9:11]
        ts[:,8] = np.linspace(np.log(.001), np.log(1e4), n)
    elif mode in ('weakprior','upper','edge'):
        ts = m.draw(n, seed, 'prior').copy()
        ts[:,8] = np.log(.001 if mode == 'weakprior' else 1e4)
        if mode == 'edge':
            g = np.random.default_rng(seed+15)
            ts[:,9:] = g.choice([-.49999997,.5], size=(n,6))
            ts[:,8] = g.choice(np.log([.001,1.,1e4]), size=n)
    else:
        ts = m.draw(n, seed, mode)
    return ts


def evaluator(model, batch):
    def one(t):
        r, terms = model.evaluate_with_evidence_terms(t)
        info = r.solver_info
        return dict(ok=terms.evidence_valid & info.converged, kkt=info.kkt, gap=info.gap,
                    min_x=jnp.minimum(r.source_pixels.min(), r.lens_amplitudes.min()),
                    zeros=(r.source_pixels==0).sum(), steps=info.steps, retry=info.retry,
                    score=r.log_evidence, correction=info.correction)
    return jax.jit(lambda z: jax.lax.map(one,z,batch_size=batch))


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    total = valid = 0
    print('label regime seed count valid retry[0..3] zeros[min,max] maxKKT maxGap thetaSHA256',flush=True)
    for label,side,n,seed,batch in RUNS:
        m = build(n=side)
        assert m.names[8:13] == ['log_lambda_reg','e1_g1','e2_g1','e1_g2','e2_g2']
        run = evaluator(m,batch)
        chunk = 128 if side==30 else 16
        for index,mode in enumerate(MODES):
            x = inputs(m,mode,n,seed+index)
            rows = [jax.device_get(run(t)) for t in np.split(x,n//chunk)]
            r = jax.tree.map(lambda *v: np.concatenate(v), *rows)
            ok = (r['ok'] & (r['min_x'] >= 0) & (r['kkt']<=2e-6) & (r['gap']>=0)
                  & (r['gap']<=2e-4) & np.isfinite(r['score']) & np.isfinite(r['correction']))
            np.savez_compressed(dest/f'{label}_{mode}.npz',theta=x,**r)
            print(label,mode,seed+index,n,int(ok.sum()),np.bincount(r['retry'],minlength=4).tolist(),
                  [int(r['zeros'].min()),int(r['zeros'].max())],r['kkt'].max(),r['gap'].max(),
                  hashlib.sha256(x.tobytes()).hexdigest(),flush=True)
            total += n
            valid += int(ok.sum())
    print('valid',valid,'total',total)
    assert valid == total == 51712


if __name__=='__main__':
    main(Path(sys.argv[1]))
