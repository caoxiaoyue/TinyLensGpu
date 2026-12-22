"""Matched posterior full-likelihood gate. Run alone on the GPU, not during pytest."""
import argparse
import os
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from epl_mock import EX, build, jax, fits, u, FastNNLSOptions
from injection import mock


def models(case):
    if case == 'matched':
        simulation = mock()
        image, lens = simulation['image'], simulation['lens']
    else:
        folder = Path(os.environ.get('JOINT_DATA',EX/'data'))
        image = u.read_data(folder)[0]
        lens = np.asarray(fits.getdata(folder/'lens_light_ideal.fits'),dtype='f')
    pure = build(m=0,image=image-lens)
    standard = build(image=image,options=FastNNLSOptions('cuda',algorithm='standard'))
    joint = build(image=image)
    assert joint._joint_requested and all(m._ordered_projection is not None for m in (pure,standard,joint))
    assert pure.names == joint.names[:9] and standard.names == joint.names
    return (pure,standard,joint)


def measure(models,theta,batch,rounds):
    rng = np.random.default_rng(4294 + batch)
    pure,standard,joint = models
    def compile_one(fn):
        return jax.jit(fn if batch==1 else jax.vmap(fn))
    runs = [compile_one(fn) for fn in models]
    diagnostics = compile_one(joint.sampling_terms)
    workload = []
    for t in np.split(theta,len(theta)//batch):
        full = jax.device_put(t[0] if batch==1 else t)
        workload.append((full[...,:9],full,full))
    jax.block_until_ready(workload)
    for fn,x in zip(runs,workload[0]):
        for _ in range(4):
            jax.block_until_ready(fn(x))
    elapsed = np.empty((len(workload),rounds,3))
    results = []
    for i in rng.permutation(len(workload)):
        for r in range(rounds):
            scores = [None]*3
            for j in rng.permutation(3):
                fn,x = runs[j],workload[i][j]
                start = perf_counter_ns()
                out = jax.block_until_ready(fn(x))
                elapsed[i,r,j] = (perf_counter_ns()-start)*1e-6/batch
                scores[j] = out
            results.append(scores)
    scores = np.asarray(jax.device_get(results)).reshape(-1,3,batch)
    valid = (np.isfinite(scores) & (scores > -1e9)).sum(axis=(0,2))
    retries = np.asarray(jax.device_get([diagnostics(row[2]).retry for row in workload])).ravel()
    medians = np.median(elapsed,axis=1)
    print('batch',batch,'N',len(theta),'rounds',rounds,'retry',np.bincount(retries,minlength=4).tolist())
    for i,label in enumerate(['source','standard','block_schur']):
        col = medians[:,i]
        print(label,'valid',valid[i],'/',len(theta)*rounds,'mean_ms',round(col.mean(),5),
              'P95_ms',round(np.percentile(col,95),5),'max_ms',round(col.max(),5),
              'proposals/s',round(1000/col.mean(),2))
    assert valid[0] == valid[2] == len(theta)*rounds
    ratio = medians[:,2].mean()/medians[:,0].mean()
    print('ratio',float(ratio),flush=True)
    return ratio


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['sersic','matched'],default='matched')
    parser.add_argument('--rounds',type=int,default=5)
    args = parser.parse_args()
    print(jax.devices(),jax.__version__,args,flush=True)
    theta = np.loadtxt(Path(__file__).with_name(args.case+'.csv'),delimiter=',',dtype='f')
    problem = models(args.case)
    ratios = [measure(problem,theta,b,args.rounds) for b in [1,4,8,16]]
    assert max(ratios)<=1.5, ratios
