"""Additional public-model shape checks, separate from the fixed stress population."""
import numpy as np
from epl_mock import build, jax


def main():
    for side, count in [(20,1),(30,10),(40,20),(50,40),(60,64)]:
        model = build(n=side, m=max(1,count//2), single_group=count==1)
        evaluate = jax.jit(model.evaluate_with_evidence_terms)
        for kind in ['truth','weak']:
            r,terms = jax.device_get(evaluate(model.point(kind)))
            info = r.solver_info
            print(side,count,kind,'zeros',np.sum(r.source_pixels==0),'retry',info.retry,
                  'kkt',info.kkt,'gap',info.gap,flush=True)
            assert len(r.source_pixels)==side**2 and len(r.lens_amplitudes)==count
            assert terms.evidence_valid and info.converged and np.isfinite(r.log_evidence)
            assert np.min(r.source_pixels)>=0 and np.min(r.lens_amplitudes)>=0
            assert info.kkt<=2e-6 and 0<=info.gap<=2e-4
        jax.clear_caches()


if __name__ == '__main__':
    main()
