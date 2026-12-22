"""Compare a single public dense evaluation with a cold, same-design oracle."""
import numpy as np
from epl_mock import build, FastNNLSOptions, jax, jnp, ck, Joint
from nine import ref


class Capture(Joint):
    @ck.forward
    def capture(self):
        fit = self._evaluate(compute_evidence=True, return_details=True)
        from TinyLensGpu.ObservationModel.LensImage.inversion_result import InversionResult
        assert not isinstance(fit, InversionResult)
        result, details = fit
        arc, lens, _ = self.reconstruct_component_images(result.source_pixels, result.lens_amplitudes)
        low = self._precise_light(details[0])[1] if self._precise_light else None
        return result, details[:3], details[-1][-1], arc, lens, low


def check(model, points, identifiable):
    capture = jax.jit(model.capture)
    score = jax.jit(model)
    data, noise = map(np.asarray, (model.data_1d, model.noise_1d))
    for theta in points:
        t = jnp.asarray(theta)
        r, (design, reg, lam), ld, arc, lens, low = jax.device_get(capture(t))
        if low is not None:
            design = design.astype(float)
            design[:,len(reg):] += low
        info = r.solver_info
        assert info.converged, info
        h, b, a, y = ref.normal(design, reg, lam, data, noise)
        x = ref.chol_nnls(h, b)
        n = len(reg)
        half = ref.augmented_light_logdet(h, a, n)
        target = ref.score(h, a, y, reg, lam, x, noise, half_h=half)
        solution = np.r_[r.source_pixels, r.lens_amplitudes]
        err = ref.errors(h, b, a, solution, x, n)
        err.update(score=abs(float(r.log_evidence)+float(info.correction)-target),
                   halfdet=abs(float(ld)/2-half), identifiable_amp=err['amp'] if identifiable else 0)
        print('retry', info.retry, err, flush=True)
        assert err['min_x'] >= 0
        for key, limit in ref.LIMITS.items():
            assert abs(err[key]) <= limit, (key, err[key], limit)
        for image, expected in [(arc, a[:, :n] @ x[:n]), (lens, a[:, n:] @ x[n:]),
                                (r.model_image, a @ x)]:
            assert np.mean((image[model.unmask]/noise - expected)**2)**0.5 <= ref.LIMITS['total']
        # Separate traces re-render rays; not a same-design comparison.
        _, diagnostics = model.evaluate_with_diagnostics(t, include_components=True)
        assert diagnostics.valid and diagnostics.evidence_valid
        assert np.isfinite(float(score(t)))


if __name__ == '__main__':
    options = FastNNLSOptions(algorithm='block_schur')
    for side in [5, 30]:
        m = build(n=side, m=3, smin=.15, cls=Capture, options=options)
        check(m, [m.point()], True)
    m = build(cls=Capture, options=options)
    check(m, [*m.nine(), m.point(delta=0), m.point(delta=1e-7)], False)
    invalid = jnp.asarray(m.point(log_lambda_reg=np.nan))
    result, diag = m.evaluate_with_diagnostics(invalid)
    assert not diag.valid and diag.invalid_reason and not result.solver_info.converged
    assert np.isneginf(jax.jit(m)(invalid))
