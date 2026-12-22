"""Independent CPU references. No JAX, GPU, or assumptions about the candidate solver."""

import numpy as np
from scipy import linalg as la  # type: ignore[import-untyped]
from scipy.optimize import nnls  # type: ignore[import-untyped]

# Locked before GPU qualification. Image errors are whitened RMS.
LIMITS = dict(kkt=2e-6, gap=2e-4, source=3e-4, arc=4e-4, lens=4e-4,
              total=4e-4, halfdet=0.003, score=0.004, identifiable_amp=3e-4)


def normal(a, r, lam, data, noise, eps=1.0e-6, **_):
    a = a.astype(float) / noise.astype(float)[:, None]
    y = data.astype(float) / noise.astype(float)
    n = len(r)
    h = a.T @ a
    h[:n, :n] += float(lam) * r.astype(float)
    h[n:, n:] += eps * np.eye(h.shape[0] - n)
    return h, a.T @ y, a, y


def design_certificate(M, y, x):
    """Independent scaled projected-gradient check on the actual LS design."""
    norm = la.norm(M, axis=0)
    residual = (M.T @ (M @ x - y)) / norm
    scale = max(1.0, np.max(abs(M.T @ y / norm)), np.max(abs(x * norm)))
    return float(np.max(abs(np.minimum(residual, x * norm))) / scale)


def polish_cold(M, y, x):
    """Refine only a CPU-derived face, adding or dropping one index at a time.

    The linear system is overdetermined or square with full column rank from
    the prior. A small normal-equation residual is checked again on M.
    Neither the GPU solution nor its passive set is used here.
    """
    x = np.maximum(x.copy(), 0.0)
    free = x > 0
    norms = la.norm(M, axis=0)
    h, b = M.T @ M, M.T @ y
    need_qr = False
    for k in range(4 * len(b) + 16):
        if need_qr:
            trial = np.zeros_like(b)
            trial[free] = np.linalg.lstsq(M[:, free], y, rcond=None)[0]
        else:
            trial = principal(h, b, free)
        neg = free & (trial < 0)
        if np.any(neg):
            active = np.flatnonzero(neg)
            ratios = x[neg] / (x[neg] - trial[neg])
            drop = int(active[np.argmin(ratios)])
            x = np.maximum(x + float(min(ratios)) * (trial - x), 0.0)
            free[drop] = False
            x[drop] = 0.0
            continue
        x = trial
        if design_certificate(M, y, x) <= 5.0e-12:
            return x
        gradient = (M.T @ (M @ x - y)) / norms
        ranking = np.where(free, np.inf, gradient)
        enter = int(np.argmin(ranking))
        if ranking[enter] >= 0:
            if need_qr:
                break
            need_qr = True
            continue
        free[enter] = True
    return x


def checked_nnls(M, y, info=None):
    """Cold SciPy solve. Check it independently even when SciPy reports success.

    Positive diagonal column scaling is an exact change of variables. It is
    used on a failed certificate, followed by an independent BVLS algorithm
    if necessary. A failed reference must never become a gold standard.
    """
    from scipy.optimize import lsq_linear

    n = M.shape[1]
    scale = la.norm(M, axis=0)
    first = None
    raw_x = None
    for method in ["nnls", "scaled_nnls", "polished_cold", "scaled_bvls"]:
        try:
            if method == "nnls":
                x = nnls(M, y, maxiter=20 * n)[0]
                raw_x = x.copy()
            elif method == "polished_cold":
                if raw_x is None:
                    continue
                x = polish_cold(M, y, raw_x)
            elif method == "scaled_nnls":
                x = nnls(M / scale, y, maxiter=20 * n)[0] / scale
            else:
                x = (
                    lsq_linear(
                        M / scale,
                        y,
                        bounds=(0, np.inf),
                        method="bvls",
                        tol=1.0e-14,
                        max_iter=20 * n,
                    ).x
                    / scale
                )
        except RuntimeError:
            continue
        err = design_certificate(M, y, x)
        if first is None:
            first = err
        if err <= 5.0e-12 and np.all(x >= 0.0) and np.isfinite(x).all():
            if info is not None:
                info.update(reference_method=method, raw_kkt=first, final_kkt=err)
            return x
    raise ArithmeticError(
        f"No certified FP64 reference for {M.shape} (initial KKT {first})"
    )


def chol_nnls(h, b, info=None):
    t = la.cholesky(h)
    x = checked_nnls(t, la.solve_triangular(t.T, b, lower=True), info)
    if not certify(h, b, x) <= 5.0e-12:
        raise ArithmeticError("Cold solution failed the original normal-system check")
    return x


def augmented(a, y, r, lam, eps=1.0e-6, info=None):
    n = len(r)
    m = a.shape[1] - n
    penalty = la.block_diag(
        np.sqrt(float(lam)) * la.cholesky(r.astype(float)), np.sqrt(eps) * np.eye(m)
    )
    aa = np.vstack([a, penalty])
    yy = np.r_[y, np.zeros(len(penalty))]
    return (
        checked_nnls(aa, yy, info),
        np.log(np.abs(np.diag(la.qr(aa, mode="r")[0]))).sum(),
    )


def halfdet(h):
    return np.log(la.cholesky(h, check_finite=False).diagonal()).sum()


def principal(h, b, free):
    x = np.zeros_like(b)
    if free.any():
        x[free] = la.solve(
            h[np.ix_(free, free)], b[free], assume_a="pos", check_finite=False
        )
    return x


def certify(h, b, x):
    norms = np.sqrt(h.diagonal())
    g = (h @ x - b) / norms
    p = x * norms
    return float(
        np.max(abs(np.minimum(g, p))) / max(1, np.max(abs(b / norms)), np.max(abs(p)))
    )


def solve(h, b, initial=None, info=None):
    # Principal solves with checked support, falling back to independent Lawson-Hanson.
    if initial is not None:
        free = initial.copy()
        for _ in range(7):
            x = principal(h, b, free)
            g = h @ x - b
            if certify(h, b, np.maximum(x, 0)) < 5.0e-13:
                if info is not None:
                    err = certify(h, b, np.maximum(x, 0.0))
                    info.update(
                        reference_method="principal", raw_kkt=err, final_kkt=err
                    )
                return np.maximum(x, 0)
            free = np.where(free, x > 0, g < 0)
    return chol_nnls(h, b, info)


def energy(a, y, r, lam, x, eps=1.0e-6):
    n = len(r)
    v = a @ x - y
    return 0.5 * (v @ v + float(lam) * x[:n] @ (r @ x[:n]) + eps * (x[n:] @ x[n:]))


def augmented_light_logdet(h, a, n, eps=1.0e-6):
    """Compute 0.5*logdet(H) with QR on the actual augmented light block.

    This avoids the loss of precision in a double-precision normal matrix
    if two MGE groups are nearly identical. Full augmented QR is checked
    separately on the smaller reference subset.
    """
    F, L = a[:, :n], a[:, n:]
    m = L.shape[1]
    Q, R = np.linalg.qr(np.vstack([L, np.sqrt(eps) * np.eye(m)]))
    lower = la.cholesky(h[:n, :n], lower=True)
    X = la.solve_triangular(lower, F.T @ Q[: len(F)], lower=True)
    return (
        np.log(np.abs(R.diagonal())).sum()
        + np.log(lower.diagonal()).sum()
        + halfdet(np.eye(m) - X.T @ X)
    )


def score(h, a, y, r, lam, x, noise, pos=0.0, eps=1.0e-6, half_h=None):
    n = len(r)
    ld = halfdet(h) if half_h is None else half_h
    return (
        -energy(a, y, r.astype(float), lam, x, eps)
        - ld
        + halfdet(r.astype(float))
        + 0.5 * (n * np.log(float(lam)) + (len(x) - n) * np.log(eps))
        - np.log(noise.astype(float)).sum()
        - 0.5 * len(y) * np.log(2 * np.pi)
        + float(pos)
    )


def source_score(h, a, y, r, lam, x, noise, pos=0.0):
    """Score the joint solution conditional on its fitted foreground."""
    n = len(r)
    half = halfdet(h[:n, :n])
    residual_data = y - a[:, n:] @ x[n:]
    return half, score(h[:n, :n], a[:, :n], residual_data, r, lam, x[:n], noise, pos, half_h=half)


def errors(h, b, a, x, ref, n):
    dx = x.astype(float) - ref
    im = a[:, :n] @ dx[:n]
    ll = a[:, n:] @ dx[n:]
    rms = lambda z: float(la.norm(z) / np.sqrt(len(a)))
    rel = lambda z, w: float(la.norm(z) / max(la.norm(w), 1.0e-30))
    return dict(
        gap=float(dx @ (0.5 * h @ dx + (h @ ref - b))),
        source=rel(dx[:n], ref[:n]),
        amp=rel(dx[n:], ref[n:]),
        arc=rms(im),
        lens=rms(ll),
        total=rms(im + ll),
        kkt=certify(h, b, x.astype(float)),
        min_x=float(x.min()),
        ref_kkt=certify(h, b, ref),
    )
