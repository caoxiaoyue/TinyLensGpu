"""Galerkin Geometric Multigrid (GMG) preconditioner for 2D pixelized sources.

Provides a strictly SPD, matrix-free geometric multigrid V-cycle preconditioner
for ``D + lambda * R`` on a square ``(n, n)`` source grid, where ``D`` is a
non-negative diagonal data-curvature bound (such as the Cauchy-Schwarz lumped
precision diagonal) and ``R`` is a finite-difference regularization operator
(``zero-order``, ``first-order``, or ``second-order``).

Static prolongation matrices and coarse Galerkin 1D factors are built once in
float64 inside :class:`StaticGMGHierarchy` to avoid float32 roundoff artifacts
on ill-conditioned second-order operators, then cast to the active array dtype
when constructing :class:`GMGPreconditioner` inside JIT/vmap.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from jax import Array


def _make_1d_reg_factor_f64(n: int, reg_type: str) -> np.ndarray:
    """Exact 1D finite-difference square-root factor ``L`` (n, n) in float64."""
    L = np.zeros((n, n), dtype=np.float64)
    if reg_type == "zero-order":
        np.fill_diagonal(L, np.sqrt(0.5))
    elif reg_type == "first-order":
        for i in range(n - 1):
            L[i, i] = -1.0
            L[i, i + 1] = 1.0
        L[n - 1, n - 1] = 1.0
    elif reg_type == "second-order":
        for i in range(n - 2):
            L[i, i] = 1.0
            L[i, i + 1] = -2.0
            L[i, i + 2] = 1.0
        if n >= 2:
            L[n - 2, n - 2] = -1.0
            L[n - 2, n - 1] = 1.0
        L[n - 1, n - 1] = 1.0
    else:
        raise ValueError(f"Unsupported regularization type: {reg_type!r}")
    return L


def _make_prolongation_1d_f64(n_fine: int, n_coarse: int, order: int) -> np.ndarray:
    """Row-normalized 1D linear (order=1) or Keys cubic (order=3) prolongation."""
    xf = np.arange(n_fine, dtype=np.float64)
    xc = np.linspace(0.0, float(n_fine - 1), n_coarse, dtype=np.float64)
    h = (n_fine - 1) / max(n_coarse - 1, 1)
    u = np.abs(xf[:, None] - xc[None, :]) / h
    if order == 1:
        P = np.maximum(0.0, 1.0 - u)
    else:
        P = np.where(
            u < 1.0,
            1.5 * u**3 - 2.5 * u**2 + 1.0,
            np.where(u < 2.0, -0.5 * u**3 + 2.5 * u**2 - 4.0 * u + 2.0, 0.0),
        )
    row_sums = np.sum(P, axis=1, keepdims=True)
    return P / np.where(np.abs(row_sums) > 1e-12, row_sums, 1.0)


def _geom_mean2(a: Array, b: Array) -> Array:
    return jnp.exp(0.5 * (jnp.log(jnp.maximum(a, 1e-30)) + jnp.log(jnp.maximum(b, 1e-30))))


def _geom_mean3(a: Array, b: Array, c: Array) -> Array:
    return jnp.exp(
        (
            jnp.log(jnp.maximum(a, 1e-30))
            + jnp.log(jnp.maximum(b, 1e-30))
            + jnp.log(jnp.maximum(c, 1e-30))
        )
        / 3.0
    )


def _precompute_reg_weights(scale_2d: Array | None, reg_type: str):
    """Precompute adaptive finite-difference edge weights for a 2D grid."""
    if scale_2d is None:
        return (None, None, None, None, None, None)
    n = scale_2d.shape[0]
    if reg_type == "zero-order":
        return (scale_2d, None, None, None, None, None)
    if reg_type == "first-order":
        if n <= 1:
            return (None, None, None, None, None, None)
        return (
            _geom_mean2(scale_2d[:, :-1], scale_2d[:, 1:]),
            _geom_mean2(scale_2d[:-1, :], scale_2d[1:, :]),
            None,
            None,
            None,
            None,
        )
    # second-order
    w_x2 = _geom_mean3(scale_2d[:, :-2], scale_2d[:, 1:-1], scale_2d[:, 2:]) if n > 2 else None
    w_y2 = _geom_mean3(scale_2d[:-2, :], scale_2d[1:-1, :], scale_2d[2:, :]) if n > 2 else None
    w_xn = _geom_mean2(scale_2d[:, -2], scale_2d[:, -1]) if n > 1 else None
    w_yn = _geom_mean2(scale_2d[-2, :], scale_2d[-1, :]) if n > 1 else None
    return (None, None, w_x2, w_y2, w_xn, w_yn)


def _reg_matvec_2d(
    s2d: Array,
    reg_type: str,
    w_x: Array | None,
    w_y: Array | None,
    w_x2: Array | None,
    w_y2: Array | None,
    w_x2n: Array | None,
    w_y2n: Array | None,
    lam_sf: Array,
) -> Array:
    """Apply ``lam_sf * R`` to a 2D ``(n, n)`` array using pure slice ops."""
    n = s2d.shape[0]
    if reg_type == "zero-order":
        return lam_sf * (w_x * s2d if w_x is not None else s2d)
    if n <= 1:
        return jnp.zeros_like(s2d)
    if reg_type == "first-order":
        out_x = jnp.zeros_like(s2d)
        dx = s2d[:, 1:] - s2d[:, :-1]
        if w_x is not None:
            dx = w_x * dx
        out_x = out_x.at[:, :-1].add(-dx).at[:, 1:].add(dx)
        out_x = out_x.at[:, -1].add(s2d[:, -1])

        out_y = jnp.zeros_like(s2d)
        dy = s2d[1:, :] - s2d[:-1, :]
        if w_y is not None:
            dy = w_y * dy
        out_y = out_y.at[:-1, :].add(-dy).at[1:, :].add(dy)
        out_y = out_y.at[-1, :].add(s2d[-1, :])
        return lam_sf * (out_x + out_y)

    # second-order
    out_x = jnp.zeros_like(s2d)
    out_y = jnp.zeros_like(s2d)
    dnx = s2d[:, -1] - s2d[:, -2]
    if w_x2n is not None:
        dnx = w_x2n * dnx
    out_x = out_x.at[:, -2].add(-dnx).at[:, -1].add(dnx + s2d[:, -1])

    dny = s2d[-1, :] - s2d[-2, :]
    if w_y2n is not None:
        dny = w_y2n * dny
    out_y = out_y.at[-2, :].add(-dny).at[-1, :].add(dny + s2d[-1, :])

    if n > 2:
        cx = s2d[:, :-2] - 2.0 * s2d[:, 1:-1] + s2d[:, 2:]
        if w_x2 is not None:
            cx = w_x2 * cx
        out_x = (
            out_x.at[:, :-2].add(cx)
            .at[:, 1:-1].add(-2.0 * cx)
            .at[:, 2:].add(cx)
        )
        cy = s2d[:-2, :] - 2.0 * s2d[1:-1, :] + s2d[2:, :]
        if w_y2 is not None:
            cy = w_y2 * cy
        out_y = (
            out_y.at[:-2, :].add(cy)
            .at[1:-1, :].add(-2.0 * cy)
            .at[2:, :].add(cy)
        )
    return lam_sf * (out_x + out_y)


def _reg_diag_2d(
    n: int,
    reg_type: str,
    w_x: Array | None,
    w_y: Array | None,
    w_x2: Array | None,
    w_y2: Array | None,
    w_x2n: Array | None,
    w_y2n: Array | None,
    lam_sf: Array,
    dtype,
) -> Array:
    """Exact diagonal of ``lam_sf * R`` on an ``(n, n)`` grid."""
    if reg_type == "zero-order":
        return lam_sf * (w_x if w_x is not None else jnp.ones((n, n), dtype=dtype))
    if n <= 1:
        return jnp.zeros((n, n), dtype=dtype)
    if reg_type == "first-order":
        wx = jnp.ones((n, n - 1), dtype=dtype) if w_x is None else w_x
        wy = jnp.ones((n - 1, n), dtype=dtype) if w_y is None else w_y
        dx = jnp.zeros((n, n), dtype=dtype).at[:, :-1].add(wx).at[:, 1:].add(wx)
        dx = dx.at[:, -1].add(1.0)
        dy = jnp.zeros((n, n), dtype=dtype).at[:-1, :].add(wy).at[1:, :].add(wy)
        dy = dy.at[-1, :].add(1.0)
        return lam_sf * (dx + dy)

    # second-order
    wxn = jnp.ones((n,), dtype=dtype) if w_x2n is None else w_x2n
    wyn = jnp.ones((n,), dtype=dtype) if w_y2n is None else w_y2n
    dx = jnp.zeros((n, n), dtype=dtype)
    dy = jnp.zeros((n, n), dtype=dtype)
    dx = dx.at[:, -2].add(wxn).at[:, -1].add(wxn + 1.0)
    dy = dy.at[-2, :].add(wyn).at[-1, :].add(wyn + 1.0)
    if n > 2:
        wx2 = jnp.ones((n, n - 2), dtype=dtype) if w_x2 is None else w_x2
        wy2 = jnp.ones((n - 2, n), dtype=dtype) if w_y2 is None else w_y2
        dx = (
            dx.at[:, :-2].add(wx2)
            .at[:, 1:-1].add(4.0 * wx2)
            .at[:, 2:].add(wx2)
        )
        dy = (
            dy.at[:-2, :].add(wy2)
            .at[1:-1, :].add(4.0 * wy2)
            .at[2:, :].add(wy2)
        )
    return lam_sf * (dx + dy)


def _build_dense_reg_2d(
    n: int,
    reg_type: str,
    w_x: Array | None,
    w_y: Array | None,
    w_x2: Array | None,
    w_y2: Array | None,
    w_x2n: Array | None,
    w_y2n: Array | None,
    lam_sf: Array,
    dtype,
) -> Array:
    """Directly assemble symmetric PSD ``lam_sf * R`` of shape ``(n^2, n^2)``.

    Avoids ``vmap(_reg_matvec_2d)(eye)`` so XLA constant folding cannot alter
    coarse-grid assembly between eager and JIT execution.
    """
    n2 = n * n
    if reg_type == "zero-order":
        d = w_x.ravel() if w_x is not None else jnp.ones((n2,), dtype=dtype)
        return lam_sf * jnp.diag(d)
    if n <= 1:
        return jnp.zeros((n2, n2), dtype=dtype)

    A = jnp.zeros((n, n, n, n), dtype=dtype)
    idx_all = jnp.arange(n)

    if reg_type == "first-order":
        wx = jnp.ones((n, n - 1), dtype=dtype) if w_x is None else w_x
        wy = jnp.ones((n - 1, n), dtype=dtype) if w_y is None else w_y
        iy = idx_all[:, None]
        ix = jnp.arange(n - 1)[None, :]
        A = (
            A.at[iy, ix, iy, ix].add(wx)
            .at[iy, ix + 1, iy, ix + 1].add(wx)
            .at[iy, ix, iy, ix + 1].add(-wx)
            .at[iy, ix + 1, iy, ix].add(-wx)
            .at[idx_all, n - 1, idx_all, n - 1].add(1.0)
        )
        iy2 = jnp.arange(n - 1)[:, None]
        ix2 = idx_all[None, :]
        A = (
            A.at[iy2, ix2, iy2, ix2].add(wy)
            .at[iy2 + 1, ix2, iy2 + 1, ix2].add(wy)
            .at[iy2, ix2, iy2 + 1, ix2].add(-wy)
            .at[iy2 + 1, ix2, iy2, ix2].add(-wy)
            .at[n - 1, idx_all, n - 1, idx_all].add(1.0)
        )
        return lam_sf * A.reshape(n2, n2)

    # second-order
    wxn = jnp.ones((n,), dtype=dtype) if w_x2n is None else w_x2n
    wyn = jnp.ones((n,), dtype=dtype) if w_y2n is None else w_y2n
    A = (
        A.at[idx_all, n - 2, idx_all, n - 2].add(wxn)
        .at[idx_all, n - 1, idx_all, n - 1].add(wxn + 1.0)
        .at[idx_all, n - 2, idx_all, n - 1].add(-wxn)
        .at[idx_all, n - 1, idx_all, n - 2].add(-wxn)
    )
    A = (
        A.at[n - 2, idx_all, n - 2, idx_all].add(wyn)
        .at[n - 1, idx_all, n - 1, idx_all].add(wyn + 1.0)
        .at[n - 2, idx_all, n - 1, idx_all].add(-wyn)
        .at[n - 1, idx_all, n - 2, idx_all].add(-wyn)
    )
    if n > 2:
        wx2 = jnp.ones((n, n - 2), dtype=dtype) if w_x2 is None else w_x2
        wy2 = jnp.ones((n - 2, n), dtype=dtype) if w_y2 is None else w_y2
        iy = idx_all[:, None]
        ix = jnp.arange(n - 2)[None, :]
        A = (
            A.at[iy, ix, iy, ix].add(wx2)
            .at[iy, ix + 1, iy, ix + 1].add(4.0 * wx2)
            .at[iy, ix + 2, iy, ix + 2].add(wx2)
            .at[iy, ix, iy, ix + 1].add(-2.0 * wx2)
            .at[iy, ix + 1, iy, ix].add(-2.0 * wx2)
            .at[iy, ix + 1, iy, ix + 2].add(-2.0 * wx2)
            .at[iy, ix + 2, iy, ix + 1].add(-2.0 * wx2)
            .at[iy, ix, iy, ix + 2].add(wx2)
            .at[iy, ix + 2, iy, ix].add(wx2)
        )
        iy2 = jnp.arange(n - 2)[:, None]
        ix2 = idx_all[None, :]
        A = (
            A.at[iy2, ix2, iy2, ix2].add(wy2)
            .at[iy2 + 1, ix2, iy2 + 1, ix2].add(4.0 * wy2)
            .at[iy2 + 2, ix2, iy2 + 2, ix2].add(wy2)
            .at[iy2, ix2, iy2 + 1, ix2].add(-2.0 * wy2)
            .at[iy2 + 1, ix2, iy2, ix2].add(-2.0 * wy2)
            .at[iy2 + 1, ix2, iy2 + 2, ix2].add(-2.0 * wy2)
            .at[iy2 + 2, ix2, iy2 + 1, ix2].add(-2.0 * wy2)
            .at[iy2, ix2, iy2 + 2, ix2].add(wy2)
            .at[iy2 + 2, ix2, iy2, ix2].add(wy2)
        )
    return lam_sf * A.reshape(n2, n2)


def _chebyshev_smooth_weights(nu: int, lmin: float, lmax: float) -> tuple[float, ...]:
    """Symmetric Chebyshev polynomial smoother step sizes on ``[lmin, lmax]``."""
    if nu <= 1:
        return (2.0 / (lmin + lmax),)
    c = 0.5 * (lmax - lmin)
    d = 0.5 * (lmax + lmin)
    roots = [d + c * float(np.cos(np.pi * (2 * k + 1) / (2 * nu))) for k in range(nu)]
    return tuple(1.0 / r for r in roots)


class StaticGMGHierarchy:
    """Precomputed static prolongation and Galerkin 1D factors (built in float64).

    Hashable static metadata for :class:`GMGPreconditioner`. Matrices are kept
    in float64 on host and converted to the active array dtype on demand so
    both float32 and ``jax_enable_x64`` paths remain exact.
    """

    def __init__(
        self,
        n: int,
        reg_type: str,
        *,
        sizes: tuple[int, ...] | None = None,
        min_coarse: int = 10,
    ) -> None:
        self.n = int(n)
        self.reg_type = str(reg_type)
        self.prolong_order = 3 if self.reg_type == "second-order" else 1
        if self.reg_type == "zero-order":
            sizes = (self.n,)
        elif sizes is None:
            sz = [self.n]
            while sz[-1] > min_coarse:
                nxt = (sz[-1] + 1) // 2
                if nxt >= sz[-1] or nxt < 2:
                    break
                sz.append(nxt)
            sizes = tuple(sz)
        self.sizes: tuple[int, ...] = tuple(int(s) for s in sizes)

        self._P1ds_f64 = tuple(
            _make_prolongation_1d_f64(self.sizes[i], self.sizes[i + 1], self.prolong_order)
            for i in range(len(self.sizes) - 1)
        )

        L_cur = _make_1d_reg_factor_f64(self.n, self.reg_type)
        M_fac = np.eye(self.n, dtype=np.float64)
        Ts, Ms, r_diags, lmaxs = [], [], [], []
        for idx in range(len(self.sizes)):
            T64 = 0.5 * (L_cur.T @ L_cur + (L_cur.T @ L_cur).T)
            M64 = 0.5 * (M_fac.T @ M_fac + (M_fac.T @ M_fac).T)
            md = np.diag(M64)
            td = np.diag(T64)
            r_diag64 = md[:, None] * td[None, :] + td[:, None] * md[None, :]
            dm_inv_s = 1.0 / np.sqrt(np.maximum(md, 1e-30))
            dt_inv_s = 1.0 / np.sqrt(np.maximum(td, 1e-30))
            m_norm = (dm_inv_s[:, None] * M64) * dm_inv_s[None, :]
            t_norm = (dt_inv_s[:, None] * T64) * dt_inv_s[None, :]
            em = float(np.max(np.linalg.eigvalsh(0.5 * (m_norm + m_norm.T))))
            et = float(np.max(np.linalg.eigvalsh(0.5 * (t_norm + t_norm.T))))
            lmaxs.append(max(1.05, 1.05 * em * et))

            Ts.append(T64)
            Ms.append(M64)
            r_diags.append(r_diag64)
            if idx < len(self.sizes) - 1:
                P = self._P1ds_f64[idx]
                L_cur = L_cur @ P
                M_fac = M_fac @ P

        self._Ts_f64 = tuple(Ts)
        self._Ms_f64 = tuple(Ms)
        self._r_diags_f64 = tuple(r_diags)
        self.lmaxs: tuple[float, ...] = tuple(lmaxs)

        if self.reg_type != "zero-order":
            T_last = L_cur.T @ L_cur
            M_last = M_fac.T @ M_fac
            Rc64 = np.kron(M_last, T_last) + np.kron(T_last, M_last)
            self._Rc_f64: np.ndarray | None = 0.5 * (Rc64 + Rc64.T)
            self._eye_c_f64: np.ndarray | None = np.eye(self.sizes[-1] ** 2, dtype=np.float64)
        else:
            self._Rc_f64 = None
            self._eye_c_f64 = None

    def arrays_for_dtype(self, dtype) -> dict[str, Any]:
        """Materialize static hierarchy arrays in ``dtype``."""
        return {
            "P1ds": tuple(jnp.asarray(P, dtype=dtype) for P in self._P1ds_f64),
            "Ts": tuple(jnp.asarray(T, dtype=dtype) for T in self._Ts_f64),
            "Ms": tuple(jnp.asarray(M, dtype=dtype) for M in self._Ms_f64),
            "r_diags_unit": tuple(jnp.asarray(d, dtype=dtype) for d in self._r_diags_f64),
            "Rc_unit": None if self._Rc_f64 is None else jnp.asarray(self._Rc_f64, dtype=dtype),
            "eye_c": None if self._eye_c_f64 is None else jnp.asarray(self._eye_c_f64, dtype=dtype),
        }


@jax.tree_util.register_pytree_node_class
class GMGPreconditioner:
    """Strictly SPD Galerkin geometric multigrid V-cycle preconditioner."""

    def __init__(
        self,
        Ds: tuple[Array, ...],
        inv_diags: tuple[Array, ...],
        lam_sfs: tuple[Array, ...],
        coarse_linv: Array | None,
        adapt_weights: tuple | None,
        diag_flat: Array,
        hierarchy: StaticGMGHierarchy,
        nu: int,
    ) -> None:
        self.Ds = Ds
        self.inv_diags = inv_diags
        self.lam_sfs = lam_sfs
        self.coarse_linv = coarse_linv
        self.adapt_weights = adapt_weights
        self.diag_flat = diag_flat
        self.hierarchy = hierarchy
        self.nu = int(nu)

    def tree_flatten(self):
        children = (
            self.Ds,
            self.inv_diags,
            self.lam_sfs,
            self.coarse_linv,
            self.adapt_weights,
            self.diag_flat,
        )
        aux = (self.hierarchy, self.nu)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        hierarchy, nu = aux
        Ds, inv_diags, lam_sfs, coarse_linv, adapt_weights, diag_flat = children
        return cls(Ds, inv_diags, lam_sfs, coarse_linv, adapt_weights, diag_flat, hierarchy, nu)


def build_gmg_preconditioner(
    hierarchy: StaticGMGHierarchy,
    d_lfull_2d: Array,
    lambda_reg: Array,
    span: Array,
    scale_2d: Array | None = None,
    *,
    nu: int | None = None,
    diag_data_2d: Array | None = None,
) -> GMGPreconditioner:
    """Build a per-proposal :class:`GMGPreconditioner` from the static hierarchy.

    ``d_lfull_2d`` is used inside the V-cycle operator so ``P >= A`` in Loewner
    order; optional ``diag_data_2d`` supplies a tighter true-diagonal estimate
    for ``diag_flat`` (used by PNPG / Schur-APG / PCG equilibration).
    """
    dtype = d_lfull_2d.dtype
    n = hierarchy.n
    reg_type = hierarchy.reg_type
    lam = jnp.asarray(lambda_reg, dtype=dtype)
    span = jnp.asarray(span, dtype=dtype)
    eq_data_2d = d_lfull_2d if diag_data_2d is None else diag_data_2d.astype(dtype)

    if reg_type == "zero-order":
        r_diag = lam * (scale_2d if scale_2d is not None else jnp.ones((n, n), dtype=dtype))
        diag0 = d_lfull_2d + r_diag
        inv_diag0 = 1.0 / jnp.maximum(diag0, jnp.asarray(1e-30, dtype=dtype))
        return GMGPreconditioner(
            Ds=(d_lfull_2d,),
            inv_diags=(inv_diag0,),
            lam_sfs=(lam,),
            coarse_linv=None,
            adapt_weights=None,
            diag_flat=(eq_data_2d + r_diag).ravel(),
            hierarchy=hierarchy,
            nu=0,
        )

    if nu is None:
        if reg_type == "first-order":
            nu = 1
        else:
            nu = 3 if scale_2d is not None else 2

    mats = hierarchy.arrays_for_dtype(dtype)
    P1ds = mats["P1ds"]
    r_diags_unit = mats["r_diags_unit"]
    eye_c = mats["eye_c"]
    eps_floor = jnp.asarray(1e-30, dtype=dtype)

    Ds, inv_diags, lam_sfs = [], [], []
    D_cur = d_lfull_2d
    n_levels = len(hierarchy.sizes)

    if scale_2d is None:
        sf0 = ((n - 1) / span) ** (2 if reg_type == "first-order" else 4) if n > 1 else jnp.asarray(1.0, dtype=dtype)
        lam_sf = lam * sf0
        diag0_flat = None
        for idx in range(n_levels):
            r_diag_l = lam_sf * r_diags_unit[idx]
            diag_l = D_cur + r_diag_l
            if idx == 0:
                diag0_flat = (eq_data_2d + r_diag_l).ravel()
            Ds.append(D_cur)
            inv_diags.append(1.0 / jnp.maximum(diag_l, eps_floor))
            lam_sfs.append(lam_sf)
            if idx < n_levels - 1:
                P = P1ds[idx]
                Q = P**2 if hierarchy.prolong_order > 1 else P
                D_cur = jnp.matmul(
                    jnp.matmul(Q.T, D_cur, precision="highest"), Q, precision="highest",
                )
        A_c = jnp.diag(Ds[-1].ravel()) + lam_sf * mats["Rc_unit"]
        A_c = 0.5 * (A_c + A_c.T)
        jitter = jnp.asarray(1e-6, dtype=dtype) * jnp.maximum(
            jnp.mean(jnp.abs(jnp.diag(A_c))), jnp.asarray(1e-8, dtype=dtype)
        )
        L_c = jnp.linalg.cholesky(A_c + jitter * eye_c)
        L_c_inv = jsl.solve_triangular(L_c, eye_c, lower=True)
        return GMGPreconditioner(
            Ds=tuple(Ds),
            inv_diags=tuple(inv_diags),
            lam_sfs=tuple(lam_sfs),
            coarse_linv=L_c_inv,
            adapt_weights=None,
            diag_flat=diag0_flat,
            hierarchy=hierarchy,
            nu=nu,
        )

    S_cur = scale_2d
    adapt_w = []
    diag0_flat = None
    for idx, nl in enumerate(hierarchy.sizes):
        sf_l = ((nl - 1) / span) ** (2 if reg_type == "first-order" else 4) if nl > 1 else jnp.asarray(1.0, dtype=dtype)
        lam_sf = lam * sf_l * jnp.asarray((n / nl) ** 2, dtype=dtype)
        ws = _precompute_reg_weights(S_cur, reg_type)
        r_diag = _reg_diag_2d(nl, reg_type, *ws, lam_sf, dtype)
        diag_l = D_cur + r_diag
        if idx == 0:
            diag0_flat = (eq_data_2d + r_diag).ravel()
        Ds.append(D_cur)
        inv_diags.append(1.0 / jnp.maximum(diag_l, eps_floor))
        lam_sfs.append(lam_sf)
        adapt_w.append(ws)
        if idx < n_levels - 1:
            P = P1ds[idx]
            Q = P**2 if hierarchy.prolong_order > 1 else P
            D_cur = jnp.matmul(
                jnp.matmul(Q.T, D_cur, precision="highest"), Q, precision="highest",
            )
            col_sum = jnp.maximum(jnp.sum(jnp.abs(P), axis=0), jnp.asarray(1e-12, dtype=dtype))
            P_avg = jnp.abs(P) / col_sum[None, :]
            log_s = jnp.log(jnp.maximum(S_cur, eps_floor))
            S_cur = jnp.exp(
                jnp.matmul(
                    jnp.matmul(P_avg.T, log_s, precision="highest"),
                    P_avg,
                    precision="highest",
                )
            )

    nc = hierarchy.sizes[-1]
    ws_c = adapt_w[-1]
    A_c = jnp.diag(Ds[-1].ravel()) + _build_dense_reg_2d(
        nc, reg_type, *ws_c, lam_sfs[-1], dtype,
    )
    A_c = 0.5 * (A_c + A_c.T)
    jitter = jnp.asarray(1e-6, dtype=dtype) * jnp.maximum(
        jnp.mean(jnp.abs(jnp.diag(A_c))), jnp.asarray(1e-8, dtype=dtype)
    )
    L_c = jnp.linalg.cholesky(A_c + jitter * eye_c)
    L_c_inv = jsl.solve_triangular(L_c, eye_c, lower=True)
    return GMGPreconditioner(
        Ds=tuple(Ds),
        inv_diags=tuple(inv_diags),
        lam_sfs=tuple(lam_sfs),
        coarse_linv=L_c_inv,
        adapt_weights=tuple(adapt_w),
        diag_flat=diag0_flat,
        hierarchy=hierarchy,
        nu=nu,
    )


def apply_gmg(gmg: GMGPreconditioner, r_flat: Array) -> Array:
    """Apply symmetric V-cycle (strictly SPD linear operator) to ``r_flat``."""
    hier = gmg.hierarchy
    reg_type = hier.reg_type
    if reg_type == "zero-order":
        return r_flat * gmg.inv_diags[0].ravel()

    dtype = r_flat.dtype
    n0 = hier.n
    r2d = r_flat.reshape(n0, n0)
    uniform = gmg.adapt_weights is None
    n_lvls = len(hier.sizes)
    mats = hier.arrays_for_dtype(dtype)
    P1ds = mats["P1ds"]
    Ts = mats["Ts"]
    Ms = mats["Ms"]
    adapt_lmax = 2.05 if reg_type == "first-order" else 3.10

    def vcycle(idx: int, rhs: Array) -> Array:
        nl = hier.sizes[idx]
        if idx == n_lvls - 1:
            w = gmg.coarse_linv @ rhs.ravel()
            return (gmg.coarse_linv.T @ w).reshape(nl, nl)

        lmax = hier.lmaxs[idx] if uniform else adapt_lmax
        taus = _chebyshev_smooth_weights(gmg.nu, 0.2 * lmax, lmax)
        D = gmg.Ds[idx]
        inv_d = gmg.inv_diags[idx]
        lam_sf = gmg.lam_sfs[idx]

        def mv(u: Array) -> Array:
            if uniform:
                if idx == 0:
                    return D * u + _reg_matvec_2d(
                        u, reg_type, None, None, None, None, None, None, lam_sf
                    )
                T, M = Ts[idx], Ms[idx]
                return D * u + lam_sf * (M @ u @ T + T @ u @ M)
            return D * u + _reg_matvec_2d(u, reg_type, *gmg.adapt_weights[idx], lam_sf)

        u = taus[0] * inv_d * rhs
        for tau in taus[1:]:
            u = u + tau * inv_d * (rhs - mv(u))

        res = rhs - mv(u)
        P = P1ds[idx]
        e_c = vcycle(idx + 1, P.T @ res @ P)
        u = u + P @ e_c @ P.T

        for tau in reversed(taus):
            u = u + tau * inv_d * (rhs - mv(u))
        return u

    return vcycle(0, r2d).ravel()


__all__ = [
    "StaticGMGHierarchy",
    "GMGPreconditioner",
    "build_gmg_preconditioner",
    "apply_gmg",
]
