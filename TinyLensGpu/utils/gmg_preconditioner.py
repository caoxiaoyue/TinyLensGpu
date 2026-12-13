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

from TinyLensGpu.utils.inversion._reg_stencils import (
    make_1d_reg_factor_f64,
    reg_matvec_2d as _reg_matvec_2d,
)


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
        # Exact Cauchy-Schwarz diagonal restriction weights Q satisfying
        # P^T diag(d) P <= diag(Q^T d) in Loewner order for any d >= 0
        # (including signed Keys cubic weights). For non-negative row-normalized
        # linear prolongation, Q == P identically.
        self._Q1ds_f64 = tuple(
            np.abs(P) * np.sum(np.abs(P), axis=1, keepdims=True)
            if self.prolong_order > 1
            else P
            for P in self._P1ds_f64
        )

        L_cur = make_1d_reg_factor_f64(self.n, self.reg_type)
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

        self._dtype_cache: dict[tuple[Any, Any], dict[str, Any]] = {}

    def _key(self) -> tuple[int, str, tuple[int, ...], int]:
        return (self.n, self.reg_type, self.sizes, self.prolong_order)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StaticGMGHierarchy):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def arrays_for_dtype(self, dtype) -> dict[str, Any]:
        """Materialize and cache static hierarchy arrays in ``dtype``.

        Uses :func:`jax.ensure_compile_time_eval` so first-use calls inside
        ``jax.jit`` or ``jax.vmap`` never leak tracers into the cache.
        """
        resolved_dtype = jax.dtypes.canonicalize_dtype(dtype)
        cache_key = (resolved_dtype, getattr(jax.config, "jax_default_device", None))
        cached = self._dtype_cache.get(cache_key)
        if cached is None:
            with jax.ensure_compile_time_eval():
                cached = {
                    "P1ds": tuple(jnp.asarray(P, dtype=resolved_dtype) for P in self._P1ds_f64),
                    "Q1ds": tuple(jnp.asarray(Q, dtype=resolved_dtype) for Q in self._Q1ds_f64),
                    "Ts": tuple(jnp.asarray(T, dtype=resolved_dtype) for T in self._Ts_f64),
                    "Ms": tuple(jnp.asarray(M, dtype=resolved_dtype) for M in self._Ms_f64),
                    "r_diags_unit": tuple(
                        jnp.asarray(d, dtype=resolved_dtype) for d in self._r_diags_f64
                    ),
                    "Rc_unit": (
                        None
                        if self._Rc_f64 is None
                        else jnp.asarray(self._Rc_f64, dtype=resolved_dtype)
                    ),
                    "eye_c": (
                        None
                        if self._eye_c_f64 is None
                        else jnp.asarray(self._eye_c_f64, dtype=resolved_dtype)
                    ),
                }
            self._dtype_cache[cache_key] = cached
        return dict(cached)


@jax.tree_util.register_pytree_node_class
class GMGPreconditioner:
    """Strictly SPD Galerkin geometric multigrid V-cycle preconditioner."""

    def __init__(
        self,
        Ds: tuple[Array, ...],
        inv_diags: tuple[Array, ...],
        lam_sfs: tuple[Array, ...],
        coarse_linv: Array | None,
        inv_node_scale: Array | None,
        diag_flat: Array,
        hierarchy: StaticGMGHierarchy,
        nu: int,
        scaled_bands=None,
    ) -> None:
        self.Ds = Ds
        self.inv_diags = inv_diags
        self.lam_sfs = lam_sfs
        self.coarse_linv = coarse_linv
        self.inv_node_scale = inv_node_scale
        self.diag_flat = diag_flat
        self.hierarchy = hierarchy
        self.nu = int(nu)
        self.scaled_bands = scaled_bands

    def level_action(self, level, values):
        """Apply the Galerkin operator before factorization jitter on a moving-prior level."""
        if self.scaled_bands is None:
            raise ValueError("level_action requires a bound scaled precision.")
        return _galerkin_action(
            self.hierarchy, self.Ds[0], self.lam_sfs[0], self.scaled_bands,
            level, values,
        )

    def with_damped_data(self, data):
        """Rebuild moving-prior smoothers while retaining the model diagonal."""
        return _moving_gmg(
            self.hierarchy, data, self.lam_sfs[0], self.scaled_bands,
            self.diag_flat, self.nu,
        )

    def tree_flatten(self):
        children = (
            self.Ds,
            self.inv_diags,
            self.lam_sfs,
            self.coarse_linv,
            self.inv_node_scale,
            self.diag_flat,
            self.scaled_bands,
        )
        aux = (self.hierarchy, self.nu)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        hierarchy, nu = aux
        *state, bands = children
        return cls(*state, hierarchy, nu, scaled_bands=bands)


def _galerkin_action(hierarchy, data, lam, bands, level, values):
    # Lift to the fine grid, apply the non-separable stencil, then restrict.
    transfers = hierarchy.arrays_for_dtype(data.dtype)["P1ds"][:level]
    u = values.reshape((hierarchy.sizes[level],) * 2)
    with jax.default_matmul_precision("highest"):
        for p in reversed(transfers):
            u = p @ u @ p.T
        u = data * u + lam * bands.matvec(u.ravel()).reshape(data.shape)
        for p in transfers:
            u = p.T @ u @ p
    return u.ravel()


def _moving_gmg(hierarchy, data, lam, bands, diag_flat, nu):
    mats = hierarchy.arrays_for_dtype(data.dtype)
    prior_diag = lam * bands.diagonal.reshape(data.shape)
    # Each difference row touches at most k nodes, so R <= k diag(R)
    # by Cauchy-Schwarz. Q propagates this bound through signed transfers.
    bound = data + (1 + len(bands.horizontal)) * prior_diag
    inverse = [1 / bound]
    for q in mats["Q1ds"]:
        with jax.default_matmul_precision("highest"):
            bound = q.T @ bound @ q
        inverse.append(1 / bound)

    eye = mats["eye_c"]
    linv = None
    if eye is not None:
        # Map one coarse basis vector at a time to bound fine-grid storage.
        coarse = jax.lax.map(
            lambda v: _galerkin_action(hierarchy, data, lam, bands, len(inverse) - 1, v),
            eye,
        )
        jitter = 8 * jnp.finfo(data.dtype).eps * jnp.max(jnp.diag(coarse))
        chol = jnp.linalg.cholesky((coarse + coarse.T) / 2 + jitter * eye)
        linv = jsl.solve_triangular(chol, eye, lower=True)
    return GMGPreconditioner(
        (data,), tuple(inverse), (lam,), linv, None, diag_flat,
        hierarchy, nu, scaled_bands=bands,
    )


def build_gmg_preconditioner(
    hierarchy: StaticGMGHierarchy,
    d_lfull_2d: Array,
    lambda_reg: Array,
    scale_2d: Array | None = None,
    *,
    nu: int | None = None,
    diag_data_2d: Array | None = None,
    scaled_bands=None,
) -> GMGPreconditioner:
    """Build a symmetric Galerkin :class:`GMGPreconditioner`.

    Supply unit-strength ``scaled_bands`` for non-separable priors in solver
    coordinates. Only the final coarse matrix is materialized.

    Without bands or ``scale_2d``, builds directly in ``z = D s`` coordinates
    against unit-spacing ``Q0_sym``. When standalone physical ``scale_2d``
    (``d_i``) is passed, runs the same uniform V-cycle on ``d_lfull * w^2``
    wrapped symmetrically by ``inv_node_scale = w = 1 / d`` and reports
    physical ``diag_flat = eq_data + d^2 * r_diag_0``.
    """
    dtype = d_lfull_2d.dtype
    n = hierarchy.n
    reg_type = hierarchy.reg_type
    lam = jnp.asarray(lambda_reg, dtype=dtype)
    eq_data_2d = d_lfull_2d if diag_data_2d is None else diag_data_2d.astype(dtype)

    if nu is None:
        nu = 2 if reg_type == "second-order" else 1
    if scaled_bands is not None:
        if scale_2d is not None:
            raise ValueError("scaled_bands already uses solver coordinates.")
        return _moving_gmg(
            hierarchy, d_lfull_2d, lam, scaled_bands,
            eq_data_2d.ravel() + lam * scaled_bands.diagonal,
            max(1, nu),
        )

    if reg_type == "zero-order":
        if scale_2d is None:
            r_diag = lam * jnp.ones((n, n), dtype=dtype)
        else:
            d_arr = scale_2d.astype(dtype)
            r_diag = lam * (d_arr * d_arr)
        diag0 = d_lfull_2d + r_diag
        inv_diag0 = 1.0 / jnp.maximum(diag0, jnp.asarray(1e-30, dtype=dtype))
        return GMGPreconditioner(
            Ds=(d_lfull_2d,),
            inv_diags=(inv_diag0,),
            lam_sfs=(lam,),
            coarse_linv=None,
            inv_node_scale=None,
            diag_flat=(eq_data_2d + r_diag).ravel(),
            hierarchy=hierarchy,
            nu=0,
        )

    mats = hierarchy.arrays_for_dtype(dtype)
    Q1ds = mats["Q1ds"]
    r_diags_unit = mats["r_diags_unit"]
    eye_c = mats["eye_c"]
    eps_floor = jnp.asarray(1e-30, dtype=dtype)
    lam_sf = lam

    d_arr = None
    if scale_2d is not None:
        d_arr = scale_2d.astype(dtype)
        ok = jnp.isfinite(d_arr) & (d_arr > 0.0)
        safe_d = jnp.where(ok, d_arr, jnp.ones_like(d_arr))
        w_2d = jnp.where(ok, 1.0 / safe_d, jnp.zeros_like(d_arr))
        D_cur = d_lfull_2d * (w_2d * w_2d)
        inv_node_scale = w_2d.ravel()
    else:
        D_cur = d_lfull_2d
        inv_node_scale = None

    Ds, inv_diags, lam_sfs = [], [], []
    n_levels = len(hierarchy.sizes)
    diag0_flat = None
    for idx in range(n_levels):
        r_diag_l = lam_sf * r_diags_unit[idx]
        diag_l = D_cur + r_diag_l
        if idx == 0:
            r_diag_phys = r_diag_l if d_arr is None else (d_arr * d_arr) * r_diag_l
            diag0_flat = (eq_data_2d + r_diag_phys).ravel()
        Ds.append(D_cur)
        inv_diags.append(1.0 / jnp.maximum(diag_l, eps_floor))
        lam_sfs.append(lam_sf)
        if idx < n_levels - 1:
            Q = Q1ds[idx]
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
        inv_node_scale=inv_node_scale,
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

    n0 = hier.n
    w_scale = gmg.inv_node_scale
    r_in = r_flat if w_scale is None else w_scale.astype(r_flat.dtype) * r_flat
    r2d = r_in.reshape(n0, n0)
    dtype = r2d.dtype
    n_lvls = len(hier.sizes)
    mats = hier.arrays_for_dtype(dtype)
    P1ds = mats["P1ds"]
    Ts = mats["Ts"]
    Ms = mats["Ms"]

    def vcycle(idx: int, rhs: Array) -> Array:
        nl = hier.sizes[idx]
        if idx == n_lvls - 1:
            w = gmg.coarse_linv @ rhs.ravel()
            return (gmg.coarse_linv.T @ w).reshape(nl, nl)

        if gmg.scaled_bands is not None:
            taus = (1.0,) * gmg.nu

            def mv(u):
                return gmg.level_action(idx, u.ravel()).reshape(nl, nl)
        else:
            lmax = hier.lmaxs[idx]
            taus = _chebyshev_smooth_weights(gmg.nu, 0.2 * lmax, lmax)
            D = gmg.Ds[idx]
            lam_sf = gmg.lam_sfs[idx]

            def mv(u: Array) -> Array:
                if idx == 0:
                    return D * u + lam_sf * _reg_matvec_2d(u, reg_type, None)
                T, M = Ts[idx], Ms[idx]
                return D * u + lam_sf * (M @ u @ T + T @ u @ M)

        inv_d = gmg.inv_diags[idx]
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

    out = vcycle(0, r2d).ravel()
    return out if w_scale is None else w_scale.astype(out.dtype) * out


__all__ = [
    "StaticGMGHierarchy",
    "GMGPreconditioner",
    "build_gmg_preconditioner",
    "apply_gmg",
]
