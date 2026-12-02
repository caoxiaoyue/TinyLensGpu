# 02: Operator `z = D s` curvature, uniform GMG/Block/Block–Schur solvers, and NNLS

**What to build:** A modeler running `PixelizedImageProbModelOperator` executes unconstrained (`pcg`) and non-negative (`pnpg`, `schur_apg`) source-only and joint semi-linear inversions—along with GMG, Block, Block–Schur preconditioning, Exact QR Schur lens-light scoring, and `evidence_logdet="block"`—in reparameterized `z = D s` coordinates against the uniform symmetric prior $Q_{0,\text{sym}}$, removing legacy edge-weight logic from GMG and operator curvature while preserving physical `s`-space defaults for standalone `PixelizedLensOperator` callers.

**Blocked by:** [01 — Symmetric congruence prior, `asinh`/`pow1` envelopes, and dense `z = D s` inversion](01-symmetric-congruence-envelopes-and-dense-zspace.md)

**Status:** ready-for-agent
**State:** resolved

**Spec:** [Parent specification](../spec.md)

## Comments

- **Claimed (2026-12-03, branch `main`):** Starting Ticket 02 operator `z = D s` curvature, uniform GMG/Block/Block–Schur, and NNLS implementation.
- **Resolved (2026-12-03, commit `96e57b9` on `main`):** Migrated `GMGPreconditioner`, `build_gmg_preconditioner`, `build_dirichlet_masked_gmg`, `PixelizedLensOperator`, and `PixelizedImageProbModelOperator` to symmetric uniform $Q_{0,\text{sym}}$ and `z = D s` coordinates across PCG/PNPG/Schur-APG and Block/GMG/Block–Schur/Exact QR Schur, with `safe_inv_scale` gating and failure propagation.
  - Verified (`XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -q` in `tinylens_gpu`, zero warnings):
    - `tests/test_gmg_preconditioner.py` (excluding Ticket 03 `slq` tests): `74 passed, 15 deselected`
    - `tests/test_schur_apg_solver.py tests/test_pixelized_source_precision.py tests/test_regularization.py`: `118 passed`
    - `tests/test_pixelized_operator.py` (excluding `overlap`/Ticket 03 `slq` tests): `185 passed, 4 deselected`
    - `tests/test_adapt_image.py` (excluding `slq`/`overlap`/`evidence_floor`/`fixed_mass_gmg` tests): `32 passed, 4 deselected`

- [x] `GMGPreconditioner` and `build_gmg_preconditioner` remove adaptive coarse-level edge-weight log-averaging (`adapt_weights`) and always build the uniform symmetric Galerkin V-cycle (default `nu=1` for first-order, `nu=2` for second-order, optional `scale_factor` honoring `"pixel"` units); standalone `scale_2d` ($d_{2d}$) calls run the same uniform V-cycle on $d_{\text{lfull}} \odot w^2$ wrapped symmetrically by `inv_node_scale` ($w = 1/d$) with physical `diag_flat = eq_data + d^2 * r_diag_0`, and `build_dirichlet_masked_gmg` rebuilds against exact uniform `Rc_unit`.
- [x] `PixelizedLensOperator` keeps `apply_source_data_forward`, `apply_source_data_adjoint`, and `apply_source_native_render` strictly physical (`s`-space), keeps `build_source_curvature_operator` and `build_joint_system` physical by default (`z_space=False`), adds opt-in `z_space=True` applying $w \odot M_s^\top C^{-1}(M_s(w \odot z) + M_l a) + \lambda Q_{0,\text{sym}} z$ with `z`-space `source_rhs = w * rhs_s`, and supports `inv_node_scale` in `build_block_diag_preconditioner` to scale cached data blocks by $w_k w_k^\top$ against uniform symmetric $Q_{0,\text{sym}}$ blocks.
- [x] `PixelizedImageProbModelOperator` forwards `adaptive_reg_envelope`, caches uniform symmetric `reg_blocks` (and `block` prior log-determinant) on fixed grids independent of `adaptive_reg_rho`, runs `pcg`, `pnpg`, and `schur_apg` in `z`-space (mapping `initial_source` via $z_0 = d \odot s_0$, recovering physical $s = w \odot z$, computing prior energy as $\frac{1}{2} z^\top Q_{0,\text{sym}} z$, and keeping `pcg_rtol = 1e-5` and the three-criterion stopping test unchanged).
- [x] Joint semi-linear inversion on the operator backend respects ADRs 0001 and 0002: enforces unit-amplitude lens-light bases and positive `lens_light_regularization`, builds Block–Schur preconditioning on $C_z = w[:, \text{None}] \odot C_s$ with spectral damping only when needed, and evaluates Exact QR Schur by solving $H_{z,ss} X_z = C_z$ with physical rendering $M_s(w \odot X_z)$ and uniform symmetric prior factor $\sqrt{\lambda}\, L_0 X_z$.
- [x] Overflowed, non-finite, or non-positive `scale` explicitly invalidates primary/evidence status and produces finite penalty and NaN gradients; `include_effective_dof` and `diagnostics.adaptive_reg_envelope` agree with dense results; GMG, Schur-APG, and operator primary-solve / `"block"` evidence tests pass with high-$\rho$ ($\rho = 12$) Float32 GMG-PCG convergence and exact Float64 dense/operator reconstruction parity across `"asinh"` and `"pow1"`.
