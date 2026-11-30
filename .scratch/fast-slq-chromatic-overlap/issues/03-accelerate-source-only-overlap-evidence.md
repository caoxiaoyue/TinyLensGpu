# 03: Accelerate source-only Overlap evidence with ChromaticOverlap

**What to build:** A modeler running source-only `evidence_logdet="overlap"` automatically uses `ChromaticOverlap` on large source grids for fast, deterministic, smooth evidence scoring while automatically preserving exact Float64 parity on small or full-color grids, overflow safety, adaptive regularization, and fixed-geometry caching.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** claimed

**Spec:** [Parent specification](../spec.md)

- [ ] On large grids (`n > 2 * tile` and auto-calibrated `color_stride < n`), `evidence_logdet="overlap"` computes evidence in one periodic chromatic batched FFT PSF evaluation with smooth $C^1$ raised-cosine halo half-weights (no `sqrt` zero singularities), automatic `compact_gemm`/`masked_gemm` selection, and 4-batch vectorized Inclusion–Exclusion Cholesky, without introducing any `conv2d` PSF path.
- [ ] On small or full-color grids (`n <= 2 * tile` or auto-calibrated `color_stride >= n`), evaluation automatically selects exact full-grid or exact unmasked full-color paths (`Float64` parity within `1e-10` against complete dense and independent Inclusion–Exclusion references).
- [ ] Traced active fitted-pixel source-plane coordinates flow directly from operator ray precomputation into Overlap window assembly so JIT evaluations always follow moving mass parameters rather than freezing deflection geometry.
- [ ] Chromatic stride and halo inner/outer radii scale automatically with PSF support and native-to-source pixel scale ratio to eliminate inter-window aliasing while honoring `evidence_block_size` independently of solver `block_size`.
- [ ] Supports partial edge tiles (`n % tile != 0`) uniformly per window shape group, zero-/first-/second-order global finite-difference edge terms, asymmetric PSFs, masks, subpixel integration, bilinear and cubic Hermite interpolation, `adaptive_reg_rho`, `"angular"`/`"pixel"` regularization units, and `fixed_geometry` window Gram caching.
- [ ] Runtime `compact_k` overflow is detected via active window support counts, sets `evidence_valid=False`, triggers the finite score penalty, and reports overflow status in `evidence_diagnostics` while keeping valid primary reconstructions intact (exercised through public model seams via a minimal non-public overflow test override).
- [ ] Compiled HLO/workspace checks verify bounded chromatic channel dimensions ($p^2 \ll n^2$ on large grids) and the absence of image-wide dense PSF, full image-by-source design, and global source curvature allocations; `forward_model` continues to skip score-only determinants.

## Comments

- Claimed on `integration/fast-slq-chromatic-overlap` (assigned to implementer 03 worktree).
