# 03: Integrate source-scale normalized energy on uniform grids

**What to build:** Allow a uniform source reconstruction to use physical area and spacing while retaining explicit pixel-unit regularization.

**Blocked by:** 01 Unify source prior actions and preserve historical fits

**Status:** ready-for-agent
**State:** claimed

- [ ] Integrate squared brightness, first derivatives and pure axial second derivatives with the appropriate control areas, including half widths at endpoints.
- [ ] Apply inverse extent area, unity and extent area respectively. Exclude mixed curvature and reference-resolution constants.
- [ ] Check independent analytic fields, coordinate rescaling at corresponding nodes and grid refinement separately. Report boundary energy independently.
- [ ] Verify dense and matrix-free energies agree and the pixel-unit baseline remains reproducible.

## Comments

- Claimed by `t3/implement-issue-03` at integration tip `405c3aa`.
