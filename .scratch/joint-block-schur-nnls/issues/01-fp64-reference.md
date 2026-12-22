# 01: Independent FP64 reference and difficult cases

**What to build:** Reproduce the original dense joint semi-linear inversion failures and give maintainers an independent numerical oracle before changing production behavior.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent
**State:** open

- [ ] Regenerate the three mass/regularization settings crossed with three foreground separations from maintained inputs. Record parameters, seeds and the standard solver outcome for each of the nine cases.
- [ ] Build an independent NumPy/SciPy FP64 reference from original weighted design columns, not promoted FP32 normal equations or production solver outputs. Preserve both non-negative blocks, original priors and the full determinant.
- [ ] Check the reference against known small solutions and record objective, scaled KKT residuals, gap, log determinant, score and component reconstructions. Define precision-aware acceptance tolerances before qualification, including nearly indistinguishable bases.
- [ ] Document how to regenerate inputs and results without disposable experiment files or CUDA.
