# 14: Full numerical stress qualification

**What to build:** Provide reproducible evidence that production joint fits meet the numerical criteria over the original stress population and expanded model coverage.

**Blocked by:** 09: Ordered source projection for dense fits; 10: Automatic selection and backwards compatibility; 11: JIT and batched joint fits

**Status:** ready-for-agent
**State:** open

- [ ] Regenerate all 49,152 proposals across eight 30×30 regimes and 2,560 at 50×50. Require all 51,712 and the nine original difficult cases to pass the agreed validity and optimality checks.
- [ ] Additionally exercise 20², 30², 40², 50² and 60² grids; 1, 10, 20, 40 and 64 foreground columns; Gaussian, Sérsic and mixed models; weak priors, degeneracy and varied zero sets.
- [ ] Compare representative and difficult cases with the independent FP64 oracle. Record coverage, seeds, commands, hardware, worst errors, corrections and failures. Keep large runs separate from routine tests and reproducible from maintained inputs.
