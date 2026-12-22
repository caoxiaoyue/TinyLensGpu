# 14: Full numerical stress qualification

**What to build:** Provide reproducible evidence that production joint fits meet the numerical criteria over the original stress population and expanded model coverage.

**Blocked by:** 09: Ordered source projection for dense fits; 10: Automatic selection and backwards compatibility; 11: JIT and batched joint fits

**Status:** ready-for-agent
**State:** resolved

- [x] Regenerate all 49,152 proposals across eight 30×30 regimes and 2,560 at 50×50. Require all 51,712 and the nine original difficult cases to pass the agreed validity and optimality checks.
- [x] Additionally exercise 20², 30², 40², 50² and 60² grids; 1, 10, 20, 40 and 64 foreground columns; Gaussian, Sérsic and mixed models; weak priors, degeneracy and varied zero sets.
- [x] Compare representative and difficult cases with the independent FP64 oracle. Record coverage, seeds, commands, hardware, worst errors, corrections and failures. Keep large runs separate from routine tests and reproducible from maintained inputs.

## Comments

- Claimed on main after 8c2753a.
- RTX 5080, tinylens_gpu JAX 0.7.1, TF32 disabled. `python benchmarks/joint/stress.py /tmp/qualification`, `python benchmarks/joint/grid_cases.py`, `python benchmarks/joint/qualify.py`: see docs/validation/joint-{stress,grids,oracle}.txt. 32/32 input arrays matched original bitwise. 51,712/51,712 valid, worst KKT 1.991296e-6, gap 0.00019939346, 0–2082 source zeros, routes [50774,0,36,902]. Ten shape checks and 13 same-design oracle checks passed (max score error 0.000236, halfdet 0.000213); additional Sérsic and mixed coverage in tests/test_joint_model.py.
