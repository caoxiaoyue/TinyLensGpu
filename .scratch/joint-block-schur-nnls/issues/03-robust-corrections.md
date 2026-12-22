# 03: Robust corrections and explicit solve failures

**What to build:** Recover difficult joint fits without changing the model, and distinguish an invalid solution from a successful reconstruction.

**Blocked by:** 02: First explicit block-Schur joint fit

**Status:** ready-for-agent
**State:** resolved

- [x] All nine difficult cases pass the predeclared FP64 checks without dropping bases, increasing priors or relaxing tolerances.
- [x] Exercise residual refinement, pivot safeguards and conservative direct corrections on difficult inputs. Verify finiteness, primal and dual feasibility, complementarity and gap over all variables.
- [x] An unrecoverable case exposes invalid status and actionable diagnostics; neither public evaluation path silently changes algorithms or returns an apparently valid fit.

## Comments

- Claimed on main after 144ffc3.
- RTX 5080, tinylens_gpu: `python benchmarks/joint/qualify.py` passed both small controls and 9/9 difficult points, plus invalid-strength rejection and diagnostics. Max same-design errors: half-logdet 1.61e-4, score 1.84e-4, energy 1.20e-6, scaled KKT 7.24e-7, source 8.57e-5, component RMS 2.95e-5. `cd tests && pytest -q test_joint_nnls.py`: 1 passed with forced corrections on 65+5 variables.
