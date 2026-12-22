# 03: Robust corrections and explicit solve failures

**What to build:** Recover difficult joint fits without changing the model, and distinguish an invalid solution from a successful reconstruction.

**Blocked by:** 02: First explicit block-Schur joint fit

**Status:** ready-for-agent
**State:** open

- [ ] All nine difficult cases pass the predeclared FP64 checks without dropping bases, increasing priors or relaxing tolerances.
- [ ] Exercise residual refinement, pivot safeguards and conservative direct corrections on difficult inputs. Verify finiteness, primal and dual feasibility, complementarity and gap over all variables.
- [ ] An unrecoverable case exposes invalid status and actionable diagnostics; neither public evaluation path silently changes algorithms or returns an apparently valid fit.
