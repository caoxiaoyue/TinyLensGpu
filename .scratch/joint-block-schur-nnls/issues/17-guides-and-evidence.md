# 17: User guide, algorithm note and qualification reports

**What to build:** Enable users to choose, reproduce and interpret the supported solver and distinguish measured performance from prototype observations.

**Blocked by:** 12: First-order joint score and reconstruction derivatives; 14: Full numerical stress qualification; 15: Matched full-likelihood performance qualification; 16: End-to-end MGE example and Nautilus sampling

**Status:** ready-for-agent
**State:** resolved

- [x] Document selection and compatibility, dimensions, hardware, explicit precision choices, host compensation, diagnostics and failure handling with a runnable example.
- [x] Explain whitening with original bounds, coupled active-set updates, full determinant, projection, first-order derivatives and branch limits. Distinguish the existing score from exact truncated-Gaussian marginalization.
- [x] Publish numerical, timing and sampling evidence with configuration-specific limits, commands and regenerable inputs. Check links and reproduction instructions without disposable experiment dependencies.

## Comments

- Claimed on main after 88d4b49.
- docs/guides/joint-nnls.md and docs/validation/joint-nnls.md: checked all local links and GPU mock regeneration in a fresh directory (six input arrays identical). Second 51,712-row run after scoring change matched every saved field. Example ran from copied Python files. Core compatibility failures found during pre-release run are tracked in 18.
