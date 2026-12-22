# 17: User guide, algorithm note and qualification reports

**What to build:** Enable users to choose, reproduce and interpret the supported solver and distinguish measured performance from prototype observations.

**Blocked by:** 12: First-order joint score and reconstruction derivatives; 14: Full numerical stress qualification; 15: Matched full-likelihood performance qualification; 16: End-to-end MGE example and Nautilus sampling

**Status:** ready-for-agent
**State:** open

- [ ] Document selection and compatibility, dimensions, hardware, explicit precision choices, host compensation, diagnostics and failure handling with a runnable example.
- [ ] Explain whitening with original bounds, coupled active-set updates, full determinant, projection, first-order derivatives and branch limits. Distinguish the existing score from exact truncated-Gaussian marginalization.
- [ ] Publish numerical, timing and sampling evidence with configuration-specific limits, commands and regenerable inputs. Check links and reproduction instructions without disposable experiment dependencies.
