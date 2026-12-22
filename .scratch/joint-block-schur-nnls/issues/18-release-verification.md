# 18: Isolated installation and final regression verification

**What to build:** Confirm a clean installation can run the documented workflow and provide a traceable final acceptance record for the parent specification.

**Blocked by:** 17: User guide, algorithm note and qualification reports

**Status:** ready-for-agent
**State:** open

- [ ] Build and install distribution artifacts in isolation without disposable experiment files. Verify CUDA sources ship, lazy compilation and cache reuse work, and import and compatible CPU operation do not require CUDA.
- [ ] Exercise installed scoring, reconstruction, batched differentiation and sampling; compare scalar and batched gradients on smooth branches. Run relevant core, example and benchmark suites in separate processes and check unaffected workflows.
- [ ] Map every specification requirement to verification evidence, commands, environment and outcomes. Report unresolved gaps explicitly rather than treating historical prototype results as release evidence.
