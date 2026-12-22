# 18: Isolated installation and final regression verification

**What to build:** Confirm a clean installation can run the documented workflow and provide a traceable final acceptance record for the parent specification.

**Blocked by:** 17: User guide, algorithm note and qualification reports

**Status:** ready-for-agent
**State:** resolved

- [x] Build and install distribution artifacts in isolation without disposable experiment files. Verify CUDA sources ship, lazy compilation and cache reuse work, and import and compatible CPU operation do not require CUDA.
- [x] Exercise installed scoring, reconstruction, batched differentiation and sampling; compare scalar and batched gradients on smooth branches. Run relevant core, example and benchmark suites in separate processes and check unaffected workflows.
- [x] Map every specification requirement to verification evidence, commands, environment and outcomes. Report unresolved gaps explicitly rather than treating historical prototype results as release evidence.

## Comments

- Claimed after e5ba014. Initial combined core run: 171 passed, six failures (solver switching on cached models and assertions expecting no joint diagnostics).
- Initialized static helpers lazily and checked diagnostics by selected route. All 15 affected tests passed, then 178 core tests and 14 example regressions passed. `bash benchmarks/joint/verify_install.sh`: both artifacts installed, CPU 3, GPU 8 and repeat 1 passed with unchanged cache. Installed batch.py passed 1/4/8/16. Additional compatibility run: 107 passed, one FP32 multiband failure reproduced identically at 9f7a697; all 37 multiband tests passed with x64. See docs/validation/joint-release.md for commands, limits and requirement map.
