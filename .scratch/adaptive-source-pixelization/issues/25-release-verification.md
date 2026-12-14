# 25: Deliver the MixCDF example, migration guide and final verification

**What to build:** Enable users to run the new model, interpret the scientific trade-offs and reproduce an earlier fit using the published guidance.

**Blocked by:** 24 Switch the scientific defaults and migrate callers

**Status:** ready-for-agent
**State:** resolved

- [x] Deliver a runnable bilinear MixCDF example with four subpixels per axis, first-order metric energy and derivative weighting. Explain how to vary grid update, reference projection and image integration independently.
- [x] Update user and API guidance with changed defaults, explicit historical replay, strength calibration and migration checks.
- [x] Retain the mathematical rationale, prior trade-offs, grid geometry, slope investigations and final qualification reports with reproducible inputs and commands. Distinguish prototype findings from the delivered model.
- [x] Verify the integrated release in an isolated checkout without disposable prototypes. Run relevant core, example and benchmark suites separately and record results and remaining limitations.

## Comments

Claimed by `t3/adaptive-source-pixelization` at integration `0ab3997`.

Delivered through `d20d668d4517c1634b689a44fca752b440298671` on `t3/adaptive-source-pixelization`.
The [guide](../../../docs/guides/adaptive-source.md) covers the
[example](../../../examples/pix_src_demo/mixcdf.py), independent controls,
strength calibration and historical replay. The [release record](../../../docs/validation/adaptive-source-release.md)
maps the specification phases to retained evidence and gives the exact
archive, environment, import checks, commands and outcomes.

On RTX 3090 devices the isolated `159e282` archive passed 374/377 core,
156/157 example and 7/7 benchmark cases. The focused `7e92894` archive
passed 120 core, one example and seven benchmark checks after correcting
dense GPU precision and allowing measured projection roundoff. The CLI and
all five guide variations ran successfully. Archive `a471fe8` passed the
critical-line regression and 16 example checks after deferring pyplot.
Rerun counts overlap. All initial failures passed on rerun. Full-suite,
large simulation and timing sweeps were outside this release selection.
The prior studies retain their own configurations and limits.

Integration `0ab3997` was already included at final merge. Checked all
24 prerequisite records and the spec phases. Parent acceptance remains
with the coordinator.
