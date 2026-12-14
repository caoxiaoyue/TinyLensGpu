# 24: Switch the scientific defaults and migrate callers

**What to build:** Make first-order metric energy and derivative weighting the consistent defaults after qualification, preserving the explicit historical model.

**Blocked by:** 20 Use physical source coordinates in potential correction, 21 Preserve source model choices across stages and exports, 22 Measure GPU cost, scaling and numerical stability, 23 Measure slope recovery and resolution drift in paired simulations

**Status:** ready-for-agent
**State:** claimed

- [ ] Verify omitted settings select the new defaults consistently in public models, examples and pipelines. Keep uniform sampling, disabled luminosity weighting, asinh, bilinear interpolation and library image integration defaults.
- [ ] Review each in-scope example and pipeline, pin historical reproduction settings and document intentional migrations. Preserve explicit order, fixed-box and strength choices.
- [ ] Replay the old uniform pixel-unit second-order node-weighted configuration with its original observing and boundary conventions.
- [ ] Check fresh and previously recorded configurations across backends and downstream stages without caller-specific fallbacks.

## Comments

Claimed by t3/ticket-24-adaptive-pixelization at integration f9ff2de.
