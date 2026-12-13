# 20: Use physical source coordinates in potential correction

**What to build:** Carry the selected source grid and regularization into supported potential-correction workflows.

**Blocked by:** 19 Verify operator gradients, cache reuse and batched inference

**Status:** ready-for-agent
**State:** claimed

- [ ] Compare physical source gradients on non-uniform axes against analytic fields and finite differences, including the coordinate-map derivative.
- [ ] Verify the downstream correction uses the upstream physical brightness, map and prior for applicable fixed and dynamic workflows.
- [ ] Check correction predictions and recovered perturbations against matched small-system references while retaining the historical uniform case.

## Comments

Claimed by t3/implement-potential-correction at f274ce8. Ticket and spec verification seams are physical renderer gradients (coordinate response), upstream image model (brightness and precision), and public correction fits (predictions and perturbations). Small systems do not qualify GPU scaling.
