# MixCDF and ray-guided transformed uniform grids

Comparison of TinyLensGpu `4da4711`, [Enzi et al. (2026), v1](https://arxiv.org/pdf/2606.30620v1), and the authors' [Herculens implementation](https://github.com/CKrawczyk/RTU-grid-herculens/blob/004b62449dec2fb3c09da06357558363f65d49cf/LensImageRTUGrid.py). This is a method comparison, not a performance benchmark.

## Shared coordinates

Both evaluate brightness as `S(beta) = S_grid(g_x(beta_x), g_y(beta_y))` on a uniform computational grid. Physical nodes are quantiles of the fitted marginal maps. The maps can move with the lens while the number of coefficients stays fixed. Neither construction removes dependence between axes: a diagonal arc can still leave many empty cells. See §§2.2, 6.1, [ADR 0004](../adr/0004-use-separable-mixture-cdf-source-pixelization.md) and [MixtureCDFGrid.stencil](../../TinyLensGpu/utils/lensing/mixture_cdf.py).

## How the maps differ

- RTU (§§2.2, 3.1, Appendix C) uses equally weighted native pixel centers inside an arc mask. It standardizes positions, sorts each marginal, fits a quantile polynomial at Chebyshev nodes and approximates its inverse with a cubic spline. The slope weights in the fit are not ray weights. Section 6.3 discusses optional ray weights, available as `rtu_mesh_weights` but not used in the paper. See [transform fitting](https://github.com/CKrawczyk/RTU-grid-herculens/blob/004b62449dec2fb3c09da06357558363f65d49cf/LensImageRTUGrid.py#L211-L259) and [rendering](https://github.com/CKrawczyk/RTU-grid-herculens/blob/004b62449dec2fb3c09da06357558363f65d49cf/LensImageRTUGrid.py#L477-L530).
- TinyLensGpu's [MixtureCDFConfig and MarginalCDF](../../TinyLensGpu/utils/lensing/mixture_cdf.py) distribute each seed pixel's default `max(S/N - 2, 0)^2` across its subrays. Each axis softly deposits mass onto 24 centers and mixes truncated Gaussian CDFs (85%) with a uniform CDF (15%) on the normalized extent. The normalized derivative is thus at least 0.15 in the interior. With no positive weight the grid is uniform on that extent. Forward evaluation uses the analytic CDF; physical nodes use bisection with implicit differentiation. [The guide](../guides/adaptive-source.md) describes freezing both axes and maps.

## Prior and inference are separate choices

RTU uses a Fourier Gaussian field in transformed coordinates before a positivity transform (§2.1). Its physical covariance depends on the transformed separation (Appendix B, B5). MixCDF's default [metric energy](../adr/0005-normalize-source-regularization-energy-by-source-scale.md) uses physical spacing and integration area; brightness weighting of penalties is [independent](../guides/adaptive-source.md). The paper's SVI/ELBO comparison (§§4–5) is against its own uniform grid, not TinyLensGpu. To isolate placement, hold the prior, solver, data, ray sampling and source size fixed and compare equal versus excess-SNR ray weights separately from the CDF estimator.
