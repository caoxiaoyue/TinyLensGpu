# Regularize scattered source nodes by physical area

Apply [metric energy regularization](0005-normalize-source-regularization-energy-by-source-scale.md)
to [unstructured source pixelization](0007-support-unstructured-source-pixelization.md).
Changing the density of source nodes should refine the approximation of a
given physical prior. Counting nodes equally can give densely sampled
regions disproportionate influence.

## Energy and null modes

Support zeroth and first order initially, with first order as the default.
Defer second order pending a validated scattered-node derivative operator.
For positive node areas Aᵢ and intensities sᵢ, define the unweighted
zeroth-order energy as Σ Aᵢ sᵢ² / Σ Aᵢ. Target the area integral of the
squared physical brightness gradient for the first-order term.

Add a weak, dimensionless multiple of the zeroth-order energy to the
first-order term. This constrains constant modes even on disconnected
components without selecting boundary nodes. Its strength affects the
prior and evidence and needs calibration. Include it in the prior
precision and normalization in both backends.

Keep regularization neighborhoods and interpolation neighborhoods
independently configurable in physical support and storage capacity.
Share the sparse search machinery. Preserve both forms of
[luminosity weighting](0006-weight-source-derivative-energies-by-geometric-mean-luminosity-priors.md),
defaulting to derivative weighting. Retain the existing brightness
envelopes and `adaptive_reg_rho` independently of placement weights.

## Decisions that require numerical evidence

Evaluate smooth kernel density estimates of node area, including edge
effects, coincident nodes and strong density contrasts. Compare integrated
MLS gradient energy against a weighted graph Laplacian. Check convergence
on known brightness fields, spurious low-energy modes, reconstruction,
lens parameter bias and GPU cost before selecting a default discretization.
The aggregation of luminosity weights on multi-node derivative stencils
also remains open.

Under uniform source-plane rescaling, verify that areas scale quadratically
and that interpolation weights, both energies, the prior precision and its
log determinant remain invariant at fixed strengths and corresponding
brightness values. Use dimensionless stabilization. Test lens inference
separately because scale invariance alone cannot establish unbiased recovery.
