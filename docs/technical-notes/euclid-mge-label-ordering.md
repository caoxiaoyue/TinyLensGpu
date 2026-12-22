# ECLIPSE C: ordering and transferring two lens-light MGE sets

Research note, 2026-12-22. This is not an implementation decision.

## What the DR1 pipeline does

[ECLIPSE C, Section 4.2](https://arxiv.org/html/2611.15888#S4.SS2) uses two
sets of 20 foreground Gaussians with a common centre and independent shapes.
[Appendix A.6](https://arxiv.org/html/2611.15888#A1.SS6) explicitly chooses
one labelling by requiring `e1(set 1) > e1(set 2)`, where `e1` is
`(1-q)/(1+q) * cos(2 phi)`, not the ellipticity magnitude.

The [Euclid pipeline](https://github.com/PyAutoLabs/euclid_strong_lens_modeling_pipeline/blob/9b1bc4ce63c6c61c5b8b516855f7c375ee77983b/scripts/initial_lens_model.py#L102-L165)
opts into `order_bases=True`. [PyAutoGalaxy's implementation](https://github.com/PyAutoLabs/PyAutoGalaxy/blob/b4946b8a648abe08cc76cd7c7692672f560891b2/autogalaxy/analysis/model_util.py#L288-L300)
adds a strict `ell_comps_1` comparison between adjacent bases. This is a
sampling constraint, not a sort of the fitted amplitudes or posterior medians.

Separately, [the pixelized fit](https://github.com/PyAutoLabs/euclid_strong_lens_modeling_pipeline/blob/9b1bc4ce63c6c61c5b8b516855f7c375ee77983b/scripts/initial_lens_model.py#L675-L722)
uses the first fit's maximum-likelihood lens-light instance. Only geometry
is fixed; Gaussian intensities are solved again alongside the source pixels
([Section 4.5](https://arxiv.org/html/2611.15888#S4.SS5),
[prior table](https://arxiv.org/html/2611.15888#A1.T5)).

The [authors' investigation, Section 7.3](https://github.com/PyAutoLabs/euclid_strong_lens_modeling_pipeline/blob/9b1bc4ce63c6c61c5b8b516855f7c375ee77983b/docs/mge_label_degeneracy.md#L236-L253)
reports a separation of only 0.011 in this component for tile 102007299.
When the separation is comparable to the marginal widths, ordering does not
establish distinct physical identities. This is not a TinyLensGpu measurement.

## Implications for the two Euclid mock pipelines

TinyLensGpu [uses the same cosine component](../../TinyLensGpu/utils/geometry/transforms.py#L29-L31).
Unlike the paper, the [two mock MGE groups](../../examples/pix_src_demo_operator/pipe/euclid_examples/slam_no_perturber/euclid_slam_pipe.py#L554-L576)
also have independent centres. If relabelling a draw, move the entire
`(center_x, center_y, e1, e2)` tuple and any associated amplitude block.
Do not sort individual columns of a posterior independently.

For identical exchangeable group priors, mapping each draw onto its ordered
representative preserves the integral of any permutation-invariant likelihood:
each representative collects the probability of both labellings. Merely
zeroing the likelihood on half the original prior without renormalization
would instead halve the evidence for a continuous, tie-free pair. The local
[Gaussian transform clips to limits](../../TinyLensGpu/Inference/build_prior.py#L232-L261),
so exact ties are possible; use a deterministic secondary key rather than
discarding those samples.

For stage transfer, a single joint maximum-likelihood geometry avoids mixing
the two assignments even if the ordering key separates them poorly. Applying
this also to Lens-Light to Refine-Mass would be a TinyLensGpu extension, not
an additional stage reported in ECLIPSE C.
