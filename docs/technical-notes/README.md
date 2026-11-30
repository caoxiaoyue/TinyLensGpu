# Technical notes

This directory collects reusable engineering and modeling experience that does
not belong to a user guide, an architecture decision record, or a single-run
validation report. Notes may cover code implementation, numerical algorithms,
solver behavior, and practical lens-modeling choices.

## Notes

- [PNPG joint inversion and implicit derivatives](pnpg-joint-pixel-source.md)
- [Historical scalar-step solver experiments](fista-joint-pixel-source-mge.md)
- [GPU-memory study for the joint pixel-source + MGE operator backend](joint-pixel-source-mge-operator-memory.md)
- [Point-source image-position solver performance study](point-source-position-solver-performance.md)
- [Fixed pixelized-source grids and source-bbox boundary behavior](fixed-pixelized-source-grid-and-bbox-boundaries.md)
- [Untruncated SIS subhalo perturbers: a degeneracy with the main lens](untruncated-sis-subhalo-perturber-degeneracy.md)
- [FastSLQ and ChromaticOverlap Bayesian evidence acceleration](fast-slq-and-chromatic-overlap-evidence.md)
