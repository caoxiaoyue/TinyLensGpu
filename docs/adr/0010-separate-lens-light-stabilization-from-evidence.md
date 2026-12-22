# Separate lens-light stabilization from evidence scoring

Dense and operator joint inversions default to `lens_light_regularization=1e-3`
instead of the `1e-6` in [ADR 0002](0002-require-unit-amplitude-lens-light-bases.md).
The stronger diagonal penalty stabilizes weakly constrained combinations of
nearly identical lens-light bases, but can change the fitted amplitudes and
source reconstruction. Both blocks are still solved together.

The default `evidence_mode="source_only"` keeps the full image residual but
uses only the source energy and source principal determinants. This avoids
scoring the foreground stabilization as an explicit prior. It still affects
the score through the fitted solution. The operator retains the coupled
preconditioner from [ADR 0001](0001-use-block-schur-for-joint-operator-inversion.md)
in both modes; only `joint` includes the lens Schur determinant.

To reproduce the former defaults, set both `evidence_mode="joint"` and
`lens_light_regularization=1e-6`. Changing only the mode changes the score,
not the solve. Without lens light the two scores coincide.
