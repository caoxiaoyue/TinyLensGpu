"""Optional direct PSF matrix for a fixed kernel and modest masked cutouts.

For these DR1 masks it is faster to multiply one constant response matrix
(and its transpose in the backward pass) than to FFT every source column.
Storage grows as n_fit * n_emitting, and the crossover is
specific to the mask, number of source pixels, device and kernel.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


@jax.custom_jvp
def _gram(weighted):
    """Symmetric product for the larger, GPU-resident design matrices."""
    from TinyLensGpu.utils.fast_nnls.gpu import symmetric_product

    return symmetric_product(weighted.T)


@_gram.defjvp
@jax.default_matmul_precision("highest")
def _gram_jvp(primals, tangents):
    (a,), (da,) = primals, tangents
    half = da.T @ a
    return _gram(a), half + half.T


def _weighted_gram(weighted, *, opts):
    return weighted.T @ weighted if opts.backend == "jax" else _gram(weighted)


def response_matrix(kernel, image_shape, fit, emitting):
    """Exact discrete 'same' convolution cropped to two sets of flat pixels."""
    k = np.asarray(kernel)
    fy, fx = np.unravel_index(fit, image_shape)
    ey, ex = np.unravel_index(emitting, image_shape)
    kh, kw = k.shape
    p = np.empty((len(fy), len(ey)), dtype=k.dtype)
    # Bound temporary integer arrays independently of the output footprint.
    for row in range(0, len(fy), 256):
        idx = slice(row, row + 256)
        y = fy[idx, None] - ey + (kh - 1) // 2
        x = fx[idx, None] - ex + (kw - 1) // 2
        valid = (y >= 0) & (y < kh) & (x >= 0) & (x < kw)
        p[idx] = np.where(valid, k[y.clip(0, kh - 1), x.clip(0, kw - 1)], 0)
    return p


class CompactPSF(NamedTuple):
    active: jax.Array
    parents: jax.Array
    matrix: jax.Array
    coords: tuple

    @classmethod
    def prepare(cls, sim, max_bytes=64 << 20):
        response = sim.psf_response
        active = np.flatnonzero(np.asarray(sim._render_support_sub))
        parents = response.render_parents
        if parents is None:
            parents = np.arange(response.n_render)
        slots, index = np.unique(np.asarray(parents)[active], return_inverse=True)
        emitting = np.asarray(response.render_indices)[slots]
        # Bound persistent storage before allocating the dense response.
        if (
            len(emitting) * len(sim.flat_indices) * response.kernel.dtype.itemsize
            > max_bytes
        ):
            return None
        matrix = response_matrix(
            response.kernel,
            response.image_shape,
            np.asarray(sim.flat_indices),
            emitting,
        )
        rows = jnp.asarray(active, dtype=jnp.int32)
        coords = tuple(axis[rows] for axis in sim._render_coords)
        return cls(
            rows, jnp.asarray(index, dtype=jnp.int32), jnp.asarray(matrix), coords
        )

    @jax.default_matmul_precision("highest")
    def design(self, model, bbox):
        sim = model.sim_obj
        stencil = None
        if model._adapt_brightness is not None:
            # The adaptive prior still needs the original render-ray order.
            stencil = sim.source_stencil(bbox)
            weights, indices = stencil[0][self.active], stencil[1][self.active]
        else:
            # Geometry was constructed with the *full* original grid seeds.
            # Drop only rays whose render weights were masked identically zero.
            x, y = sim.phys_model.deflection(x=self.coords[0], y=self.coords[1])
            grid = sim.grid_builder(bbox, sim.ray_trace_seed)
            weights, indices, _ = grid.stencil(
                x,
                y,
                interpolation=getattr(sim.source_model, "interpolation", "bilinear"),
            )
        shape = (self.matrix.shape[1], sim.n_source_pixels)
        ordered = model._ordered_projection
        if (ordered is not None and not jax.config.jax_disable_jit
                and weights.dtype == jnp.float32 and indices.dtype == jnp.int32
                and weights.shape[1] == 4):
            design = ordered(weights, indices)
        else:
            native = (
                jnp.zeros(shape, weights.dtype)
                .at[self.parents[:, None], indices]
                .add(weights / sim.nsub**2, mode='drop')
            )
            design = self.matrix @ native
        if sim.has_lens_light:
            design = jnp.concatenate((design, sim.build_lens_light_matrix()), axis=1)
        if (
            not model._joint_requested
            and 1800 <= design.shape[1] <= 8192
            and design.dtype == jnp.float32
            and model.noise_1d.dtype == jnp.float32
        ):
            weighted = design / model.noise_1d[:, None]
            rhs = weighted.T @ (model.data_1d / model.noise_1d)
            gram = model.fast_nnls_options.dispatch(_weighted_gram, weighted, size=design.shape[1])
            return design, gram, rhs, stencil
        return *model._normal_terms(design), stencil
