"""Fixed imaging geometry and full dense curvature for device L-BFGS."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr

from TinyLensGpu.ForwardSimulation.LensImage._compact_psf import response_matrix
from TinyLensGpu.utils.lensing.mapping import lens_mapping_operator_from
from TinyLensGpu.utils.lensing.mixture_cdf import MixtureCDFGrid

# Limit optional image-space caches independently of the dense joint factor.
_MAX_METRIC_BYTES = 256 << 20
_MAX_PSF_STENCIL_BYTES = 64 << 20
# A typical 4 x 4 Hermite footprint on J0946 uses about 39 distinct
# coefficients per native pixel. Wider stencils use the dense product.
_CSR_ENTRIES_PER_PIXEL = 48


def _fixed_convolution(response):
    """Gather the nonzero PSF taps in each row of P and of its transpose."""

    def stencil(matrix):
        row, col = np.nonzero(matrix)
        counts = np.bincount(row, minlength=len(matrix))
        offset = np.arange(row.size) - (np.cumsum(counts) - counts)[row]
        indices = np.zeros((len(matrix), counts.max()), dtype=np.int32)
        weights = np.zeros(indices.shape, dtype=matrix.dtype)
        indices[row, offset] = col
        weights[row, offset] = matrix[row, col]
        indices, weights = jnp.asarray(indices), jnp.asarray(weights)
        return lambda x: (x[indices] * weights).sum(axis=1)

    # Using the transpose stencil avoids a highly contended scatter for
    # the image gradient. Neither the physical PSF nor its crop is changed.
    apply, adjoint = stencil(response), stencil(response.T)
    convolve = jax.custom_vjp(apply)
    convolve.defvjp(lambda x: (apply(x), None), lambda _, y: (adjoint(y),))
    return convolve


def _fixed_cdf(axis):
    """Tabulate a frozen Gaussian mixture for repeated Float64 ray tracing.

    In each interval the expansion point is at most sigma/256 away.
    Degree seven then resolves both the CDF and its derivative to roundoff
    for the fitted mixtures. Keep the original linear continuation outside
    the box, including its derivative exactly at each edge. Extremely narrow
    kernels would require large tables, so evaluate those directly.
    """
    sigma = float(axis.width)
    if not 128 / (1 << 16) <= sigma <= 1:
        return axis.forward
    size = 1 << max(0, math.ceil(math.log2(128 / sigma)))
    if size * axis.centers.size > 1 << 20:
        return axis.forward
    centers, low, weights = (
        np.asarray(a, dtype=np.float64)
        for a in (axis.centers, axis.low, axis.coefficients)
    )
    midpoints = (np.arange(size) + 0.5) / size
    z = (midpoints[:, None] - centers) / sigma
    coefficients = [(ndtr(z) - low) @ weights]
    # Successive Gaussian derivatives from the Hermite recurrence.
    previous = 0.0
    derivative = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    for k in range(1, 8):
        coefficients.append(
            (derivative @ weights) / (math.factorial(k) * (size * sigma) ** k)
        )
        previous, derivative = derivative, -z * derivative - (k - 1) * previous
    table = jnp.asarray(np.stack(coefficients))

    def forward(position):
        u = (position - axis.lower) / (axis.upper - axis.lower)
        scaled = jnp.clip(u, 0.0, 1.0) * size
        index = jnp.minimum(scaled.astype(jnp.int32), size - 1)
        delta = scaled - (index + 0.5)
        value = table[-1, index]
        for k in range(6, -1, -1):
            value = value * delta + table[k, index]
        adaptive = jnp.where(u <= 0, 0.0, jnp.where(u >= 1, 1.0, value))
        return u + axis.fraction * (adaptive - u)

    return forward


def _interpolate(values, weights, indices, copies):
    """Distribute the reverse scatter over replicas near dense caustics."""
    if jax.default_backend() == "gpu":
        # Rays that share a stencil can otherwise serialize their atomic
        # updates. The transpose of tile sums the copies into one gradient.
        offset = jnp.arange(len(weights), dtype=jnp.int32) % copies * values.size
        indices = indices + offset[:, None]
        values = jnp.tile(values, copies)
    return (weights * values[indices]).sum(axis=1)


def _gram(native, precision):
    """Compute X W X.T including all source/potential cross terms.

    Only X (the pre-PSF stencil) is sparse. On CUDA the two CSR products
    cost much less than dense GEMMs. The fixed storage is an optimization,
    never a truncation criterion. Keep a dense path for larger stencils.
    """
    n, pixels = native.shape

    def dense():
        return (native @ precision) @ native.T

    capacity = _CSR_ENTRIES_PER_PIXEL * pixels
    if n <= _CSR_ENTRIES_PER_PIXEL or not hasattr(
        jax.devices()[0], "compute_capability"
    ):
        return dense()

    from jax.experimental.sparse import CSR

    count = jnp.count_nonzero(native).astype(jnp.int32)

    def compressed():
        # JAX CSR.fromdense requires exactly nse nonzeros. Extra rows fill
        # the unused capacity and never enter either physical product.
        padding = jnp.arange(capacity, dtype=jnp.int32) < capacity - count
        padded = jnp.concatenate(
            (native, padding.reshape(-1, pixels).astype(native.dtype))
        )
        matrix = CSR.fromdense(padded, nse=capacity)
        return (matrix @ (matrix @ precision)[:n].T)[:n]

    return jax.lax.cond(count > capacity, dense, compressed)


class _Response:
    """Project the emitting subpixels only. PSF and fit masks remain distinct."""

    def __init__(self, problem):
        self.problem = problem
        renderer = problem.renderer
        active = renderer._support_indices
        parents = renderer.agg_segment_ids
        parents = active if parents is None else parents[active]
        slots, inverse = np.unique(np.asarray(parents), return_inverse=True)
        self.slots = jnp.asarray(slots, dtype=jnp.int32)
        self.parents = jnp.asarray(inverse, dtype=jnp.int32)
        self.groups = None
        if len(active) == len(slots) * renderer.nsub**2:
            order = np.argsort(inverse, kind="stable").reshape(len(slots), -1)
            self.groups = jnp.asarray(order, dtype=jnp.int32)
        self.beta_x, self.beta_y = (axis[active] for axis in problem.macro_mapping)
        self.stencil = renderer.source_grid.stencil
        grid = renderer.source_grid
        if isinstance(grid, MixtureCDFGrid) and problem.dtype == jnp.float64:
            x_map, y_map = _fixed_cdf(grid.x_map), _fixed_cdf(grid.y_map)

            def stencil(x, y, *, interpolation):
                uv = jnp.stack((x_map(x), y_map(y)), axis=1)
                return lens_mapping_operator_from(
                    uv,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    renderer.source_n,
                    interpolation=interpolation,
                )

            self.stencil = stencil

        grid = renderer.potential_grid
        neighbors = grid.derivative_indices[grid.interpolation_indices, 1:]
        self.potential_indices = neighbors.reshape(len(active), -1) + problem.n_source
        self.potential_weights = grid.interpolation_weights / (2 * grid.spacing)
        self.reference = jax.jit(
            lambda x: self._native(x, problem.reference_interpolation)
        )
        self.current = (
            self.reference
            if problem.reference_interpolation == renderer.source_interpolation
            else jax.jit(lambda x: self._native(x, renderer.source_interpolation))
        )
        self._convolve = self._fft
        with jax.experimental.enable_x64(True):
            self.gram = self._build_gram()

    def forward(self, values):
        """Current Hermite image used for the optimizer's autodiff objective."""
        p = self.problem
        r = p.renderer
        source, potential = p._joint(values)
        grid = r.potential_grid
        dx, dy, _ = grid.derivatives(potential)
        ax, ay = (
            _interpolate(d, grid.interpolation_weights, grid.interpolation_indices, 16)
            for d in (dx, dy)
        )
        weights, indices, _ = self.stencil(
            self.beta_x - ax, self.beta_y - ay, interpolation=r.source_interpolation
        )
        rays = _interpolate(source, weights, indices, 32)
        if self.groups is not None:
            brightness = rays[self.groups].mean(axis=1)
        else:
            brightness = jnp.zeros(len(self.slots), p.dtype).at[self.parents].add(rays)
            brightness /= r.nsub**2
        return self._convolve(brightness)

    def _fft(self, brightness):
        psf = self.problem.renderer.psf_response
        rendered = (
            jnp.zeros(psf.n_render, brightness.dtype)
            .at[self.slots]
            .set(brightness, indices_are_sorted=True, unique_indices=True)
        )
        return psf.forward(rendered)

    def _native(self, values, interpolation):
        """Transpose of the image Jacobian before convolution and weighting."""
        p = self.problem
        active = p.renderer._support_indices
        mapping, gx, gy = p._linearize(values, interpolation)
        # beta = beta_macro - grad(psi). Centered differences at each
        # interpolated core node use neighbors ordered (-x, +x, -y, +y).
        signed = jnp.stack((gx[active], -gx[active], gy[active], -gy[active]), axis=1)
        potential = self.potential_weights[:, :, None] * signed[:, None, :]
        matrix = jnp.zeros((p.n_joint, len(self.slots)), p.dtype)
        columns = self.parents[:, None]
        matrix = matrix.at[mapping.indices[active], columns].add(
            mapping.weights[active]
        )
        matrix = matrix.at[self.potential_indices, columns].add(
            potential.reshape(self.potential_indices.shape)
        )
        return matrix / p.renderer.nsub**2

    def _build_gram(self):
        """Cache the fixed PSF/noise metric or project individual columns."""
        p = self.problem
        r = p.renderer
        psf = r.psf_response
        pixels = len(self.slots)
        if 8 * pixels * max(r.n_active, pixels) > _MAX_METRIC_BYTES:
            # Avoid a quadratic image-space allocation on large cutouts.
            def project(column):
                full = (
                    jnp.zeros(psf.n_render, p.dtype)
                    .at[self.slots]
                    .set(column, indices_are_sorted=True, unique_indices=True)
                )
                return psf.forward(full) / p.noise_active

            @jax.jit
            def gram(native):
                design = jax.lax.map(project, native).astype(jnp.float64)
                return design @ design.T

            return gram

        response = response_matrix(
            psf.kernel,
            psf.image_shape,
            np.asarray(r.flat_indices),
            np.asarray(psf.render_indices)[np.asarray(self.slots)],
        )
        # Each row or column has at most one entry per kernel tap. Bound
        # storage for both index/weight tables before constructing them.
        entries = (r.n_active + pixels) * np.count_nonzero(np.asarray(psf.kernel))
        if entries * (4 + response.itemsize) <= _MAX_PSF_STENCIL_BYTES:
            self._convolve = _fixed_convolution(response)
        weighted = jnp.asarray(response, dtype=jnp.float64) / p.noise_active[:, None]
        precision = weighted.T @ weighted
        multiply = jax.jit(_gram)
        return lambda native: multiply(native.astype(jnp.float64), precision)
