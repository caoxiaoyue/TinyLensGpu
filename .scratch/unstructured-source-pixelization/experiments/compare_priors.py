"""Ticket 12. Paired FP64 comparisons of first-order source priors."""

import jax
import jax.numpy as jnp
import numpy as np

from calibrate_areas import brightness, samples
from TinyLensGpu.ObservationModel import PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import EPL, PhysicalModel
from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel
from TinyLensGpu.utils.inversion.graph_energy import graph_precision
from TinyLensGpu.utils.inversion.mls_energy import mls_precision
from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid

METHODS = {"mls": mls_precision, "graph": graph_precision}
DAMPING = (1e-5, 1e-3, 1e-1)


def report(*values):
    print(*(f"{v:.8g}" if isinstance(v, (float, np.floating)) else v for v in values))


def analytic():
    print("side layout area method x field checker x_cell field_cell")
    config = UnstructuredConfig(max_reg_neighbors=128, reg_bandwidth_scale=8)

    @jax.jit
    def energies(grid, fields):
        def measure(build):
            prior = build(grid, config)
            diagonal = config.first_order_damping * grid.areas / grid.areas.sum()
            return jax.vmap(lambda f: f @ (prior.apply(f) - diagonal * f))(fields)

        return jnp.stack([measure(build) for build in METHODS.values()])

    for side in (8, 16, 32):
        for refinement, layout in enumerate(("duplicate", "uniform", "4:1", "9:1")):
            nodes = samples(side, refinement)
            x, y = nodes.T
            checker = (-1.0) ** (np.floor(x * side) + np.floor(y * side))
            fields = np.stack([x, brightness(x, y), checker])
            grid = UnstructuredGrid(jnp.asarray(nodes)).with_areas(config)
            assert grid.valid
            # Split the area between copies of a repeated cell.
            cells = 1 / (side**2 * np.where(x < 0.5, 1, refinement**2 or 2))
            kde = np.asarray(energies(grid, fields))
            exact = np.asarray(
                energies(UnstructuredGrid(grid.nodes, jnp.asarray(cells)), fields)
            )
            assert np.isfinite([kde, exact]).all()
            if layout == "uniform":
                np.testing.assert_allclose(exact[:, 0], 1, atol=1e-3)
            for method, row, control in zip(METHODS, kde, exact):
                report(
                    side, layout, float(grid.areas.sum()), method, *row, *control[:2]
                )


def spectra():
    print("layout method damping nulls low min max condition logdet")
    patch = samples(6, 1)
    for layout, gap in (("distinct", None), ("near", 1e-6), ("coincident", 0)):
        nodes = np.vstack([patch, patch + [3, 0]])
        if gap is not None:
            nodes = np.vstack([nodes, patch[0] + [gap, 0]])
        grid = UnstructuredGrid(jnp.asarray(nodes)).with_areas(
            UnstructuredConfig(reg_bandwidth_scale=3)
        )
        assert grid.valid
        for method, build in METHODS.items():
            for damping in DAMPING:
                config = UnstructuredConfig(
                    first_order_method=method,
                    first_order_damping=damping,
                    reg_bandwidth_scale=3,
                )
                matrix = np.asarray(build(grid, config).matrix())
                anchor = np.diag(damping * grid.areas / grid.areas.sum())
                raw = np.linalg.eigvalsh(matrix - anchor)
                eig = np.linalg.eigvalsh(matrix)
                assert eig[0] > 0
                nulls = (raw < 1e-12 * raw[-1]).sum()
                low = (raw < 1e-4 * raw[-1]).sum()
                assert nulls >= 2
                report(
                    layout,
                    method,
                    damping,
                    nulls,
                    low,
                    eig[0],
                    eig[-1],
                    eig[-1] / eig[0],
                    np.log(eig).sum(),
                )


def source_field(x, y):
    return np.exp(
        -((x - 0.09) ** 2 + (y + 0.04) ** 2) / (2 * 0.13**2)
    ) + 0.7 * np.exp(-((x + 0.12) ** 2 + (y - 0.08) ** 2) / (2 * 0.055**2))


def fits():
    print(
        "side seed method damping location d_radius d_slope edge native_rms map_rms image_rms_sigma logdet_R logdet_A logZ"
    )
    radius, slope = 0.55, 2.0
    pixel, sigma, strength = 0.07, 0.025, 10.0
    y, x = (np.indices((24, 24)) - 11.5) * pixel
    scale = 1 - (radius / np.hypot(x, y)) ** (slope - 1)
    clean = source_field(scale * x, scale * y)
    v, u = (np.indices((32, 32)) - 15.5) * 0.02
    offsets = np.arange(-8, 9)
    trials = np.array(
        [[radius + i * 0.002, slope + j * 0.025] for i in offsets for j in offsets]
    )
    center = len(trials) // 2
    for side in (12, 18):
        jitter = np.random.default_rng(12).uniform(-0.2, 0.2, (side**2, 2))
        nodes = 1.1 * (samples(side, 1) - 0.5 + jitter / side)
        truth = source_field(*nodes.T)
        grid = UnstructuredGrid(jnp.asarray(nodes)).with_areas(
            UnstructuredConfig(reg_bandwidth_scale=8, max_reg_neighbors=128)
        )
        assert grid.valid
        for seed in (41, 42):
            data = clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)
            for method, build in METHODS.items():
                for damping in DAMPING:
                    config = UnstructuredConfig(
                        first_order_method=method,
                        first_order_damping=damping,
                        reg_bandwidth_scale=8,
                        max_reg_neighbors=128,
                        max_neighbors=256,
                    )
                    source = PixelizedSourceModel(
                        source_grid_type="unstructured",
                        n_nodes=len(nodes),
                        unstructured_config=config,
                        regularization_type="first-order",
                        log_lambda_reg=np.log(strength),
                    )
                    mass = EPL(radius, slope, 0.0, 0.0, 0.0, 0.0)
                    mass.theta_E.to_dynamic()
                    mass.gamma.to_dynamic()
                    model = PixelizedImageProbModel(
                        data,
                        np.full_like(data, sigma),
                        np.ones((1, 1)),
                        pixel,
                        PhysicalModel(lens_mass=[mass], source_light=[source]),
                        fixed_source_grid=grid,
                        nsub=1,
                        solver_type="cholesky",
                    )
                    evaluate = jax.jit(model.evaluate_with_evidence_terms)
                    results = [evaluate(jnp.asarray(p)) for p in trials]
                    assert all(bool(t.evidence_valid) for _, t in results)
                    best = np.argmax([float(r.log_evidence) for r, _ in results])
                    eig = np.linalg.eigvalsh(
                        strength * np.asarray(build(grid, config).matrix())
                    )
                    assert eig[0] > 0
                    for label, index in (("truth", center), ("best", best)):
                        result, terms = results[index]
                        np.testing.assert_allclose(
                            result.source_grid.nodes, nodes, atol=1e-12
                        )
                        np.testing.assert_allclose(
                            terms.scaled_prior_logdet,
                            np.log(eig).sum(),
                            atol=1e-6,
                            rtol=0,
                        )
                        residual = (
                            np.asarray(result.model_image).reshape(data.shape) - data
                        ) / sigma
                        error = np.asarray(result.source_pixels) - truth
                        field, valid = result.evaluate_source(u, v)
                        assert np.all(valid)
                        map_error = np.asarray(field) - source_field(u, v)
                        edge = int(
                            0 in divmod(index, len(offsets))
                            or len(offsets) - 1 in divmod(index, len(offsets))
                        )
                        report(
                            side,
                            seed,
                            method,
                            damping,
                            label,
                            *(trials[index] - trials[center]),
                            edge,
                            np.sqrt(np.mean(error**2)),
                            np.sqrt(np.mean(map_error**2)),
                            np.sqrt(np.mean(residual**2)),
                            float(terms.scaled_prior_logdet),
                            float(terms.scaled_curvature_logdet),
                            float(result.log_evidence),
                        )


if __name__ == "__main__":
    with jax.experimental.enable_x64():
        analytic()
        spectra()
        fits()
