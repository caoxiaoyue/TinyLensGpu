"""Physical graph differences on scattered source nodes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from TinyLensGpu.utils.lensing import UnstructuredConfig, UnstructuredGrid


def test_graph_preserves_component_constants_and_anchors_even_isolated_nodes():
    from TinyLensGpu.utils.inversion.graph_energy import graph_precision

    with jax.experimental.enable_x64():
        nodes = jnp.array([[0., 0], [0.1, 0], [3, 0], [3, 0], [9, 0]])
        config = UnstructuredConfig(first_order_method="graph", reg_bandwidth_scale=0.5)
        grid = UnstructuredGrid(nodes).with_areas(config)
        graph = graph_precision(grid, config)
        constants = jnp.array([2., 2, -1, -1, 3])
        np.testing.assert_allclose(graph.differences(constants), 0, atol=1e-12)
        expected = 1e-3 * grid.areas * constants / grid.areas.sum()
        np.testing.assert_allclose(graph.apply(constants), expected, atol=1e-10)
        assert np.linalg.eigvalsh(graph.matrix()).min() > 0


@pytest.mark.parametrize("options", [
    {"first_order_method": "other"},
    *[{"first_order_damping": d} for d in (0, -1, np.inf, np.nan, True)],
])
def test_invalid_candidate_options(options):
    with pytest.raises(ValueError):
        UnstructuredConfig(**options)


def explicit_precision(grid, config):
    from scipy.spatial.distance import cdist

    x, a = map(np.asarray, grid)
    h = config.reg_bandwidth_scale * np.sqrt(np.var(x, axis=0).sum() / len(x))
    distances = cdist(x, x)
    q = distances / h
    measure = a * np.maximum(1 - q, 0)**4 * (1 + 4*q)
    rows = []
    eye = np.eye(len(x))
    for i, row in enumerate(measure):
        moment = np.average(distances[i]**2, weights=row)
        norm = np.sqrt(moment**2 + (0.001*h**2)**2)
        for j in np.flatnonzero(row):
            weight = 2*a[i]*row[j] / (row.sum()*norm)
            rows.append(np.sqrt(weight) * (eye[i] - eye[j]))
    return np.transpose(rows) @ rows + config.first_order_damping*np.diag(a/a.sum())


def test_dense_sis_fit_and_evidence_include_graph_and_damping():
    from TinyLensGpu.ObservationModel import PixelizedImageProbModel
    from TinyLensGpu.PhysicalModel import PhysicalModel, SIS
    from TinyLensGpu.PhysicalModel.LensImage.Pixelized.Light import PixelizedSourceModel

    with jax.experimental.enable_x64():
        anchors = np.array([[0.75, 0], [0, 1.1], [-0.25, 0], [-0.8, -0.6], [0.4, -0.9]])
        config = UnstructuredConfig(first_order_method="graph", first_order_damping=0.002)
        mass = SIS(0.42, 0., 0.)
        source = PixelizedSourceModel(
            source_grid_type="unstructured", n_nodes=len(anchors),
            unstructured_config=config, log_lambda_reg=np.log(2.5),
        )
        data = np.arange(16).reshape(4, 4)/10
        model = PixelizedImageProbModel(
            data, np.full_like(data, 0.2), np.ones((1,1)), 0.4,
            PhysicalModel(lens_mass=[mass], source_light=[source]),
            image_plane_anchors=anchors, nsub=2,
        )
        result, diag = model.evaluate_with_diagnostics()
        assert diag.valid
        prior = 2.5 * explicit_precision(result.source_grid, config)
        design = np.asarray(model.sim_obj.design_matrix()[0])
        curvature = design.T @ design / 0.04 + prior
        values = np.linalg.solve(curvature, design.T @ data.ravel() / 0.04)
        np.testing.assert_allclose(result.source_pixels, values, atol=1e-9, rtol=1e-9)
        logdet = np.linalg.slogdet(prior)[1]
        assert diag.scaled_prior_logdet == pytest.approx(logdet, abs=1e-8)
        expected = -0.5 * (
            np.sum(((data.ravel() - design @ values)/0.2)**2)
            + values @ prior @ values + np.linalg.slogdet(curvature)[1]
            - logdet + data.size*np.log(2*np.pi*0.04)
        )
        assert result.log_evidence == pytest.approx(expected, abs=1e-8)
        mass.theta_E.to_dynamic()
        score = jax.jit(model)
        gradient = jax.jit(jax.grad(model))
        for b in (0.42, 0.5):
            p = jnp.array([b])
            derivative = gradient(p)[0]
            for step in (1e-5, 5e-6):
                fd = (score(p+step) - score(p-step))/(2*step)
                np.testing.assert_allclose(derivative, fd, rtol=1e-4, atol=1e-8)


def test_sparse_graph_matches_explicit_edges_and_logdet_under_dilation():
    from TinyLensGpu.utils.inversion.graph_energy import graph_precision

    nodes = np.array([[0, 0], [1e-9, 0], [0.1, 0.3], [1, 0], [5, 1], [5, 2.0]])
    values = np.array([2.0, -3, 1, 4, 0, 5])
    with jax.experimental.enable_x64():
        config = UnstructuredConfig(first_order_method="graph", reg_bandwidth_scale=1.5, max_reg_neighbors=4, chunk_size=4)
        reference = explicit_precision(UnstructuredGrid(jnp.asarray(nodes)).with_areas(config), config)
        for k in (1., 0.003, 71.):
            grid = UnstructuredGrid(jnp.asarray(nodes*k)).with_areas(config)
            graph = graph_precision(grid, config)
            action = graph.apply(values)
            np.testing.assert_allclose(action, reference @ values, atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(graph.matrix(), reference, atol=1e-9, rtol=1e-9)
            assert values @ action == pytest.approx(values @ reference @ values, rel=1e-8)
            assert np.linalg.slogdet(graph.matrix())[1] == pytest.approx(np.linalg.slogdet(reference)[1], abs=1e-8)
