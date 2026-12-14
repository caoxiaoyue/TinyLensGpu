"""Native source views in the public four-panel diagnostic."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from TinyLensGpu.ObservationModel import InversionResult
from TinyLensGpu.PhysicalModel import SIE
from TinyLensGpu.utils.lensing import UnstructuredGrid
from TinyLensGpu.visualizer import plot_pixelized_source_results


@pytest.fixture
def result():
    nodes = np.array([[-1.0, -0.5], [0.0, 0.5], [1.0, -0.3]])
    return InversionResult.from_unstructured(
        None,
        np.ones((5, 5)),
        np.array([0.0, 3.0, -1.0]),
        None,
        UnstructuredGrid(nodes, np.full(3, 0.01)),
        None,
    )


def plot(result, **kwargs):
    data = result.model_image
    return plot_pixelized_source_results(
        data,
        data,
        np.zeros_like(data),
        np.zeros_like(data, bool),
        result,
        source_shape=(20, 40),
        **kwargs
    )


def test_default_raster_masks_gaps_but_keeps_dark_pixels_opaque(result):
    fig, axes = plot(result)
    try:
        image = axes[3].images[0]
        assert image.origin == "lower"
        np.testing.assert_allclose(image.get_extent(), [-1, 1, -0.5, 0.5])
        rgba = image.to_rgba(image.get_array())
        assert rgba.shape == (20, 40, 4)
        assert rgba[0, 0, 3] == 1 and rgba[10, 20, 3] == 0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("view", ["nodes", "overlay"])
def test_native_nodes_align_with_source_caustics(result, view):
    mass = [SIE(theta_E=0.6, e1=0.2, e2=0.03, center_x=0.0, center_y=0.0)]
    fig, axes = plot(
        result, source_view=view, show_caustics=True, lens_mass=mass, crit_n_grid=64
    )
    try:
        ax = axes[3]
        scatter = ax.collections[0]
        np.testing.assert_allclose(scatter.get_offsets(), result.source_grid.nodes)
        if view == "nodes":
            assert not ax.images
            np.testing.assert_allclose(scatter.get_array(), result.source_pixels)
        else:
            assert len(ax.images) == 1
        assert ax.lines and np.ptp(ax.lines[0].get_xdata()) > 0
        assert all(not panel.lines for panel in axes[:3])
    finally:
        plt.close(fig)
