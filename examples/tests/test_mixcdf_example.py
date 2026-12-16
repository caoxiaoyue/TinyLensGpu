"""Check the documented reconstruction through its public fit diagnostics."""

import numpy as np


def test_mixcdf_example():
    from examples.pix_src_demo.mixcdf import reconstruct

    result, info = reconstruct()
    record = info.source_record
    source = record["source"]
    assert info.valid and np.isfinite(result.log_evidence)
    assert record["update"] == "dynamic"
    assert source["source_grid_type"] == "mixture_cdf"
    assert source["regularization_geometry"] == "metric_energy"
    assert source["regularization_type"] == "first-order"
    assert source["adaptive_reg_weighting_scheme"] == "derivative"
    assert record["strengths"]["adaptive_reg_rho"]["value"] > 0
    assert source["interpolation"] == "bilinear"
    assert record["observation"]["nsub"] == 4
    spacing = np.diff(result.source_grid.x_axis)
    assert spacing.min() > 0 and spacing.max() > 1.1 * spacing.min()
