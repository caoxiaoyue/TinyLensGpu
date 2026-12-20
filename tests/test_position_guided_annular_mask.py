"""Position-guided masking uses cutout coordinates, not lens-relative inputs."""

import json

import numpy as np
import pytest

from TinyLensGpu.utils import build_position_guided_annular_mask as annulus


def test_disjoint_arcs_diagonal_connectivity_and_fit_holes():
    sub = np.zeros((11, 15))
    sub[5, 9] = sub[6, 10] = 4  # diagonal pair
    sub[5, 4] = 5  # second arc
    sub[0, :] = 10  # larger, unrelated component
    sub[5, 3] = 3  # strict threshold
    fit = np.zeros_like(sub, dtype=bool)
    fit[5, 6] = True
    sub[fit] = np.nan
    mask, info = annulus(sub, np.ones_like(sub), np.array([[.4, .2], [-.6, 0], [5., 5.]]),
                         lens_center=(.2, 0), dpix=.2, position_tolerance=.2,
                         radial_padding=0, fit_mask=fit, return_info=True)
    diag = info['diagnostics']
    assert diag['n_matched_components'] == 2
    assert diag['n_matched_pixels'] == 3
    assert diag['unmatched_positions'] == [2]
    assert diag['r_in'] == pytest.approx(.2)
    assert diag['r_out'] == pytest.approx(.8)
    y, x = np.indices(sub.shape)
    r = np.hypot(x - 8, y - 5)
    np.testing.assert_array_equal(mask, fit | (r < 1) | (r > 4))
    json.dumps(info, allow_nan=False)


def test_round_outwards_before_padding():
    sub = np.zeros((15, 15))
    sub[8, 9] = 4
    sub[9, 10] = 5
    points = np.array([[.2, .1]])
    mask, info = annulus(sub, np.ones_like(sub), points, position_tolerance=0,
                         radial_padding=.12, return_info=True)
    assert info['diagnostics']['r_in'] == pytest.approx(.08)
    assert info['diagnostics']['r_out'] == pytest.approx(.52)
    assert mask[7, 7] and not mask[7, 12] and mask[7, 13]


def test_unmatched_positions_do_not_select_unrelated_flux():
    sub = np.zeros((9, 9))
    sub[1, 1] = 9
    with pytest.raises(ValueError, match='No S/N component'):
        annulus(sub, np.ones_like(sub), np.array([[.2, .2]]))


@pytest.mark.parametrize('kwargs', [dict(dpix=0), dict(radial_padding=-1),
                                    dict(position_tolerance=np.nan), dict(snr_threshold=-1),
                                    dict(fit_mask=np.zeros((3, 2)))])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        annulus(np.ones((3, 3)) * 5, np.ones((3, 3)), np.array([[0., 0.]]), **kwargs)
