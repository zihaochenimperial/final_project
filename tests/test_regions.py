import itertools

import numpy as np
import pytest

from warden.data import regions as R


def brute_dist_to_mask(mask):
    pts = np.argwhere(mask)
    H, W = mask.shape
    d = np.zeros((H, W))
    for y, x in itertools.product(range(H), range(W)):
        d[y, x] = np.sqrt(((pts - [y, x]) ** 2).sum(1)).min()
    return d


def disk(h, w, cy, cx, rad):
    yy, xx = np.mgrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2


def test_sdf_sign_and_values():
    m = np.zeros((10, 10), bool); m[3:7, 3:7] = True
    phi = R.signed_distance(m)
    assert (phi[m] < 0).all() and (phi[~m] > 0).all()
    assert phi[2, 4] == 1 and phi[3, 4] == -1


@pytest.mark.parametrize("g,r", [(0, 1), (1, 1), (2, 3), (1.5, 2)])
def test_annulus_matches_bruteforce(g, r):
    m = disk(24, 24, 11, 12, 5) | disk(24, 24, 4, 4, 2)   # multi-component
    d = brute_dist_to_mask(m)
    expected = (~m) & (d > g) & (d <= g + r)
    got = R.annulus(m, g, r)
    assert np.array_equal(got, expected)
    assert not (got & m).any()


def test_guard_band_excludes_adjacent_ring():
    m = disk(30, 30, 15, 15, 6)
    adj = R.annulus(m, 0, 1)
    guarded = R.annulus(m, 1, 1)
    assert not (adj & guarded).any()


def test_contour_band_width2():
    m = np.zeros((12, 12), bool); m[4:8, 4:8] = True
    band = R.contour_band(m, 2)
    # 4x4 square: inner ring 12 px + outer 4-neighbour ring 16 px (diagonal corners are at sqrt(2) > 1)
    assert band.sum() == 12 + 16


def test_feature_regions_and_eta():
    m = np.zeros((224, 224), bool); m[64:128, 64:128] = True   # aligned to stride 16
    fr = R.feature_regions(m, 16, 1, 1)
    assert fr["I"].sum() == 16 and fr["eta"] == 0.0
    assert not (fr["I"] & fr["O"]).any()
    m2 = np.roll(m, 8, axis=0)                                  # half-cell shift -> mixed cells
    assert R.feature_regions(m2, 16)["eta"] > 0
    assert abs(R.part_scale(m, 16) - 4.0) < 1e-12


def test_area_downsample():
    a = np.arange(16.0).reshape(4, 4)
    assert np.allclose(R.area_downsample(a, 2), [[2.5, 4.5], [10.5, 12.5]])
