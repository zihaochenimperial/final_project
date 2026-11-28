import numpy as np

from warden.data.quality import mask_quality, morph_stability


def test_quality_ordering():
    yy, xx = np.mgrid[:64, :64]
    smooth = (yy - 32) ** 2 + (xx - 32) ** 2 <= 20 ** 2
    rng = np.random.default_rng(0)
    ragged = smooth ^ (rng.random(smooth.shape) < 0.05)
    assert morph_stability(smooth) > morph_stability(ragged)
    q = mask_quality(smooth)
    assert q["n_components"] == 1 and 0 < q["q"] <= 1
    assert 2.5 < q["kappa"] < 4.5   # disk: ~2*sqrt(pi)=3.54 with pixel boundary
