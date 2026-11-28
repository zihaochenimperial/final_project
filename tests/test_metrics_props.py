"""Property tests and cross-checks against independent brute-force implementations."""
import numpy as np

from warden.eval import metrics as m

rng = np.random.default_rng(0)


def brute_ap(scores, labels):
    # sklearn-equivalent AP via explicit loop over distinct thresholds
    s = np.asarray(scores); y = np.asarray(labels).astype(bool)
    ts = np.unique(s)[::-1]
    ap, prev_r = 0.0, 0.0
    for t in ts:
        pred = s >= t
        tp = (pred & y).sum()
        p = tp / pred.sum(); r = tp / y.sum()
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def test_ap_matches_bruteforce_with_ties():
    for _ in range(50):
        s = rng.integers(0, 6, size=40).astype(float)
        y = rng.random(40) < 0.4
        if y.sum() == 0:
            continue
        assert abs(m.average_precision(s, y) - brute_ap(s, y)) < 1e-9


def test_auroc_bruteforce():
    for _ in range(30):
        s = rng.integers(0, 5, size=30).astype(float); y = rng.random(30) < 0.5
        if y.all() or not y.any():
            continue
        pos, neg = s[y], s[~y]
        brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
        assert abs(m.auroc(s, y) - brute) < 1e-9


def test_upsample_matches_torch_convention():
    # constant map stays constant; 2x2 -> 4x4 corner values follow align_corners=False
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    up = m.upsample_bilinear(a, (4, 4))
    expected_row0 = [0.0, 0.25, 0.75, 1.0]
    assert np.allclose(up[0], expected_row0)
    assert np.allclose(m.upsample_bilinear(np.full((3, 5), 7.0), (6, 10)), 7.0)


def test_threshold_tpr_guarantee():
    for n in [19, 20, 57, 100]:
        pos = rng.random(n)
        t = m.threshold_at_tpr(pos, 0.95)
        assert (pos >= t).mean() >= 0.95


def test_boundary_f_shift():
    a = np.zeros((40, 40), bool); a[10:30, 10:30] = True
    b = np.roll(a, 1, axis=1)
    assert m.boundary_f_score(a, b, tol_px=2) == 1.0
    c = np.roll(a, 6, axis=1)
    assert m.boundary_f_score(a, c, tol_px=2) < 1.0


def test_readout_range():
    z = rng.normal(size=(4, 14, 14))
    a = m.readout(z, (224, 224))
    assert a.shape == (224, 224) and a.min() >= 0 and abs(a.max() - 1) < 1e-12
