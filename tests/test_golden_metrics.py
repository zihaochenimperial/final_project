import numpy as np
import pytest

from warden.conformal import conformal_threshold
from warden.eval import metrics as m
from tests.golden.cases import GOLDEN, response_A, ring_mask_explicit, square_mask

TOL = 1e-6


def test_surround_leakage():
    assert abs(m.surround_leakage(response_A(), square_mask(), ring_mask_explicit()) - GOLDEN["surround_leakage"]) < TOL


def test_energy_in_mask():
    assert abs(m.energy_in_mask(response_A(), square_mask()) - GOLDEN["energy_in_mask"]) < TOL


def test_iou_at_q():
    assert abs(m.iou_at_q(response_A(), square_mask()) - GOLDEN["iou_at_q"]) < TOL


def test_pointing_game():
    assert m.pointing_game(response_A(), square_mask(), tol_px=15) is GOLDEN["pointing_game"]


def test_ap_auroc():
    s = [0.9, 0.8, 0.7, 0.6]; y = [1, 0, 1, 0]
    assert abs(m.average_precision(s, y) - GOLDEN["average_precision"]) < TOL
    assert abs(m.auroc(s, y) - GOLDEN["auroc"]) < TOL


def test_fpr_at_tpr():
    assert abs(m.fpr_at_tpr(np.arange(1, 21), [0, 1, 2, 3]) - GOLDEN["fpr_at_tpr"]) < TOL


def test_arr():
    assert abs(m.absence_response_ratio([0.2, 0.4], [0.6, 1.0]) - GOLDEN["arr"]) < TOL


def test_boundary_f_identity():
    assert abs(m.boundary_f_score(square_mask(), square_mask()) - GOLDEN["boundary_f_identity"]) < TOL


def test_conformal_golden():
    assert conformal_threshold(np.arange(1, 20), 0.05) == GOLDEN["conformal_tau_n19"]
    assert conformal_threshold(np.arange(1, 10), 0.1) == GOLDEN["conformal_tau_n9"]
    with pytest.raises(ValueError):
        conformal_threshold(np.arange(1, 19), 0.05)  # n=18 < 19


def test_sl_rejects_overlap():
    with pytest.raises(ValueError):
        m.surround_leakage(response_A(), square_mask(), square_mask())


def test_slcbm_soft_metrics():
    r = m.slcbm_soft_metrics(response_A(), square_mask())
    for k in ("iou", "dice", "prec_iou"):
        assert abs(r[k] - GOLDEN["slcbm_" + k]) < TOL


def test_mppo_hit():
    import numpy as np
    assert m.mppo_hit(response_A(), square_mask()) is GOLDEN["mppo_hit_on"]
    far = np.zeros((32, 32)); far[0, 0] = 1.0
    assert m.mppo_hit(far, square_mask()) is GOLDEN["mppo_hit_off"]
