"""TASK-005: cross-check our metrics / conformal against reference implementations.

- SL-CBM: verbatim transcription (torch) of utils/eval_utils.py::attribution_iou from github.com/Uzukidd/sl-cbm
- TorchCP: torchcp.utils.common.calculate_conformal_value
- Quantus: PointingGame and AttributionLocalisation (skipped if quantus is not installed)
"""
import numpy as np
import pytest
import torch

from warden.conformal import conformal_threshold
from warden.eval import metrics as m

rng = np.random.default_rng(0)
EPS = 1e-10


def _slcbm_attribution_iou(batch_attribution, batch_attr_mask, eps=1e-10):
    # --- verbatim logic of SL-CBM attribution_iou(only_positive=True, binarize_or_not=False) ---
    batch_attribution = torch.maximum(batch_attribution, batch_attribution.new_zeros(batch_attribution.size()))
    m_ = batch_attribution.clone(); m_[torch.isnan(m_)] = 0
    max_val = torch.amax(m_, dim=(1, 2, 3)).view(-1, 1, 1, 1); max_val[max_val < eps] = eps
    batch_attribution = m_ / max_val
    intersection = torch.sum(batch_attribution * batch_attr_mask, dim=(1, 2, 3))
    union = torch.sum(torch.max(batch_attribution, batch_attr_mask), dim=(1, 2, 3))
    attribution_area = torch.sum(batch_attribution, dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + intersection + eps)
    iou = (intersection + eps) / (union + eps)
    prec_iou = (intersection + eps) / (attribution_area + eps)
    return iou, dice, prec_iou


def test_slcbm_metrics_match_official():
    for _ in range(50):
        A = rng.normal(size=(224, 224)); M = rng.random((224, 224)) < 0.1
        ours = m.slcbm_soft_metrics(A, M)
        iou, dice, prec = _slcbm_attribution_iou(torch.tensor(A)[None, None], torch.tensor(M, dtype=torch.float64)[None, None])
        assert abs(ours["iou"] - iou.item()) < 1e-9
        assert abs(ours["dice"] - dice.item()) < 1e-9
        assert abs(ours["prec_iou"] - prec.item()) < 1e-9


def test_conformal_matches_torchcp():
    cc = pytest.importorskip("torchcp.utils.common")
    for alpha in (0.01, 0.05, 0.1):
        for n in (99, 120, 500):
            s = rng.normal(size=n)
            ref = cc.calculate_conformal_value(torch.tensor(s), alpha).item()
            assert conformal_threshold(s, alpha) == pytest.approx(ref, abs=1e-12)


def test_quantus_localisation():
    quantus = pytest.importorskip("quantus")
    B = 6
    A = np.abs(rng.normal(size=(B, 1, 32, 32))).astype(np.float32)
    S = np.zeros((B, 1, 32, 32), np.float32); S[:, :, 8:20, 10:24] = 1
    x = rng.normal(size=(B, 3, 32, 32)).astype(np.float32); y = np.zeros(B, int)
    pg = quantus.PointingGame(disable_warnings=True)(model=None, x_batch=x, y_batch=y, a_batch=A, s_batch=S)
    al = quantus.AttributionLocalisation(disable_warnings=True)(model=None, x_batch=x, y_batch=y, a_batch=A, s_batch=S)
    for b in range(B):
        assert bool(pg[b]) == m.pointing_game(A[b, 0], S[b, 0] > 0, tol_px=0)
        assert al[b] == pytest.approx(m.energy_in_mask(A[b, 0], S[b, 0] > 0), abs=1e-5)
