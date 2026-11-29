"""Localization / recognition / absence metrics (EXPERIMENT_PLAN §7).

All functions are pure numpy and operate on a single image unless stated.
``A`` is a non-negative response map already upsampled to image resolution
(see :func:`upsample_bilinear`), ``M`` the part mask, ``O`` the pixel annulus.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

EPS = 1e-12


# ----------------------------------------------------------------------------- readout
def upsample_bilinear(a: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Bilinear resize equal to torch ``F.interpolate(mode='bilinear', align_corners=False)``."""
    a = np.asarray(a, dtype=np.float64)
    h, w = a.shape
    H, W = out_hw

    def coords(n_out, n_in):
        x = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
        x = np.clip(x, 0, None)
        x0 = np.minimum(np.floor(x).astype(int), n_in - 1)
        x1 = np.minimum(x0 + 1, n_in - 1)
        return x0, x1, x - x0

    y0, y1, wy = coords(H, h)
    x0, x1, wx = coords(W, w)
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


def readout(z: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Concept readout: max over the m filters, ReLU, bilinear upsample, scale to [0, 1]."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 3:
        z = z.max(axis=0)
    a = upsample_bilinear(np.maximum(z, 0), out_hw)
    mx = a.max()
    return a / mx if mx > 0 else a


# ----------------------------------------------------------------------------- localization
def surround_leakage(A, M, O) -> float:
    """SL = sum_O A / sum_{M ∪ O} A   (lower is better). NaN if no energy on M ∪ O."""
    A = np.asarray(A, float); M = np.asarray(M, bool); O = np.asarray(O, bool)
    if (M & O).any():
        raise ValueError("annulus O must be disjoint from mask M")
    den = A[M | O].sum()
    return float(A[O].sum() / den) if den > EPS else float("nan")


def energy_in_mask(A, M) -> float:
    A = np.asarray(A, float); M = np.asarray(M, bool)
    den = A.sum()
    return float(A[M].sum() / den) if den > EPS else float("nan")


def top_fraction_binarize(A, q: float) -> np.ndarray:
    """Binarize the top-q fraction of pixels (ties broken by stable index order)."""
    A = np.asarray(A, float)
    k = int(round(q * A.size))
    out = np.zeros(A.size, bool)
    if k > 0:
        order = np.argsort(-A.ravel(), kind="stable")
        out[order[:k]] = True
    return out.reshape(A.shape)


def iou(a, b) -> float:
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def iou_at_q(A, M) -> float:
    """Binarize the top-q% of A with q = GT area fraction, IoU with M."""
    M = np.asarray(M, bool)
    return iou(top_fraction_binarize(A, M.mean()), M)


def compact_iou(A, M) -> float:
    """C-IoU as described in the plan: |T ∩ M| / |T| (denominator = binary map area only).

    NOTE (TASK-005): the official SL-CBM code does NOT binarize; its numbers come from
    :func:`slcbm_soft_metrics`. Keep this binarized variant only as our own auxiliary metric.
    """
    M = np.asarray(M, bool)
    T = top_fraction_binarize(A, M.mean())
    return float((T & M).sum() / T.sum()) if T.sum() else float("nan")


def slcbm_soft_metrics(A, M, eps: float = 1e-10) -> dict:
    """SL-CBM (AAAI 2026) concept-localisation metrics, transcribed from the official
    utils/eval_utils.py::attribution_iou (only_positive=True, binarize_or_not=False):
    A <- ReLU(A) / max(A);  iou = (Σ A·M + eps)/(Σ max(A, M) + eps);
    dice = (2 Σ A·M + eps)/(Σ max(A, M) + Σ A·M + eps);  prec_iou = (Σ A·M + eps)/(Σ A + eps).
    Use these numbers when comparing with SL-CBM tables (TASK-005).
    """
    A = np.maximum(np.asarray(A, float), 0); M = np.asarray(M, float)
    mx = A.max()
    A = A / (mx if mx >= eps else eps)
    inter = (A * M).sum(); union = np.maximum(A, M).sum()
    return {"iou": float((inter + eps) / (union + eps)),
            "dice": float((2 * inter + eps) / (union + inter + eps)),
            "prec_iou": float((inter + eps) / (A.sum() + eps))}


def mppo_hit(A, M) -> bool:
    """Most-predictive-part overlap for one image (Aniraj et al. 2026, Eq. 2, adapted to GT part masks):
    the predicted region of the most predictive part filter k*_a is its readout binarised at the top-q
    fraction (q = GT area fraction of attribute a's mask); hit iff it has non-empty intersection with M_a.
    k*_a is chosen on VAL (argmax_k AP(presence logit of k, attribute a)), see warden.final.summarize.
    """
    M = np.asarray(M, bool)
    return bool((top_fraction_binarize(A, M.mean()) & M).any())


def pointing_game(A, M, tol_px: float = 15.0) -> bool:
    """Hit if argmax A lies within tol_px (Euclidean) of the mask."""
    A = np.asarray(A, float); M = np.asarray(M, bool)
    if not M.any():
        raise ValueError("pointing game needs a non-empty mask")
    y, x = np.unravel_index(int(np.argmax(A)), A.shape)
    d = ndimage.distance_transform_edt(~M)
    return bool(d[y, x] <= tol_px)


def _boundary(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def boundary_f_score(pred, gt, tol_px: float = 2.0) -> float:
    """F1 between the boundary pixels of two binary maps with Euclidean tolerance."""
    pb = _boundary(np.asarray(pred, bool)); gb = _boundary(np.asarray(gt, bool))
    if not pb.any() and not gb.any():
        return 1.0
    if not pb.any() or not gb.any():
        return 0.0
    d_to_g = ndimage.distance_transform_edt(~gb)
    d_to_p = ndimage.distance_transform_edt(~pb)
    precision = float((d_to_g[pb] <= tol_px).mean())
    recall = float((d_to_p[gb] <= tol_px).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


# ----------------------------------------------------------------------------- recognition
def average_precision(scores, labels) -> float:
    """Step-wise AP (= sklearn.metrics.average_precision_score), ties grouped."""
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), y.size - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n_pos
    recall_prev = np.r_[0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def auroc(scores, labels) -> float:
    """Mann-Whitney AUROC with ties counted as 1/2."""
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(np.r_[pos, neg])
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def balanced_accuracy(pred, labels) -> float:
    p = np.asarray(pred, bool); y = np.asarray(labels, bool)
    tpr = (p & y).sum() / max(y.sum(), 1)
    tnr = (~p & ~y).sum() / max((~y).sum(), 1)
    return float(0.5 * (tpr + tnr))


# ----------------------------------------------------------------------------- absence
def threshold_at_tpr(pos_scores_val, tpr: float = 0.95) -> float:
    """Largest t with mean(pos >= t) >= tpr, using val positives only."""
    s = np.sort(np.asarray(pos_scores_val, float))
    n = s.size
    if n == 0:
        raise ValueError("need val positives")
    k = int(np.floor((1 - tpr) * n + 1e-9))  # number of positives allowed below t
    return float(s[k])


def fpr_at_threshold(neg_scores, t: float) -> float:
    s = np.asarray(neg_scores, float)
    return float((s >= t).mean()) if s.size else float("nan")


def fpr_at_tpr(pos_scores_val, neg_scores_test, tpr: float = 0.95) -> float:
    """Same-class absence FPR@95: threshold from val positives, FPR on test absent images."""
    return fpr_at_threshold(neg_scores_test, threshold_at_tpr(pos_scores_val, tpr))


def absence_response_ratio(max_absent, max_present) -> float:
    """ARR = mean max-response on absent images / mean on present images."""
    a = np.asarray(max_absent, float); p = np.asarray(max_present, float)
    return float(a.mean() / p.mean()) if p.size and p.mean() > EPS else float("nan")


# ----------------------------------------------------------------------------- suppression
def dependence_ratio(drop_selected: float, drop_control: float) -> float:
    """DR = Δ_S / Δ_C (accuracy drop of ablating the selected vs activation-matched control set)."""
    return float(drop_selected / drop_control) if abs(drop_control) > EPS else float("nan")


def suppression_selectivity(drop_with_part: float, drop_without_part: float) -> float:
    return float(drop_with_part - drop_without_part)
