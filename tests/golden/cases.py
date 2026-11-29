"""Hand-derived golden values for synthetic toy images (EXPERIMENT_PLAN §7.3).

Each expected value below is derived by hand in the comment next to it, NOT
computed by the code under test.  Tolerance: 1e-6.
"""
import numpy as np

H = W = 32


def square_mask():
    # M = rows 8..15, cols 8..15 -> 64 pixels
    m = np.zeros((H, W), bool)
    m[8:16, 8:16] = True
    return m


def ring_mask_explicit():
    # O = the 1-px frame around M: rows 7..16, cols 7..16 minus M -> 100 - 64 = 36 pixels
    o = np.zeros((H, W), bool)
    o[7:17, 7:17] = True
    o[8:16, 8:16] = False
    return o


def response_A():
    # A = 1.0 on M (64 px), 0.5 on O (36 px), 0.25 on one far pixel (0,0), 0 elsewhere
    a = np.zeros((H, W))
    a[7:17, 7:17] = 0.5
    a[8:16, 8:16] = 1.0
    a[0, 0] = 0.25
    return a


GOLDEN = {
    # SL = sum_O A / sum_{M∪O} A = 36*0.5 / (64 + 18) = 18/82
    "surround_leakage": 18 / 82,
    # EiM = 64 / (64 + 18 + 0.25) = 64/82.25
    "energy_in_mask": 64 / 82.25,
    # q = 64/1024; top-64 pixels are exactly M (value 1.0) -> IoU = 1
    "iou_at_q": 1.0,
    # argmax (first index of value 1.0) is (8,8) inside M -> hit
    "pointing_game": True,
    # AP on scores [0.9,0.8,0.7,0.6], labels [1,0,1,0]:
    #   P@1 = 1 (R .5), P@3 = 2/3 (R 1) -> AP = .5*1 + .5*2/3 = 5/6
    "average_precision": 5 / 6,
    # AUROC: pos {0.9,0.7}, neg {0.8,0.6}; pairs won: (.9>.8,.9>.6,.7>.6) = 3/4
    "auroc": 0.75,
    # FPR@95: val positives 1..20 (n=20) -> k=floor(0.05*20)=1 -> t = sorted[1] = 2
    #   test negatives [0,1,2,3] -> share >= 2 is 2/4
    "fpr_at_tpr": 0.5,
    # ARR = mean([0.2, 0.4]) / mean([0.6, 1.0]) = 0.3 / 0.8
    "arr": 0.375,
    # Boundary F with pred == gt -> 1
    "boundary_f_identity": 1.0,
    # SL-CBM soft metrics on response_A (max = 1 so no rescaling), M = square:
    #   inter = 64*1 = 64; union = sum max(A, M) = 64 + 36*0.5 + 0.25 = 82.25; sum A = 82.25
    "slcbm_iou": 64 / 82.25,
    "slcbm_dice": 128 / (82.25 + 64),
    "slcbm_prec_iou": 64 / 82.25,
    # MPPO hit: top-64 pixels of response_A are exactly M -> overlap non-empty -> True;
    #   a map whose only mass is the far pixel (0,0) with q = 64/1024 -> top-64 by stable order = (0,0) + 63
    #   zero pixels from row 0 / row 1 (indices 1..63), none inside M (rows 8..15) -> False
    "mppo_hit_on": True,
    "mppo_hit_off": False,
    # conformal: scores 1..19, alpha=.05 -> k = ceil(20*.95) = 19 -> tau = 19
    "conformal_tau_n19": 19.0,
    # alpha=.1, scores 1..9 -> k = ceil(10*.9) = 9 -> tau = 9
    "conformal_tau_n9": 9.0,
}
