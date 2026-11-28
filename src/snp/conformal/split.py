"""Split / Mondrian / calibration-conditional conformal thresholds (EXPERIMENT_PLAN §5.4).

Scores are S = max_u Z̄_p on calibration images where part p is ABSENT.
A test image is declared "part present" iff S_test > tau.  Under
exchangeability of calibration and test absent images:

    P(S_test > tau_hat | a_p = 0) <= alpha        (marginal over calibration draws)
    and >= alpha - 1/(n+1) when scores have no ties.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats


def min_calibration_size(alpha: float) -> int:
    """Smallest n with ceil((n+1)(1-alpha)) <= n, i.e. n >= 1/alpha - 1."""
    return int(math.ceil(1.0 / alpha - 1.0 - 1e-12))


def conformal_threshold(scores, alpha: float) -> float:
    """tau_hat = S_(k), k = ceil((n+1)(1-alpha)) (1-indexed order statistic)."""
    s = np.sort(np.asarray(scores, float))
    n = s.size
    k = int(math.ceil((n + 1) * (1 - alpha) - 1e-12))
    if k > n:
        raise ValueError(
            f"n={n} absent calibration scores is too few for alpha={alpha}; "
            f"need n >= {min_calibration_size(alpha)}"
        )
    return float(s[k - 1])


def mondrian_thresholds(scores, groups, alpha: float, fallback_scores=None) -> dict:
    """Per-group thresholds (e.g. group = (part, class)).

    Groups with too few scores fall back to the threshold computed on
    ``fallback_scores`` (part-level pool) and are flagged ``fallback=True``.
    """
    by = defaultdict(list)
    for s, g in zip(scores, groups):
        by[g].append(s)
    n_min = min_calibration_size(alpha)
    fb = conformal_threshold(fallback_scores, alpha) if fallback_scores is not None else None
    out = {}
    for g, ss in by.items():
        if len(ss) >= n_min:
            out[g] = {"tau": conformal_threshold(ss, alpha), "n": len(ss), "fallback": False}
        else:
            out[g] = {"tau": fb, "n": len(ss), "fallback": True}
    return out


def calibration_conditional_threshold(scores, alpha: float, delta: float) -> float:
    """PAC version: P_cal( FPR(tau) > alpha ) <= delta.

    With tau = S_(l), FPR = 1 - F(S_(l)) ~ Beta(n+1-l, l).  Choose the smallest
    l whose Beta(n+1-l, l) (1-delta)-quantile is <= alpha.
    """
    s = np.sort(np.asarray(scores, float))
    n = s.size
    for l in range(1, n + 1):
        if stats.beta.ppf(1 - delta, n + 1 - l, l) <= alpha:
            return float(s[l - 1])
    raise ValueError(f"n={n} too small for (alpha={alpha}, delta={delta})")


def empirical_fpr(test_absent_scores, tau: float) -> float:
    s = np.asarray(test_absent_scores, float)
    return float((s > tau).mean())


def binomial_upper(fpr_hat: float, n: int, z: float = 2.0) -> float:
    """alpha + z*SE acceptance line used by H5 (SE from the nominal alpha is computed by caller)."""
    return fpr_hat + z * math.sqrt(max(fpr_hat * (1 - fpr_hat), 1e-12) / max(n, 1))
