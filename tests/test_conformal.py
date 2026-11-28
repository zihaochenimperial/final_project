"""i.i.d. simulation: 1000 repetitions (EXPERIMENT_PLAN §19 checklist)."""
import numpy as np
import pytest

from warden.conformal import (
    calibration_conditional_threshold,
    conformal_threshold,
    min_calibration_size,
    mondrian_thresholds,
)
from warden.conformal.split import empirical_fpr

REPS = 1000


@pytest.mark.parametrize("alpha,n", [(0.05, 19), (0.05, 200), (0.1, 9), (0.1, 60), (0.01, 99)])
def test_marginal_guarantee(alpha, n):
    rng = np.random.default_rng(int(alpha * 1000) + n)
    fprs = []
    for _ in range(REPS):
        cal = rng.standard_t(df=3, size=n)          # heavy-tailed: distribution-free claim
        test = rng.standard_t(df=3, size=2000)
        fprs.append(empirical_fpr(test, conformal_threshold(cal, alpha)))
    mean = np.mean(fprs)
    se = np.std(fprs) / np.sqrt(REPS)
    assert mean <= alpha + 3 * se + 1e-3, (mean, alpha)
    assert mean >= alpha - 1 / (n + 1) - 3 * se - 1e-3, (mean, alpha)


def test_min_size():
    assert min_calibration_size(0.05) == 19
    assert min_calibration_size(0.1) == 9
    assert min_calibration_size(0.01) == 99


def test_calibration_conditional():
    rng = np.random.default_rng(1)
    alpha, delta, n = 0.1, 0.1, 200
    bad = 0
    for _ in range(REPS):
        cal = rng.normal(size=n)
        tau = calibration_conditional_threshold(cal, alpha, delta)
        bad += empirical_fpr(rng.normal(size=4000), tau) > alpha
    assert bad / REPS <= delta + 0.03


def test_mondrian_fallback():
    rng = np.random.default_rng(2)
    scores = np.r_[rng.normal(size=30), rng.normal(size=5)]
    groups = ["a"] * 30 + ["b"] * 5
    out = mondrian_thresholds(scores, groups, 0.05, fallback_scores=scores)
    assert out["a"]["fallback"] is False and out["a"]["n"] == 30
    assert out["b"]["fallback"] is True and out["b"]["tau"] == conformal_threshold(scores, 0.05)
