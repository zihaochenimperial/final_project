"""Fisher deflection and the cos^2(theta) identity.

Notation (features f in R^d):
    Delta = mu_I - mu_O,   S = Sigma_I + Sigma_O,
    D(w)  = (w^T Delta)^2 / (w^T S w)            (generalised Rayleigh quotient)
    D*    = Delta^T S^{-1} Delta,  attained by w* ∝ S^{-1} Delta.
P2 (exact, distribution-free):  D(w) = D* · cos^2 θ_S(w) with
    cos θ_S = <S^{1/2} w, S^{-1/2} Delta> / (||S^{1/2} w|| ||S^{-1/2} Delta||).
"""
from __future__ import annotations

import numpy as np


def _sqrtm_psd(S: np.ndarray):
    vals, vecs = np.linalg.eigh(S)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * np.sqrt(vals)) @ vecs.T, (vecs / np.sqrt(vals)) @ vecs.T


def moments(x: np.ndarray):
    x = np.asarray(x, float)
    return x.mean(0), np.cov(x, rowvar=False, bias=True)


def deflection(w, mu_I, mu_O, Sigma_I, Sigma_O) -> float:
    w = np.asarray(w, float)
    delta = mu_I - mu_O
    S = Sigma_I + Sigma_O
    return float((w @ delta) ** 2 / (w @ S @ w))


def optimal_filter(mu_I, mu_O, Sigma_I, Sigma_O, ridge: float = 0.0):
    S = Sigma_I + Sigma_O + ridge * np.eye(len(mu_I))
    delta = mu_I - mu_O
    w = np.linalg.solve(S, delta)
    return w, float(delta @ w)


def cos2_theta(w, mu_I, mu_O, Sigma_I, Sigma_O) -> float:
    S = Sigma_I + Sigma_O
    S_half, S_mhalf = _sqrtm_psd(S)
    u = S_half @ np.asarray(w, float)
    v = S_mhalf @ (mu_I - mu_O)
    return float((u @ v) ** 2 / ((u @ u) * (v @ v)))


def region_only_filter(mu_I, Sigma_I, mu_O, Sigma_O, mu_F, Sigma_F, pi_O: float, ridge: float = 0.0):
    """Optimal linear filter of region-only supervision: negatives N = O ∪ F with area weights."""
    pi_F = 1 - pi_O
    mu_N = pi_O * mu_O + pi_F * mu_F
    dOF = (mu_O - mu_F)[:, None]
    Sigma_N = pi_O * Sigma_O + pi_F * Sigma_F + pi_O * pi_F * (dOF @ dOF.T)
    S = Sigma_I + Sigma_N + ridge * np.eye(len(mu_I))
    return np.linalg.solve(S, mu_I - mu_N)


def scalar_deflection(resp_I, resp_O, eps: float = 1e-8) -> float:
    """Empirical D_p = [(m_I - m_O)_+]^2 / (v_I + v_O + eps) on scalar responses."""
    a = np.asarray(resp_I, float); b = np.asarray(resp_O, float)
    gap = max(a.mean() - b.mean(), 0.0)
    return float(gap ** 2 / (a.var() + b.var() + eps))


def cantelli_bound(D: float) -> float:
    """P1': max(P_FA, P_miss) <= 1 / (1 + D/2) at the sigma-weighted midpoint threshold."""
    return 1.0 / (1.0 + D / 2.0)


def cantelli_threshold(m_I, m_O, s_I, s_O) -> float:
    return m_O + (m_I - m_O) * s_O / (s_I + s_O)


def aliasing_eta(kappa: float, s: float) -> float:
    """P3: mixed-cell fraction eta ≈ kappa / s (clipped to [0, 1])."""
    return float(min(max(kappa / s, 0.0), 1.0))


def aliasing_attenuation(eta_I: float, eta_O: float) -> float:
    """Expected deflection attenuation factor (1 - eta_I - eta_O)^2."""
    return float(max(1 - eta_I - eta_O, 0.0) ** 2)
