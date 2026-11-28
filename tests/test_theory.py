import numpy as np

from warden.theory import deflection as T

rng = np.random.default_rng(0)


def _rand_spd(d):
    a = rng.normal(size=(d, d))
    return a @ a.T / d + 0.1 * np.eye(d)


def test_optimal_filter_is_max():
    d = 6
    mu_I, mu_O = rng.normal(size=d), rng.normal(size=d)
    SI, SO = _rand_spd(d), _rand_spd(d)
    w_star, D_star = T.optimal_filter(mu_I, mu_O, SI, SO)
    assert abs(T.deflection(w_star, mu_I, mu_O, SI, SO) - D_star) < 1e-9
    for _ in range(200):
        assert T.deflection(rng.normal(size=d), mu_I, mu_O, SI, SO) <= D_star + 1e-9


def test_cos2_identity_exact():
    d = 5
    mu_I, mu_O = rng.normal(size=d), rng.normal(size=d)
    SI, SO = _rand_spd(d), _rand_spd(d)
    _, D_star = T.optimal_filter(mu_I, mu_O, SI, SO)
    for _ in range(100):
        w = rng.normal(size=d)
        assert abs(T.deflection(w, mu_I, mu_O, SI, SO) - D_star * T.cos2_theta(w, mu_I, mu_O, SI, SO)) < 1e-8


def test_region_only_loses_when_far_bg_misaligned():
    d = 4
    mu_I = np.array([1.0, 1.0, 0, 0]); mu_O = np.array([1.0, 0.0, 0, 0]); mu_F = np.array([0.0, 1.0, 0, 0])
    S = np.eye(d) * 0.5
    w_R = T.region_only_filter(mu_I, S, mu_O, S, mu_F, S, pi_O=0.05)
    assert T.cos2_theta(w_R, mu_I, mu_O, S, S) < 0.5


def test_cantelli_bound_distribution_free():
    for _ in range(20):
        a = rng.exponential(1.0, 20000) + 2.0       # skewed "inside"
        b = rng.standard_t(4, 20000) * 0.7           # heavy-tailed "annulus"
        mI, mO, sI, sO = a.mean(), b.mean(), a.std(), b.std()
        tau = T.cantelli_threshold(mI, mO, sI, sO)
        D = (mI - mO) ** 2 / (a.var() + b.var())
        worst = max((b >= tau).mean(), (a < tau).mean())
        assert worst <= T.cantelli_bound(D) + 1e-3


def test_scalar_deflection_and_aliasing():
    assert T.scalar_deflection([1, 1, 1], [2, 2, 2]) == 0.0
    assert abs(T.aliasing_attenuation(0.1, 0.1) - 0.64) < 1e-12
    assert T.aliasing_eta(3.5, 1.0) == 1.0
