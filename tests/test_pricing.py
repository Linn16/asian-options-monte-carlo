import numpy as np
import pytest

from mcpricing.closed_forms import bs_call, geometric_asian_call
from mcpricing.paths import bb_coefs, bb_order, bb_paths, simulate_paths
from mcpricing.payoffs import european_call, geometric_asian
from mcpricing.pricers import (control_var_mc, mc_estimate, plain_mc,
                               randomized_quasi_mc_bb)

S0, K, r, SIGMA, T, n = 100.0, 100.0, 0.05, 0.2, 1.0, 52
M = 100_000


@pytest.fixture
def rng():
    return np.random.default_rng(2026)


def test_martingale(rng):
    S = simulate_paths(S0, r, SIGMA, T, n, M, rng)
    est, se, _ = mc_estimate(np.exp(-r * T) * S[:, -1])
    assert abs(est - S0) < 3 * se


def test_european_call(rng):
    S = simulate_paths(S0, r, SIGMA, T, n, M, rng)
    est, se, _ = mc_estimate(np.exp(-r * T) * european_call(S, K))
    assert abs(est - bs_call(S0, K, r, SIGMA, T)[0]) < 3 * se


def test_geometric_asian(rng):
    S = simulate_paths(S0, r, SIGMA, T, n, M, rng)
    est, se, _ = mc_estimate(np.exp(-r * T) * geometric_asian(S, K))
    assert abs(est - geometric_asian_call(S0, K, r, SIGMA, T, n)) < 3 * se


def test_bridge_covariance(rng):
    """Brownian bridge paths have covariance min(t_i, t_j)."""
    coefs = bb_coefs(bb_order(n), T, n)
    W = bb_paths(rng.standard_normal((M, n)), coefs, n)
    t = np.arange(1, n + 1) * T / n
    assert np.allclose(np.cov(W, rowvar=False), np.minimum.outer(t, t), atol=0.02)


def test_estimators_agree(rng):
    """Control variate and RQMC + bridge agree with plain MC on the arithmetic Asian call."""
    est_mc, se_mc = plain_mc(S0, K, r, SIGMA, T, n, M, rng)
    est_cv, se_cv = control_var_mc(S0, K, r, SIGMA, T, n, M, rng)
    est_bb, std_bb = randomized_quasi_mc_bb(S0, K, r, SIGMA, T, n, 14, 20)
    se_bb = std_bb / np.sqrt(20)
    assert abs(est_cv - est_mc) < 3 * np.hypot(se_mc, se_cv)
    assert abs(est_bb - est_cv) < 3 * np.hypot(se_bb, se_cv)
