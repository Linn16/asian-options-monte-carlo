"""Estimators for the arithmetic Asian call.

Monte Carlo pricers return (estimate, standard error).
Randomized QMC pricers return (mean of the R estimates, standard deviation of ONE estimate),
so that their error can be compared with the standard error of one plain MC estimate
with the same number of points.
"""
import time
from math import exp

import numpy as np
from scipy.stats import norm, qmc, t as student_t

from .closed_forms import geometric_asian_call
from .paths import (bb_coefs, bb_order, gbm_from_bridge, gbm_from_increments,
                    simulate_antithetic_paths, simulate_paths)
from .payoffs import arithmetic_asian, geometric_asian


# ---------------------------------------------------------------- helpers

def mc_estimate(X, z=1.96):
    """Estimate, standard error and 95% confidence interval of an array of discounted payoffs."""
    estimate = X.mean()
    se = X.std(ddof=1) / np.sqrt(len(X))
    return estimate, se, (estimate - z * se, estimate + z * se)


def report_rqmc(estimates, alpha=0.05):
    """Mean, standard error of the mean and Student-t interval of R independent RQMC estimates."""
    estimates = np.asarray(estimates)
    R = len(estimates)
    mean = estimates.mean()
    se = estimates.std(ddof=1) / np.sqrt(R)
    q = student_t.ppf(1 - alpha / 2, df=R - 1)
    return mean, se, (mean - q * se, mean + q * se)


def timed(f, repeats=3):
    """Run f several times; keep the last result and the median time."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def sobol_normals(n, m, seed):
    """2^m scrambled Sobol points in dimension n mapped to N(0, I_n).

    The offset 2^-(bits+1) moves each point to the centre of its 2^-bits cell,
    so that 0 (possible with scipy's scrambling) never reaches norm.ppf.
    """
    sob = qmc.Sobol(n, scramble=True, seed=seed)
    U = sob.random_base2(m) + 2.0**-(sob.bits + 1)
    return norm.ppf(U)


# ---------------------------------------------------------------- Monte Carlo

def plain_mc(S0, K, r, sigma, T, n, M, rng):
    paths = simulate_paths(S0, r, sigma, T, n, M, rng)
    return mc_estimate(exp(-r * T) * arithmetic_asian(paths, K))[:2]


def antithetic_mc(S0, K, r, sigma, T, n, M, rng):
    """M paths = M/2 antithetic pairs; the standard error is computed on the pair averages."""
    paths = simulate_antithetic_paths(S0, r, sigma, T, n, M, rng)
    X = exp(-r * T) * arithmetic_asian(paths, K)
    h = M // 2
    return mc_estimate(0.5 * (X[:h] + X[h:]))[:2]


def control_var_mc(S0, K, r, sigma, T, n, M, rng, pilot=10_000):
    """Geometric Asian control variate; b* estimated on an independent pilot run."""
    paths = simulate_paths(S0, r, sigma, T, n, pilot, rng)
    X, Y = exp(-r * T) * arithmetic_asian(paths, K), exp(-r * T) * geometric_asian(paths, K)
    cov = np.cov(X, Y)
    b_star = cov[0, 1] / cov[1, 1]

    V_G = geometric_asian_call(S0, K, r, sigma, T, n)
    paths = simulate_paths(S0, r, sigma, T, n, M, rng)
    X, Y = exp(-r * T) * arithmetic_asian(paths, K), exp(-r * T) * geometric_asian(paths, K)
    return mc_estimate(X - b_star * (Y - V_G))[:2]


def antithetic_control_mc(S0, K, r, sigma, T, n, M, rng, pilot=10_000):
    """Antithetic pairs + control variate, with b* estimated on pair averages."""
    p = simulate_antithetic_paths(S0, r, sigma, T, n, pilot, rng)
    Xp, Yp = exp(-r * T) * arithmetic_asian(p, K), exp(-r * T) * geometric_asian(p, K)
    h = pilot // 2
    Xb, Yb = 0.5 * (Xp[:h] + Xp[h:]), 0.5 * (Yp[:h] + Yp[h:])
    cov = np.cov(Xb, Yb)
    b_star = cov[0, 1] / cov[1, 1]

    V_G = geometric_asian_call(S0, K, r, sigma, T, n)
    paths = simulate_antithetic_paths(S0, r, sigma, T, n, M, rng)
    X, Y = exp(-r * T) * arithmetic_asian(paths, K), exp(-r * T) * geometric_asian(paths, K)
    h = M // 2
    Xb, Yb = 0.5 * (X[:h] + X[h:]), 0.5 * (Y[:h] + Y[h:])
    return mc_estimate(Xb - b_star * (Yb - V_G))[:2]


# ---------------------------------------------------------------- randomized QMC

def rqmc_estimates(S0, K, r, sigma, T, n, m, R, bridge=False, seed0=0):
    """R independent scrambled-Sobol estimates with M = 2^m points each."""
    coefs = bb_coefs(bb_order(n), T, n) if bridge else None
    estimates = []
    for k in range(R):
        Z = sobol_normals(n, m, seed=seed0 + k)
        S = gbm_from_bridge(Z, S0, r, sigma, T, coefs) if bridge else gbm_from_increments(Z, S0, r, sigma, T)
        estimates.append(np.mean(exp(-r * T) * arithmetic_asian(S, K)))
    return np.array(estimates)


def randomized_quasi_mc(S0, K, r, sigma, T, n, m, R):
    """Standard construction. Returns (mean of R estimates, std of one estimate)."""
    V_hat = rqmc_estimates(S0, K, r, sigma, T, n, m, R, bridge=False)
    return V_hat.mean(), V_hat.std(ddof=1)


def randomized_quasi_mc_bb(S0, K, r, sigma, T, n, m, R):
    """Brownian bridge construction. Returns (mean of R estimates, std of one estimate)."""
    V_hat = rqmc_estimates(S0, K, r, sigma, T, n, m, R, bridge=True)
    return V_hat.mean(), V_hat.std(ddof=1)
