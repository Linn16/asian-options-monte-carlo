"""Closed-form prices used as references and control variates."""
from math import exp, log, sqrt

from scipy.stats import norm


def bs_call(S0, K, r, sigma, T):
    """Black-Scholes European call: returns (price, delta)."""
    d1 = (log(S0 / K) + r * T + 0.5 * sigma**2 * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    delta = norm.cdf(d1)
    return S0 * delta - exp(-r * T) * K * norm.cdf(d2), delta


def geometric_asian_call(S0, K, r, sigma, T, n):
    """Discretely monitored geometric Asian call (average over t_1..t_n, S_0 excluded).

    ln G ~ N(mu, v) with
    mu = ln S0 + (r - sigma^2/2) (n+1) T / (2n),
    v  = sigma^2 T (n+1)(2n+1) / (6 n^2).
    """
    nu = r - sigma**2 / 2
    v = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    mu = log(S0) + nu * (n + 1) * T / (2 * n)
    d1 = (mu - log(K) + v) / sqrt(v)
    d2 = d1 - sqrt(v)
    return exp(-r * T) * (exp(mu + v / 2) * norm.cdf(d1) - K * norm.cdf(d2))
