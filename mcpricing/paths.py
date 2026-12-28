"""Path generation under Black-Scholes: exact GBM, antithetic pairs, Brownian bridge."""
from collections import deque

import numpy as np


def gbm_from_increments(Z, S0, r, sigma, T):
    """Exact GBM at t_1..t_n from standard normals Z of shape (M, n) (standard construction)."""
    n = Z.shape[1]
    dt = T / n
    logS = np.cumsum(Z, axis=1) * sigma * np.sqrt(dt) + np.arange(1, n + 1) * dt * (r - sigma**2 / 2)
    return S0 * np.exp(logS)


def simulate_paths(S0, r, sigma, T, n, M, rng):
    """M paths of (S_{t_1}, ..., S_{t_n}), shape (M, n)."""
    Z = rng.standard_normal((M, n))
    return gbm_from_increments(Z, S0, r, sigma, T)


def simulate_antithetic_paths(S0, r, sigma, T, n, M, rng):
    """M/2 paths from Z stacked on the M/2 paths from -Z: rows i and i + M//2 form a pair."""
    Z = rng.standard_normal((M // 2, n))
    return np.vstack([gbm_from_increments(Z, S0, r, sigma, T),
                      gbm_from_increments(-Z, S0, r, sigma, T)])


# ---------------------------------------------------------------- Brownian bridge

def bb_order(n):
    """Breadth-first bisection order: list of (c, a, b), date c generated from dates a and b."""
    order = [(n, 0, None)]                      # first: W_T
    d = deque([(0, n)])
    while d:
        a, b = d.popleft()
        if b - a < 2:
            continue
        c = (a + b) // 2
        order.append((c, a, b))
        d.append((a, c))
        d.append((c, b))
    return order


def bb_coefs(order, T, n):
    """Weights and conditional standard deviation for each triple."""
    t_dates = np.arange(n + 1) * T / n
    coefs = []
    for c, a, b in order:
        if b is None:
            coefs.append((c, a, b, 0.0, 0.0, np.sqrt(t_dates[c])))
        else:
            wa = (t_dates[b] - t_dates[c]) / (t_dates[b] - t_dates[a])
            wb = (t_dates[c] - t_dates[a]) / (t_dates[b] - t_dates[a])
            sd = np.sqrt((t_dates[c] - t_dates[a]) * (t_dates[b] - t_dates[c]) / (t_dates[b] - t_dates[a]))
            coefs.append((c, a, b, wa, wb, sd))
    return coefs


def bb_paths(Z, coefs, n):
    """Brownian values at t_1..t_n, shape (M, n), from normals Z of shape (M, n).

    Column k of Z drives the k-th date of the bisection order (column 0 drives W_T).
    """
    W = np.zeros((Z.shape[0], n + 1))           # column 0 = W_0 = 0
    for k, (c, a, b, wa, wb, sd) in enumerate(coefs):
        if b is None:
            W[:, c] = sd * Z[:, k]
        else:
            W[:, c] = wa * W[:, a] + wb * W[:, b] + sd * Z[:, k]
    return W[:, 1:]


def gbm_from_bridge(Z, S0, r, sigma, T, coefs=None):
    """Exact GBM at t_1..t_n from normals Z, using the Brownian bridge construction."""
    n = Z.shape[1]
    if coefs is None:
        coefs = bb_coefs(bb_order(n), T, n)
    t_dates = np.arange(1, n + 1) * T / n
    W = bb_paths(Z, coefs, n)
    return S0 * np.exp((r - sigma**2 / 2) * t_dates + sigma * W)
