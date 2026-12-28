"""Undiscounted payoffs. Paths have shape (M, n); averages are over t_1..t_n (S_0 excluded)."""
import numpy as np


def european_call(S, K):
    return np.maximum(S[:, -1] - K, 0)


def arithmetic_asian(S, K):
    return np.maximum(np.mean(S, axis=1) - K, 0)


def geometric_asian(S, K):
    return np.maximum(np.exp(np.mean(np.log(S), axis=1)) - K, 0)
