"""Gaussian naive Bayes from scratch.

Assume the features are independent given the class, and each one is normal:
    log p(c | x) = log π_c − ½ Σ_j [ log(2π σ²_cj) + (x_j − μ_cj)² / σ²_cj ] + const
Fit:  π_c = share of class c;  μ_c, σ²_c = per-feature mean and variance inside class c.
σ² gets ε = 1e-9 × (largest feature variance) added, as sklearn does, so a constant
feature cannot divide by zero. Everything stays in log space: add, never multiply.

Shapes: X (n, d), y (n,) ints 0..K-1, mu/var (K, d), log_post (m, K)
"""

import numpy as np


def fit(X, y, var_smoothing=1e-9):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    K = int(y.max()) + 1
    eps = var_smoothing * X.var(0).max()
    prior = np.array([(y == c).mean() for c in range(K)])            # (K,)
    mu = np.stack([X[y == c].mean(0) for c in range(K)])            # (K, d)
    var = np.stack([X[y == c].var(0) for c in range(K)]) + eps      # (K, d)
    return {"log_prior": np.log(prior), "mu": mu, "var": var}


def log_posterior(m, X):
    X = np.asarray(X, dtype=float)
    diff = X[:, None, :] - m["mu"][None]                             # (m, K, d)
    ll = -0.5 * (np.log(2 * np.pi * m["var"])[None] + diff ** 2 / m["var"][None]).sum(2)   # (m, K)
    return ll + m["log_prior"][None]                                 # unnormalised, (m, K)


def predict(m, X):
    return log_posterior(m, X).argmax(1)
