"""k-means from scratch (L08, 2026-09-24).

Objective: minimise Σᵢ ‖xᵢ − c_{a(i)}‖² over assignments a and centroids c.
Lloyd's algorithm alternates two exact minimisations:
  assign: a(i) = argmin_j ‖xᵢ − cⱼ‖²        (holding c fixed)
  update: cⱼ = mean of the xᵢ with a(i)=j    (holding a fixed)
Each step cannot increase the objective, so it converges (to a local minimum).
Run several seeds and keep the lowest objective.

Shapes: X (n, d), C (k, d), labels (n,)
"""

import numpy as np

from knn import pairwise_sq_dist


def assign(X, C):
    return np.argmin(pairwise_sq_dist(X, C), axis=1)         # (n,)


def inertia(X, C, labels):
    return float(((X - C[labels]) ** 2).sum())


def fit(X, k, n_init=5, max_iter=100, tol=1e-6, seed=6630):
    """Returns (centroids (k,d), labels (n,), inertia). Best of n_init seeds."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = X[rng.choice(len(X), k, replace=False)].copy()   # (k, d)
        for _ in range(max_iter):
            labels = assign(X, C)
            newC = C.copy()
            for j in range(k):
                m = labels == j
                if m.any():
                    newC[j] = X[m].mean(0)
            shift = np.abs(newC - C).max()
            C = newC
            if shift < tol:
                break
        J = inertia(X, C, labels)
        if best is None or J < best[2]:
            best = (C, labels, J)
    return best


def purity(labels, truth):
    """Fraction of points whose cluster's majority true class matches theirs."""
    labels = np.asarray(labels)
    truth = np.asarray(truth)
    hit = 0
    for j in np.unique(labels):
        m = labels == j
        _, cnt = np.unique(truth[m], return_counts=True)
        hit += cnt.max()
    return hit / len(labels)
