"""k-nearest neighbours from scratch (L09, 2026-10-01).

No training. For each query row q, find the k training rows with the smallest
Euclidean distance and average their targets (regression) or take the majority
label (classification).

Distances vectorized as ‖a−b‖² = ‖a‖² + ‖b‖² − 2aᵀb, then clipped at 0 before
sqrt because floating point makes tiny negatives.

Shapes: Xtr (n, d), Xq (m, d) → D (m, n) → idx (m, k)
"""

import numpy as np


def pairwise_sq_dist(Xq, Xtr):
    Xq = np.asarray(Xq, dtype=float)
    Xtr = np.asarray(Xtr, dtype=float)
    qq = (Xq * Xq).sum(1)[:, None]        # (m, 1)
    tt = (Xtr * Xtr).sum(1)[None, :]      # (1, n)
    D = qq + tt - 2.0 * Xq @ Xtr.T        # (m, n)
    return np.maximum(D, 0.0)


def neighbours(Xq, Xtr, k):
    D = pairwise_sq_dist(Xq, Xtr)
    return np.argpartition(D, k - 1, axis=1)[:, :k]   # (m, k), unordered within k


def predict_regression(Xq, Xtr, ytr, k=5):
    idx = neighbours(Xq, Xtr, k)
    return np.asarray(ytr, dtype=float)[idx].mean(1)  # (m,)


def predict_classification(Xq, Xtr, ytr, k=5):
    ytr = np.asarray(ytr)
    idx = neighbours(Xq, Xtr, k)
    votes = ytr[idx]                                   # (m, k)
    out = np.empty(len(votes), dtype=ytr.dtype)
    for i, row in enumerate(votes):
        vals, cnt = np.unique(row, return_counts=True)
        out[i] = vals[np.argmax(cnt)]
    return out
