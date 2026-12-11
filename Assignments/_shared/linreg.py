"""Linear regression from scratch (L06, 2026-09-08).

Model:     ŷ = X w                      X: (n, d) with bias column first, w: (d,)
Loss:      L(w) = (1/n) Σ (ŷᵢ − yᵢ)²    = (1/n) ‖Xw − y‖²
Gradient:  ∂L/∂w = (2/n) Xᵀ (Xw − y)    (d,n)@(n,) = (d,)
Update:    w ← w − η ∂L/∂w

Closed form: set gradient to 0 → XᵀX w = Xᵀy (normal equations).
Solved with lstsq rather than inv(XᵀX) for stability; an optional ridge term
λ‖w‖² (bias excluded) turns it into (XᵀX + λI) w = Xᵀy and fixes the
collinear-sensor case where XᵀX is nearly singular.

MLE punchline from the deck: least squares is what maximum likelihood gives you
when the noise is Gaussian.
"""

import numpy as np


def add_bias(X):
    X = np.asarray(X, dtype=float)
    return np.c_[np.ones(len(X)), X]  # (n, d+1)


def loss(w, X, y):
    r = X @ w - y                      # (n,)
    return float(r @ r / len(y))


def grad(w, X, y):
    r = X @ w - y                      # (n,)
    return 2.0 * X.T @ r / len(y)      # (d,)


def fit_closed_form(X, y, ridge=0.0):
    """Normal equations. X already has the bias column."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if ridge > 0:
        d = X.shape[1]
        I = np.eye(d)
        I[0, 0] = 0.0                  # do not shrink the bias
        return np.linalg.solve(X.T @ X + ridge * I, X.T @ y)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_gd(X, y, lr=0.05, epochs=2000, w0=None, ridge=0.0, record=False):
    """Batch gradient descent. Returns w, and the loss history if record=True."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, dtype=float)
    hist = []
    mask = np.ones_like(w)
    mask[0] = 0.0
    for _ in range(epochs):
        g = grad(w, X, y) + 2.0 * ridge * w * mask
        w = w - lr * g
        if record:
            hist.append(loss(w, X, y))
    return (w, np.array(hist)) if record else w


def predict(w, X):
    return X @ w
