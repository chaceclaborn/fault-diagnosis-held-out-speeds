"""Logistic regression from scratch (L07, 2026-09-10).

Model:     p = σ(Xw),  σ(z) = 1/(1+e^{−z})          X: (n, d) bias first, w: (d,)
Loss:      L(w) = −(1/n) Σ [ yᵢ log pᵢ + (1−yᵢ) log(1−pᵢ) ]     y ∈ {0,1}
Gradient:  ∂L/∂w = (1/n) Xᵀ (p − y)                (d,)
           (chain rule: ∂ℓ/∂z = p − y because σ' = σ(1−σ) cancels the log terms)
Update:    w ← w − η ∂L/∂w

Stable forms: σ computed branchlessly; loss computed from logits as
max(z,0) − z·y + log1p(exp(−|z|)) so no log(0).
"""

import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def loss(w, X, y, ridge=0.0):
    z = X @ w                                        # (n,)
    per = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    reg = ridge * float(w[1:] @ w[1:])
    return float(per.mean() + reg)


def grad(w, X, y, ridge=0.0):
    p = sigmoid(X @ w)                               # (n,)
    g = X.T @ (p - y) / len(y)                       # (d,)
    if ridge > 0:
        g = g + 2.0 * ridge * np.r_[0.0, w[1:]]
    return g


def fit_gd(X, y, lr=0.1, epochs=3000, ridge=0.0, w0=None, record=False):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, dtype=float)
    hist = []
    for _ in range(epochs):
        w = w - lr * grad(w, X, y, ridge)
        if record:
            hist.append(loss(w, X, y, ridge))
    return (w, np.array(hist)) if record else w


def fit_newton(X, y, ridge=0.0, iters=100, tol=1e-10):
    """Newton's method (IRLS): w ← w − H⁻¹ ∂L/∂w with
    H = (1/n) Xᵀ diag(p(1−p)) X + 2·ridge·I'   (d, d), bias unpenalised.
    Reaches the exact optimum in a few dozen steps; plain gradient descent stopped
    early lands somewhere softer, which quietly acts like extra regularization.
    Backtracking halves the step until the loss drops, so it cannot overshoot."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = X.shape[1]
    R = 2.0 * ridge * np.eye(d)
    R[0, 0] = 0.0
    w = np.zeros(d)
    L = loss(w, X, y, ridge)
    for _ in range(iters):
        p = sigmoid(X @ w)                                            # (n,)
        H = (X.T * (p * (1 - p))) @ X / len(y) + R + 1e-12 * np.eye(d)   # (d, d)
        step = np.linalg.solve(H, grad(w, X, y, ridge))               # (d,)
        t = 1.0
        while loss(w - t * step, X, y, ridge) > L and t > 1e-8:
            t *= 0.5
        w = w - t * step
        L_new = loss(w, X, y, ridge)
        if abs(L - L_new) < tol:
            break
        L = L_new
    return w


def predict_proba(w, X):
    return sigmoid(X @ w)


def predict(w, X, threshold=0.5):
    return (predict_proba(w, X) >= threshold).astype(int)
