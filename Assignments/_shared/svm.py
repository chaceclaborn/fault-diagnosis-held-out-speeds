"""Linear support vector machine (squared hinge) from scratch.

Labels y ∈ {−1, +1}. X (n, d) has a bias column first; the bias is not penalised.
Loss:      L(w) = λ‖w₁:‖² + (1/n) Σ max(0, 1 − yᵢ zᵢ)²          z = Xw  (n,)
Gradient:  ∂L/∂w = 2λ[0, w₁:] − (2/n) Xᵀ (y ⊙ max(0, 1 − y ⊙ z))     (d,)
Update:    w ← w − η ∂L/∂w

Points outside the margin (y·z ≥ 1) contribute nothing; only the ones on or inside
it, the support vectors, push on w. Squared hinge is differentiable everywhere,
unlike plain hinge, so plain gradient descent converges and the finite-difference
check is valid. It is the same loss sklearn's LinearSVC uses by default.
"""

import numpy as np


def loss(w, X, y, lam=1e-3):
    slack = np.maximum(0.0, 1.0 - y * (X @ w))                       # (n,)
    return float((slack ** 2).mean() + lam * (w[1:] @ w[1:]))


def grad(w, X, y, lam=1e-3):
    slack = np.maximum(0.0, 1.0 - y * (X @ w))                       # (n,)
    g = -2.0 * X.T @ (y * slack) / len(y)                            # (d,)
    return g + 2.0 * lam * np.r_[0.0, w[1:]]


def fit_gd(X, y, lr=0.05, epochs=4000, lam=1e-3, record=False):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    hist = []
    for _ in range(epochs):
        w = w - lr * grad(w, X, y, lam)
        if record:
            hist.append(loss(w, X, y, lam))
    return (w, np.array(hist)) if record else w


def fit_newton(X, y, lam=1e-3, iters=100, tol=1e-12):
    """Generalised Newton. Squared hinge is a quadratic on the active set
    A = {i : yᵢ zᵢ < 1}, so H = (2/n) X_Aᵀ X_A + 2λ I'   (d, d), bias unpenalised.
    The active set stops changing after a few steps and the solve is then exact.
    Backtracking halves the step until the loss drops."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = X.shape[1]
    R = 2.0 * lam * np.eye(d)
    R[0, 0] = 0.0
    w = np.zeros(d)
    L = loss(w, X, y, lam)
    for _ in range(iters):
        A = y * (X @ w) < 1                                           # (n,) active set
        H = 2.0 * X[A].T @ X[A] / len(y) + R + 1e-12 * np.eye(d)      # (d, d)
        step = np.linalg.solve(H, grad(w, X, y, lam))                 # (d,)
        t = 1.0
        while loss(w - t * step, X, y, lam) > L and t > 1e-8:
            t *= 0.5
        w = w - t * step
        L_new = loss(w, X, y, lam)
        if abs(L - L_new) < tol:
            break
        L = L_new
    return w


def predict(w, X):
    return np.where(X @ w >= 0, 1, -1)
