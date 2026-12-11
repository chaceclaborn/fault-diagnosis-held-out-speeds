"""One-hidden-layer neural network for binary labels, from scratch.

Model:     A = X W1 + b1   (n, h)        H = tanh(A)   (n, h)
           z = H w2 + b2   (n,)          p = σ(z)      (n,)
Loss:      L = (1/n) Σ BCE(pᵢ, yᵢ) + λ (‖W1‖² + ‖w2‖²)             y ∈ {0,1}
Backprop (chain rule, output to input):
           dz  = (p − y) / n                   (n,)     BCE∘σ collapses to p − y
           dw2 = Hᵀ dz + 2λ w2                 (h,)     db2 = Σ dz
           dH  = dz ⊗ w2                        (n, h)
           dA  = dH ⊙ (1 − H²)                  (n, h)   tanh' = 1 − tanh²
           dW1 = Xᵀ dA + 2λ W1                 (d, h)   db1 = Σ_rows dA
Update:    Adam on all four blocks, full batch.

tanh instead of ReLU keeps the loss smooth, so the finite-difference check is exact.
"""

import numpy as np

KEYS = ("W1", "b1", "w2", "b2")


def init(d, h, seed=6630):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(1.0 / d), (d, h)),          # (d, h) Xavier-style
            "b1": np.zeros(h),                                       # (h,)
            "w2": rng.normal(0, np.sqrt(1.0 / h), h),                # (h,)
            "b2": np.zeros(1)}                                       # (1,)


def forward(P, X):
    H = np.tanh(X @ P["W1"] + P["b1"])                               # (n, h)
    z = H @ P["w2"] + P["b2"][0]                                     # (n,)
    return H, z


def loss_grad(P, X, y, lam=1e-3):
    n = len(y)
    H, z = forward(P, X)
    data = (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()
    L = data + lam * ((P["W1"] ** 2).sum() + (P["w2"] ** 2).sum())
    p = 0.5 * (1 + np.tanh(0.5 * z))                                 # stable σ(z)
    dz = (p - y) / n                                                 # (n,)
    dA = np.outer(dz, P["w2"]) * (1 - H ** 2)                        # (n, h)
    G = {"W1": X.T @ dA + 2 * lam * P["W1"], "b1": dA.sum(0),
         "w2": H.T @ dz + 2 * lam * P["w2"], "b2": np.array([dz.sum()])}
    return float(L), G


def fit(X, y, h=32, lam=1e-3, lr=0.01, steps=1500, seed=6630, record=False):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    P = init(X.shape[1], h, seed)
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(v) for k, v in P.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, steps + 1):
        L, G = loss_grad(P, X, y, lam)
        for k in KEYS:
            m[k] = b1 * m[k] + (1 - b1) * G[k]
            v[k] = b2 * v[k] + (1 - b2) * G[k] ** 2
            P[k] = P[k] - lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
        if record:
            hist.append(L)
    return (P, np.array(hist)) if record else P


def predict_proba(P, X):
    return 0.5 * (1 + np.tanh(0.5 * forward(P, np.asarray(X, dtype=float))[1]))


def predict(P, X):
    return (predict_proba(P, X) >= 0.5).astype(int)


def pack(P):
    return np.concatenate([P[k].ravel() for k in KEYS])


def unpack(theta, like):
    out, i = {}, 0
    for k in KEYS:
        out[k] = theta[i:i + like[k].size].reshape(like[k].shape)
        i += like[k].size
    return out
