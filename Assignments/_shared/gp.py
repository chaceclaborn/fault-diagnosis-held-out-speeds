"""Gaussian-process regression on one input, from scratch in NumPy, hyper-parameters by maximum marginal likelihood.

Used by Project/vibration/calibration.py as the healthy reference: one GP per feature, feature value
against log10 shaft speed, fit on the healthy run-up rows only. Checks: test_gp.py.

Model (inputs s are 1-D and centered by the caller; targets y standardized by the caller)
    y_i = f(s_i) + e_i,   f ~ GP(0, k),   e_i ~ N(0, sn^2)
    k(s, s') = sc^2 + sl^2 * s * s' + sf^2 * exp(-(s - s')^2 / (2 ell^2))
               constant     straight line         smooth bumps (resonances)
    K = k(S, S) + sn^2 I                                           (m, m)
The constant + line part lets the GP extrapolate as a straight line in log speed (a power law), as the
kernel line does; the squared-exponential part bends it.

Log marginal likelihood, theta = log(sc, sl, sf, ell, sn)          (5,)
    L(theta) = -1/2 y' K^-1 y - 1/2 log|K| - m/2 log(2 pi)
Gradient (Rasmussen & Williams eq. 5.9), alpha = K^-1 y:
    dL/dtheta_p = 1/2 tr( (alpha alpha' - K^-1) dK/dtheta_p )
    dK/dlog sc  = 2 sc^2 11'          dK/dlog sl = 2 sl^2 s s'
    dK/dlog sf  = 2 K_se              dK/dlog ell = K_se * (s_i - s_j)^2 / ell^2
    dK/dlog sn  = 2 sn^2 I
Prediction at s*:  mu = k*' alpha,  var_y = k(s*, s*) - k*' K^-1 k* + sn^2   (noise included: it is
the spread of a new healthy observation, not of the curve).
Leave-one-out (R&W eq. 5.12), exact and free given K^-1:  mu_-i = y_i - alpha_i / [K^-1]_ii,
var_-i = 1 / [K^-1]_ii.

Optimizer: BFGS with Armijo backtracking on theta, clipped to a box, several starts in ell; the best
marginal likelihood wins. Written here so nothing but NumPy is used.
"""

import numpy as np

JIT = 1e-8                                                       # fixed jitter on the diagonal, not a parameter
LO = np.log([1e-3, 1e-3, 1e-3, 0.01, 1e-3])                      # box on theta: sc, sl, sf, ell (decades), sn
HI = np.log([1e2, 1e3, 1e2, 3.0, 10.0])
STARTS = (0.03, 0.1, 0.3)                                        # initial length scales, decades of speed


def kernel(theta, s1, s2):
    """(q, m) noise-free covariance between inputs s1 (q,) and s2 (m,)."""
    sc, sl, sf, ell, _ = np.exp(theta)
    return sc ** 2 + sl ** 2 * np.outer(s1, s2) + sf ** 2 * np.exp(-0.5 * (s1[:, None] - s2[None, :]) ** 2 / ell ** 2)


def _parts(theta, s):
    """K (m, m) with noise, and its five derivatives dK/dtheta_p, each (m, m)."""
    sc, sl, sf, ell, sn = np.exp(theta)
    m = len(s)
    D2 = (s[:, None] - s[None, :]) ** 2                          # (m, m)
    Kse = sf ** 2 * np.exp(-0.5 * D2 / ell ** 2)                 # (m, m)
    SS = np.outer(s, s)                                          # (m, m)
    I = np.eye(m)
    K = sc ** 2 + sl ** 2 * SS + Kse + (sn ** 2 + JIT) * I
    dK = (2 * sc ** 2 * np.ones((m, m)), 2 * sl ** 2 * SS, 2 * Kse, Kse * D2 / ell ** 2, 2 * sn ** 2 * I)
    return K, dK


def log_ml(theta, s, y):
    """Log marginal likelihood (scalar) and its gradient (5,) at theta. s, y: (m,)."""
    K, dK = _parts(theta, s)
    L = np.linalg.cholesky(K)                                    # (m, m) lower
    Li = np.linalg.solve(L, np.eye(len(s)))                      # (m, m) L^-1
    Kinv = Li.T @ Li                                             # (m, m)
    a = Kinv @ y                                                 # (m,) alpha
    ll = -0.5 * y @ a - np.log(np.diag(L)).sum() - 0.5 * len(s) * np.log(2 * np.pi)
    W = np.outer(a, a) - Kinv                                    # (m, m) symmetric
    g = np.array([0.5 * np.sum(W * d) for d in dK])              # tr(W dK) = sum(W * dK) for symmetric W
    return float(ll), g


def _active(x, g):
    """Coordinates held by the box: at a bound with the descent direction (-g) pointing out of it."""
    return ((x <= LO + 1e-12) & (g > 0)) | ((x >= HI - 1e-12) & (g < 0))


def projected_grad(theta, s, y):
    """Gradient of L with the bound-held coordinates zeroed (KKT residual): 0 at a constrained maximum."""
    _, g = log_ml(theta, s, y)
    return np.where(_active(theta, -g), 0.0, g)


def _bfgs_max(f, x0, iters=500):
    """Maximize f (returns value, gradient) inside the box [LO, HI]: minimize -f by projected BFGS.
    Coordinates held at a bound are frozen and the inverse Hessian restarts whenever that set changes."""
    x = np.clip(x0, LO, HI)
    v, g = f(x)
    v, g = -v, -g
    d = len(x)
    H, act_prev = np.eye(d), None
    for _ in range(iters):
        act = _active(x, g)
        if act_prev is None or (act != act_prev).any():
            H = np.eye(d)
        act_prev = act
        gf = np.where(act, 0.0, g)                               # (d,) projected gradient
        if np.abs(gf).max() < 1e-7:
            break
        p = -H @ gf
        p[act] = 0.0
        if gf @ p >= 0:                                          # not a descent direction: steepest descent
            H, p = np.eye(d), -gf
        t = 1.0
        while True:
            xn = np.clip(x + t * p, LO, HI)
            step = xn - x
            if g @ step < 0:
                vn, gn = f(xn)
                vn, gn = -vn, -gn
                if vn <= v + 1e-4 * (g @ step):                  # Armijo on the projected step
                    break
            t *= 0.5
            if t < 1e-14:
                return x
        yv = gn - g
        sy = step @ yv
        if sy > 1e-12:                                           # BFGS update of the inverse Hessian
            rho = 1.0 / sy
            V = np.eye(d) - rho * np.outer(step, yv)
            H = V @ H @ V.T + rho * np.outer(step, step)
        x, v, g = xn, vn, gn
    return x


def fit(s, y, starts=STARTS):
    """theta (5,) maximizing the marginal likelihood, best of several starts, and that log likelihood."""
    best = None
    for ell in starts:
        th = _bfgs_max(lambda t: log_ml(t, s, y), np.log([1.0, 1.0, 0.5, ell, 0.3]))
        ll = log_ml(th, s, y)[0]
        if best is None or ll > best[1]:
            best = (th, ll)
    return best


def predict(theta, s, y, s_star):
    """Predictive mean (q,) and variance of a new observation (q,) at s_star (q,)."""
    K, _ = _parts(theta, s)
    L = np.linalg.cholesky(K)
    Ks = kernel(theta, s_star, s)                                # (q, m)
    a = np.linalg.solve(L.T, np.linalg.solve(L, y))              # (m,)
    V = np.linalg.solve(L, Ks.T)                                 # (m, q)
    var = _kdiag(theta, s_star) - (V ** 2).sum(0) + np.exp(theta[4]) ** 2   # (q,) curve variance + noise
    return Ks @ a, np.maximum(var, 1e-12)


def _kdiag(theta, s):
    sc, sl, sf, _, _ = np.exp(theta)
    return sc ** 2 + sl ** 2 * s ** 2 + sf ** 2                  # (q,)


def loo(theta, s, y):
    """Exact leave-one-out predictive mean (m,) and variance (m,) for every training point."""
    K, _ = _parts(theta, s)
    Kinv = np.linalg.inv(K)
    a = Kinv @ y
    d = np.diag(Kinv)
    return y - a / d, 1.0 / d
