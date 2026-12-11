"""Checks for gp.py: finite-difference gradient of the log marginal likelihood, toy sanity checks, LOO
against brute force, and (if installed) an sklearn oracle.

Run:  .venv/Scripts/python.exe Assignments/_shared/test_gp.py
sklearn is used ONLY as a reference oracle; that check is skipped if it is absent.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gp  # noqa: E402

rng = np.random.default_rng(6630)


def grad_check(f, theta, analytic, eps=1e-3):
    """Max relative error, analytic gradient against a five-point central difference.

    The five-point stencil (error O(eps^4)) is used instead of the two-point one because log|K| and
    y'K^-1y carry roundoff of about 1e-13 when K is ill-conditioned; with two points at eps=1e-5 that
    roundoff alone puts a correct gradient at ~5e-7. Five points at eps=1e-3 keep both errors < 1e-10.
    """
    g = analytic(theta)
    num = np.zeros_like(theta, dtype=float)
    for i in range(theta.size):
        old = theta[i]
        v = []
        for h in (-2, -1, 1, 2):
            theta[i] = old + h * eps
            v.append(f(theta))
        theta[i] = old
        num[i] = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * eps)
    return float(np.max(np.abs(g - num) / np.maximum(1e-8, np.abs(g) + np.abs(num))))


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def toy(m=30, seed=0):
    r = np.random.default_rng(seed)
    s = np.sort(r.uniform(-0.3, 0.3, m))                         # (m,) centered log speed, decades
    y = 2.0 * s + 0.4 * np.sin(s / 0.06) + 0.1 * r.normal(size=m)   # (m,) line + bumps + noise
    return s, (y - y.mean()) / y.std()


def gradient_errors(n_points=20):
    """Max relative error of the analytic gradient over random theta and data. Returns the worst."""
    worst = 0.0
    for k in range(n_points):
        s, y = toy(12 + k, seed=k)
        th = np.log([rng.uniform(0.2, 2), rng.uniform(0.2, 5), rng.uniform(0.1, 2), rng.uniform(0.03, 0.5),
                     rng.uniform(0.05, 1)])
        worst = max(worst, grad_check(lambda t: gp.log_ml(t, s, y)[0], th.copy(), lambda t: gp.log_ml(t, s, y)[1]))
    return worst


def main():
    ok = True
    e = gradient_errors()
    ok &= report("log marginal likelihood gradient, 20 random problems", e < 1e-7, f"max rel err {e:.1e}")

    s, y = toy()
    th, ll = gp.fit(s, y)
    pg = np.abs(gp.projected_grad(th, s, y)).max()
    ok &= report("fit reaches a constrained stationary point", pg < 1e-4, f"|projected grad| {pg:.1e}")
    r = np.random.default_rng(1)                                 # pure noise, dense: the length scale runs to its bound
    s2 = np.sort(r.uniform(-0.3, 0.3, 80))
    y2 = r.normal(size=80)
    th2, _ = gp.fit(s2, (y2 - y2.mean()) / y2.std())
    pg2 = np.abs(gp.projected_grad(th2, s2, (y2 - y2.mean()) / y2.std())).max()
    ok &= report("fit with parameters held at the box still converges", pg2 < 1e-4,
                 f"|projected grad| {pg2:.1e}, at bound: {((th2 <= gp.LO + 1e-9) | (th2 >= gp.HI - 1e-9)).sum()} of 5")
    for d in (-0.2, 0.2):                                        # no other start does better
        ll2 = gp.log_ml(np.clip(th + d, gp.LO, gp.HI), s, y)[0]
        ok &= report(f"optimum beats a perturbed theta ({d:+})", ll >= ll2, f"{ll:.4f} >= {ll2:.4f}")
    sn = np.exp(th[4])
    ok &= report("noise estimate near the true 0.1 / sd(y)", 0.3 < sn / (0.1 / np.std(2.0 * s + 0.4 * np.sin(s / 0.06))) < 3,
                 f"sn {sn:.3f}")

    mu_l, var_l = gp.loo(th, s, y)                               # exact LOO against refitting without each point
    bf = np.array([gp.predict(th, np.delete(s, i), np.delete(y, i), s[i:i + 1])[0][0] for i in range(len(s))])
    bv = np.array([gp.predict(th, np.delete(s, i), np.delete(y, i), s[i:i + 1])[1][0] for i in range(len(s))])
    ok &= report("closed-form leave-one-out = brute force", np.allclose(mu_l, bf, atol=1e-8) and np.allclose(var_l, bv, rtol=1e-6),
                 f"max |dmu| {np.abs(mu_l - bf).max():.1e}")

    far = gp.predict(th, s, y, np.array([0.0, 1.0, 2.0]))[1]
    ok &= report("predictive variance grows away from the data", far[0] < far[1] < far[2], str(np.round(far, 3)))

    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel as C, DotProduct, RBF, WhiteKernel
    except ImportError:
        print("[SKIP] sklearn oracle (not installed)")
    else:
        # sklearn used ONLY as a reference oracle. Same kernel, written in its parametrization:
        # C(sl^2) * DotProduct(sigma_0 = sc / sl) + C(sf^2) * RBF(ell) + White(sn^2) == gp.kernel + sn^2 I
        sc, sl, sf, ell, sn = np.exp(th)
        k = (C(sl ** 2, "fixed") * DotProduct(sc / sl, "fixed") + C(sf ** 2, "fixed") * RBF(ell, "fixed")
             + WhiteKernel(sn ** 2, "fixed"))
        ref = GaussianProcessRegressor(k, alpha=gp.JIT, optimizer=None).fit(s[:, None], y)
        q = np.linspace(-0.5, 0.5, 9)
        mu_r, sd_r = ref.predict(q[:, None], return_std=True)
        mu_m, var_m = gp.predict(th, s, y, q)
        ok &= report("oracle: log marginal likelihood at the same theta", abs(ref.log_marginal_likelihood_value_ - ll) < 1e-6,
                     f"mine {ll:.6f} sklearn {ref.log_marginal_likelihood_value_:.6f}")
        ok &= report("oracle: predictive mean and sd", np.allclose(mu_m, mu_r, atol=1e-6) and np.allclose(np.sqrt(var_m), sd_r, atol=1e-6),
                     f"max |dmu| {np.abs(mu_m - mu_r).max():.1e}  max |dsd| {np.abs(np.sqrt(var_m) - sd_r).max():.1e}")
        kfree = (C(1.0) * DotProduct(1.0) + C(0.25) * RBF(0.1, (0.01, 3.0)) + WhiteKernel(0.09, (1e-6, 100)))
        opt = GaussianProcessRegressor(kfree, alpha=gp.JIT, n_restarts_optimizer=5, random_state=0).fit(s[:, None], y)
        ok &= report("oracle: sklearn's own optimum is no better than mine", opt.log_marginal_likelihood_value_ <= ll + 1e-3,
                     f"mine {ll:.4f} sklearn {opt.log_marginal_likelihood_value_:.4f}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
