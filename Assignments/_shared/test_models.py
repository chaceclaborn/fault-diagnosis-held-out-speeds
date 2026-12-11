"""Gradient checks, toy sanity checks, and (if installed) sklearn oracle checks.

Run:  .venv/Scripts/python.exe Assignments/_shared/test_models.py
sklearn is used ONLY as a reference oracle; the checks are skipped if absent.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import linreg, logreg, knn, kmeans, naive_bayes, tree, svm, mlp  # noqa: E402

rng = np.random.default_rng(6630)


def grad_check(f, theta, analytic, eps=1e-5):
    g = analytic(theta)
    num = np.zeros_like(theta, dtype=float)
    for i in range(theta.size):
        old = theta[i]
        theta[i] = old + eps; hi = f(theta)
        theta[i] = old - eps; lo = f(theta)
        theta[i] = old
        num[i] = (hi - lo) / (2 * eps)
    return np.max(np.abs(g - num) / np.maximum(1e-8, np.abs(g) + np.abs(num)))


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def main():
    ok = True
    X = linreg.add_bias(rng.normal(size=(40, 3)))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.1 * rng.normal(size=40)
    w = rng.normal(size=4)

    e = grad_check(lambda t: linreg.loss(t, X, y), w.copy(), lambda t: linreg.grad(t, X, y))
    ok &= report("linreg gradient check", e < 1e-7, f"rel err {e:.2e}")
    w_cf = linreg.fit_closed_form(X, y)
    w_gd, hist = linreg.fit_gd(X, y, lr=0.05, epochs=5000, record=True)
    ok &= report("linreg closed-form == GD", np.allclose(w_cf, w_gd, atol=1e-4), f"max gap {np.abs(w_cf-w_gd).max():.2e}")
    ok &= report("linreg loss monotone", np.all(np.diff(hist) <= 1e-12))

    yb = (X @ np.array([0.0, 1.5, -1.0, 0.5]) > 0).astype(float)   # separable on purpose
    e = grad_check(lambda t: logreg.loss(t, X, yb, ridge=0.01), w.copy(), lambda t: logreg.grad(t, X, yb, ridge=0.01))
    ok &= report("logreg gradient check (ridge)", e < 1e-7, f"rel err {e:.2e}")
    w_l, hist = logreg.fit_gd(X, yb, lr=0.5, epochs=3000, record=True)
    ok &= report("logreg loss monotone", np.all(np.diff(hist) <= 1e-12))
    ok &= report("logreg overfits 40 pts", (logreg.predict(w_l, X) == yb).mean() > 0.95)

    Xtr = rng.normal(size=(50, 2)); ytr = (Xtr[:, 0] > 0).astype(int)
    ok &= report("knn 1-NN recovers itself", np.all(knn.predict_classification(Xtr, Xtr, ytr, k=1) == ytr))

    blobs = np.r_[rng.normal(0, 0.3, (60, 2)), rng.normal(5, 0.3, (60, 2)), rng.normal([0, 5], 0.3, (60, 2))]
    truth = np.repeat([0, 1, 2], 60)
    C, lab, J = kmeans.fit(blobs, 3)
    ok &= report("kmeans 3 blobs purity", kmeans.purity(lab, truth) == 1.0, f"purity {kmeans.purity(lab, truth):.3f}")

    # ---- naive Bayes, tree, forest, linear SVM, MLP ----
    Xn = rng.normal(size=(200, 4)); yn2 = (Xn[:, 0] + 0.5 * Xn[:, 1] > 0).astype(int)
    nb = naive_bayes.fit(Xn, yn2)
    ok &= report("naive Bayes > 85% on a linear toy", (naive_bayes.predict(nb, Xn) == yn2).mean() > 0.85)
    t = tree.fit(Xn, yn2)
    ok &= report("tree memorises its training set", np.all(tree.predict(t, Xn) == yn2))
    t1 = tree.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    ok &= report("tree 2-point split at 0.5", t1[0][1] == 0.5 and t1[0][0] == 0)
    rf = tree.forest_fit(Xn, yn2, n_trees=30)
    ok &= report("forest > 90% train accuracy", (tree.forest_predict(rf, Xn) == yn2).mean() > 0.9)

    ys = np.where(yb > 0, 1.0, -1.0)
    e = grad_check(lambda t: svm.loss(t, X, ys, 0.01), w.copy(), lambda t: svm.grad(t, X, ys, 0.01))
    ok &= report("svm gradient check", e < 1e-6, f"rel err {e:.2e}")
    w_s, hist = svm.fit_gd(X, ys, lr=0.05, epochs=20000, lam=0.01, record=True)
    ok &= report("svm loss monotone", np.all(np.diff(hist) <= 1e-12))
    w_sn = svm.fit_newton(X, ys, lam=0.01)
    ok &= report("svm Newton == long GD", np.allclose(w_sn, w_s, atol=1e-4), f"max gap {np.abs(w_sn-w_s).max():.2e}")
    w_ln = logreg.fit_newton(X, yb, ridge=0.01)
    w_lg = logreg.fit_gd(X, yb, lr=0.5, epochs=50000, ridge=0.01)
    ok &= report("logreg Newton == long GD", np.allclose(w_ln, w_lg, atol=1e-4), f"max gap {np.abs(w_ln-w_lg).max():.2e}")

    P0 = mlp.init(3, 5, seed=1)
    Xm = rng.normal(size=(30, 3)); ym = (Xm[:, 0] * Xm[:, 1] > 0).astype(float)   # XOR-like: needs the hidden layer
    th = mlp.pack(P0)
    e = grad_check(lambda t: mlp.loss_grad(mlp.unpack(t, P0), Xm, ym, 0.01)[0], th.copy(),
                   lambda t: mlp.pack(mlp.loss_grad(mlp.unpack(t, P0), Xm, ym, 0.01)[1]))
    ok &= report("mlp gradient check", e < 1e-7, f"rel err {e:.2e}")
    Pm, hist = mlp.fit(Xm, ym, h=16, lam=0.0, lr=0.02, steps=3000, record=True)
    ok &= report("mlp overfits 30 XOR points", (mlp.predict(Pm, Xm) == ym).mean() == 1.0, f"final loss {hist[-1]:.3f}")

    try:
        from sklearn.naive_bayes import GaussianNB                       # oracle only
        from sklearn.tree import DecisionTreeClassifier                  # oracle only
        ref = GaussianNB().fit(Xn, yn2)
        ok &= report("naive Bayes vs sklearn oracle", np.all(ref.predict(Xn) == naive_bayes.predict(nb, Xn)))
        Xq = rng.normal(size=(300, 4))
        refd = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xn, yn2)
        agree = (refd.predict(Xq) == tree.predict(tree.fit(Xn, yn2, max_depth=3), Xq)).mean()
        ok &= report("tree vs sklearn oracle (depth 3)", agree > 0.97, f"agree {agree:.1%}")
    except ImportError:
        print("[SKIP] sklearn not installed - oracle checks skipped")

    try:
        from sklearn.linear_model import LinearRegression, LogisticRegression   # oracle only
        ref = LinearRegression(fit_intercept=False).fit(X, y)
        ok &= report("linreg vs sklearn oracle", np.allclose(w_cf, ref.coef_, atol=1e-6))
        yn = (X @ np.array([0.0, 1.5, -1.0, 0.5]) + 0.8 * rng.normal(size=40) > 0).astype(float)  # noisy so the MLE is finite
        refl = LogisticRegression(penalty=None, fit_intercept=False, tol=1e-10, max_iter=20000).fit(X, yn)
        w_l2 = logreg.fit_gd(X, yn, lr=0.5, epochs=30000)
        ok &= report("logreg vs sklearn oracle", np.allclose(w_l2, refl.coef_.ravel(), atol=1e-2), f"max gap {np.abs(w_l2-refl.coef_.ravel()).max():.2e}")
    except ImportError:
        print("[SKIP] sklearn not installed - oracle checks skipped")

    print("\nALL PASS" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
