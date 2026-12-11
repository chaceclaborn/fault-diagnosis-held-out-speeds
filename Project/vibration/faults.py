"""Beyond imbalance: every MAFAULDA fault, the same from-scratch models, the same speed splits.

Run:  .venv/Scripts/python.exe Project/vibration/faults.py
Reads Project/data/features_all.npz (features_all.py). Writes Project/faultdata.js (window.FAULTS).

Tasks
  6-class    which condition is this run: healthy, imbalance, horizontal misalignment, vertical
             misalignment, underhang bearing, overhang bearing. Score: balanced accuracy, the mean
             recall over the six classes (chance = 1/6).
  per fault  healthy vs one fault, balanced accuracy (chance = 0.50).
Recipes
  the four from zoo.py, plus envelope features for bearings (features_all.py):
  orders + envelope        raw log peaks at shaft orders and at bearing defect orders
  ratios + envelope ratios the proposed set: shaft orders / 1x and envelope peaks / envelope RMS,
                           so both halves are level-free
Splits as zoo.py: stratified 70/30 shuffle, slow -> fast and fast -> slow at the median speed,
and the extrapolation sweep (train on the slowest third, test six bands above it).
Binary models (logistic regression, linear SVM, neural net) go multi-class one-vs-rest: one model
per class, pick the class whose model scores highest. kNN, naive Bayes and the trees are natively
multi-class. Hyper-parameters fixed up front, z-scoring on training rows only.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import knn, logreg, mlp, naive_bayes, svm, tree      # noqa: E402

SEED = 6630
D = np.load(HERE.parent / "data" / "features_all.npz")
CLASSES = ["normal", "imbalance", "horizontal-misalignment", "vertical-misalignment", "underhang", "overhang"]
NAMES = ["healthy", "imbalance", "horizontal misalignment", "vertical misalignment", "underhang bearing", "overhang bearing"]
K = len(CLASSES)
y = np.array([CLASSES.index(f) for f in D["fault"]])            # (n,) 0..5
n = len(y)
hz = D["shaft_hz"].astype(float)

O = D["order"].reshape(n, 6, 20)                                # log10 peak at 0.5x ... 10x
keep = [i for i in range(20) if i != 1]                         # column 1 is 1x
E = D["envelope"].reshape(n, 6, 3, 8)                           # log10 envelope peak: channel, band, defect order
R_ord = (O - O[:, :, [1]])[:, :, keep].reshape(n, -1)           # (n, 114) log10 A_k / A_1
R_env = (E - D["env_rms"].reshape(n, 6, 3)[..., None]).reshape(n, -1)   # (n, 144) log10 peak / envelope RMS
RECIPES = {
    "time stats": D["time"],                                    # (n, 18)
    "hertz bands": D["hz"],                                     # (n, 120)
    "shaft orders": D["order"],                                 # (n, 120)
    "orders + envelope": np.c_[D["order"], D["envelope"]],      # (n, 264)
    "order ratios": R_ord,                                      # (n, 114)
    "ratios + envelope ratios": np.c_[R_ord, R_env],            # (n, 258)
}


def bias(X):
    return np.c_[np.ones(len(X)), X]


def ovr(score):
    """score(Xtr, ybin, Xte) -> (m,) margin. Returns a multi-class predictor."""
    return lambda Xtr, ytr, Xte: np.stack([score(Xtr, (ytr == k).astype(int), Xte) for k in range(K)], 1).argmax(1)


MODELS = {
    "logistic regression": ovr(lambda A, t, B: bias(B) @ logreg.fit_newton(bias(A), t, ridge=1e-3)),
    "k-nearest neighbours": lambda A, t, B: knn.predict_classification(B, A, t, k=5),
    "naive Bayes": lambda A, t, B: naive_bayes.predict(naive_bayes.fit(A, t), B),
    "decision tree": lambda A, t, B: tree.predict(tree.fit(A, t, max_depth=8, n_classes=K), B),
    "random forest": lambda A, t, B: tree.forest_predict(tree.forest_fit(A, t, n_trees=100, seed=SEED), B),
    "linear SVM": ovr(lambda A, t, B: bias(B) @ svm.fit_newton(bias(A), 2.0 * t - 1, lam=1e-3)),   # margin, not the +/-1 vote
    "neural net": ovr(lambda A, t, B: mlp.predict_proba(mlp.fit(A, t, h=32, lam=1e-3, lr=0.01, steps=1500, seed=SEED), B)),
}


def bal_acc(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def fit_predict(model, X, tr, te_sets):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12                # training statistics only
    Z = (X - mu) / sd
    te_all = np.flatnonzero(np.any(te_sets, 0))
    p = np.full(n, -1)
    p[te_all] = np.asarray(MODELS[model](Z[tr], y[tr], Z[te_all])).astype(int)
    return p


def score(p, te, rng, labels=y, n_boot=1000):
    t, q = labels[te], p[te]
    out = {"acc": round(bal_acc(q, t), 4),
           "recall": [round(float((q[t == c] == c).mean()), 4) if (t == c).any() else None for c in range(K)],
           "confusion": [[int(((t == a) & (q == b)).sum()) for b in range(K)] for a in range(K)]}
    if n_boot:
        idx = [np.flatnonzero(t == c) for c in np.unique(t)]
        draws = [bal_acc(q[s], t[s]) for s in (np.concatenate([rng.choice(i, len(i)) for i in idx]) for _ in range(n_boot))]
        out["ci"] = [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]
    return out


def splits():
    rng = np.random.default_rng(SEED)
    tr = np.zeros(n, bool)
    for c in range(K):
        idx = rng.permutation(np.flatnonzero(y == c))
        tr[idx[: int(round(0.7 * len(idx)))]] = True
    cut = np.median(hz)
    return {"shuffled": (tr, ~tr), "slow to fast": (hz <= cut, hz > cut), "fast to slow": (hz > cut, hz <= cut)}, float(60 * cut)


def main():
    rng = np.random.default_rng(SEED)
    S, cut_rpm = splits()
    multi = {s: {r: {} for r in RECIPES} for s in S}
    binary = {CLASSES[c]: {s: {r: {} for r in RECIPES} for s in S} for c in range(1, K)}
    outputs = {s: {"rpm": [round(float(60 * v)) for v in hz[te]], "y": y[te].tolist(), "severity": D["severity"][te].tolist(),
                   "pred": {r: {} for r in RECIPES}} for s, (tr, te) in S.items() if s != "shuffled"}   # every test run's verdict
    t0 = time.time()
    for r, X in RECIPES.items():
        for m in MODELS:
            for s, (tr, te) in S.items():
                p = fit_predict(m, X, tr, [te])
                multi[s][r][m] = score(p, te, rng, n_boot=1000 if m in ("logistic regression", "random forest") else 200)
                if s in outputs:
                    outputs[s]["pred"][r][m] = p[te].tolist()
        print(f"{time.time() - t0:5.0f}s  {r:<26}" + "  ".join(
            f"{s[:4]} " + " ".join(f"{multi[s][r][m]['acc']:.2f}" for m in MODELS) for s in S))

    # healthy vs each fault on its own: logistic regression and random forest
    for c in range(1, K):
        rows = (y == 0) | (y == c)
        yb = (y == c).astype(int)
        for s, (tr, te) in S.items():
            for r, X in RECIPES.items():
                for m in ("logistic regression", "random forest"):
                    a, b = tr & rows, te & rows
                    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
                    if m == "logistic regression":
                        w = logreg.fit_newton(bias((X[a] - mu) / sd), yb[a], ridge=1e-3)
                        p = (bias((X[b] - mu) / sd) @ w > 0).astype(int)
                    else:
                        p = tree.forest_predict(tree.forest_fit((X[a] - mu) / sd, yb[a], n_trees=100, seed=SEED), (X[b] - mu) / sd)
                    binary[CLASSES[c]][s][r][m] = round(bal_acc(p, yb[b]), 4)
        print(f"{time.time() - t0:5.0f}s  healthy vs {NAMES[c]:<24} slow->fast LR " +
              " ".join(f"{binary[CLASSES[c]]['slow to fast'][r]['logistic regression']:.2f}" for r in RECIPES))

    # extrapolation sweep: train on the slowest third once, test six bands above it
    order = np.argsort(hz)
    tr = np.zeros(n, bool); tr[order[: n // 3]] = True
    bands = np.array_split(order[n // 3:], 6)
    top = hz[tr].max()
    masks = [np.isin(np.arange(n), b) for b in bands]
    sweep = {"gap_rpm": [round(float(60 * (hz[b].mean() - top))) for b in bands],
             "train_rpm": [round(float(60 * hz[tr].min())), round(float(60 * top))], "acc": {}}
    for r, X in RECIPES.items():
        sweep["acc"][r] = {}
        for m in MODELS:
            p = fit_predict(m, X, tr, masks)
            sweep["acc"][r][m] = [round(bal_acc(p[b], y[b]), 4) for b in bands]
        print(f"{time.time() - t0:5.0f}s  sweep {r:<26}" + " | ".join(m[:6] + " " + " ".join(f"{v:.2f}" for v in a)
                                                                for m, a in sweep["acc"][r].items()))

    # control: drop the over-hang axial channel (its level jumps between recording sessions)
    no_ohax = {r: {s: score(_lr(drop_ohax(X, r), tr2, te2), te2, rng, n_boot=0)["acc"] for s, (tr2, te2) in S.items()}
               for r, X in RECIPES.items()}
    print("no over-hang axial, LR:", no_ohax)

    out = {"classes": CLASSES, "names": NAMES, "counts": [int((y == c).sum()) for c in range(K)],
           "recipes": list(RECIPES), "models": list(MODELS), "splits": list(S), "cut_rpm": round(cut_rpm),
           "n": {s: [int(a.sum()), int(b.sum())] for s, (a, b) in S.items()},
           "multi": multi, "binary": binary, "sweep": sweep, "no_ohax": no_ohax, "outputs": outputs,
           "recipe_dims": {r: int(X.shape[1]) for r, X in RECIPES.items()},
           "rpm_range": [round(float(60 * hz.min())), round(float(60 * hz.max()))],
           "env_bands": D["env_bands"].tolist()}
    (HERE.parent / "faultdata.js").write_text("window.FAULTS=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote faultdata.js in {time.time() - t0:.0f}s")


KEEP_CH = [0, 1, 2, 4, 5]                                       # every accel except the over-hang axial


def drop_ohax(X, r):
    """Remove the over-hang axial columns from a recipe matrix (channel-major blocks)."""
    blocks = {"time stats": [3], "hertz bands": [20], "shaft orders": [20], "order ratios": [19],
              "orders + envelope": [20, 24], "ratios + envelope ratios": [19, 24]}[r]
    out, at = [], 0
    for w in blocks:
        out.append(X[:, at:at + 6 * w].reshape(n, 6, w)[:, KEEP_CH].reshape(n, -1))
        at += 6 * w
    return np.concatenate(out, 1)


def _lr(X, tr, te):
    """one-vs-rest logistic regression on any matrix, for the controls."""
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    Z = (X - mu) / sd
    p = np.full(n, -1)
    p[te] = np.asarray(MODELS["logistic regression"](Z[tr], y[tr], Z[te])).astype(int)
    return p


if __name__ == "__main__":
    main()
