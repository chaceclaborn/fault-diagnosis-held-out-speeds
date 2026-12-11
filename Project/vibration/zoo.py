"""Classic-model baseline zoo: 7 from-scratch models x 4 feature recipes x every split.

Run:  .venv/Scripts/python.exe Project/vibration/zoo.py
Reads the healthy and imbalance rows of Project/data/features_all.npz (features_all.py: the
notebook's recipes, at the true 51.2 kHz sample rate, one row per run).
Writes Project/zoodata.js (window.ZOO) for dataset_map.html.

Every model is the NumPy version in Assignments/_shared. sklearn appears only as
an oracle (agreement check) and as one clearly labelled reference row (RBF SVM),
because that is the SVM most MAFAULDA papers report.

Hyper-parameters are fixed up front and never tuned on a test split.
Features are z-scored with training-split statistics only.
Score: balanced accuracy, mean of the two per-class recalls (0.50 = guessing).
Interval: 95% bootstrap over test records, stratified by class.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import knn, linreg, logreg, mlp, naive_bayes, svm, tree      # noqa: E402

SEED = 6630
_A = np.load(HERE.parent / "data" / "features_all.npz")
_K = np.isin(_A["fault"], ["normal", "imbalance"])
D = {k: _A[k][_K] for k in ("time", "hz", "order", "shaft_hz", "fault", "severity")}
y = (D["fault"] == "imbalance").astype(int)                     # (382,) 1 = imbalance
hz = D["shaft_hz"].astype(float)                                # measured from the tach

O = D["order"].reshape(len(y), 6, 20)                           # (n, 6 channels, 20 orders)
I1 = 1                                                          # ORDERS = 0.5, 1.0, ... -> order 1 is column 1
keep = [i for i in range(20) if i != I1]
RECIPES = {
    "time stats":   D["time"],                                  # (n, 18)  RMS, kurtosis, crest x 6
    "hertz bands":  D["hz"],                                    # (n, 120) log10 band amplitude
    "shaft orders": D["order"],                                 # (n, 120) log10 amplitude at k x shaft
    "order ratios": (O - O[:, :, [I1]])[:, :, keep].reshape(len(y), -1),   # (n, 114) log10 A_k/A_1
}


def bias(X):
    return np.c_[np.ones(len(X)), X]


MODELS = {
    "logistic regression": lambda Xtr, ytr, Xte: logreg.predict(logreg.fit_newton(bias(Xtr), ytr, ridge=1e-3), bias(Xte)),
    "k-nearest neighbours": lambda Xtr, ytr, Xte: knn.predict_classification(Xte, Xtr, ytr, k=5),
    "naive Bayes":          lambda Xtr, ytr, Xte: naive_bayes.predict(naive_bayes.fit(Xtr, ytr), Xte),
    "decision tree":        lambda Xtr, ytr, Xte: tree.predict(tree.fit(Xtr, ytr, max_depth=5), Xte),
    "random forest":        lambda Xtr, ytr, Xte: tree.forest_predict(tree.forest_fit(Xtr, ytr, n_trees=100, seed=SEED), Xte),
    "linear SVM":           lambda Xtr, ytr, Xte: (svm.predict(svm.fit_newton(bias(Xtr), 2.0 * ytr - 1, lam=1e-3), bias(Xte)) > 0).astype(int),
    "neural net":           lambda Xtr, ytr, Xte: mlp.predict(mlp.fit(Xtr, ytr, h=32, lam=1e-3, lr=0.01, steps=1500, seed=SEED), Xte),
}


def rbf_svm(Xtr, ytr, Xte):
    from sklearn.svm import SVC                                 # library reference row, labelled as such
    return SVC(kernel="rbf", C=1.0, gamma="scale").fit(Xtr, ytr).predict(Xte)


ALL = dict(MODELS, **{"RBF SVM (sklearn)": rbf_svm})


def bal_acc(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in (0, 1)]))


def run(model, X, tr, te, rng, n_boot=1000):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12                # train statistics only
    p = np.asarray(ALL[model]((X[tr] - mu) / sd, y[tr], (X[te] - mu) / sd)).astype(int)
    t = y[te]
    i0, i1 = np.flatnonzero(t == 0), np.flatnonzero(t == 1)
    draws = [bal_acc(p[s], t[s]) for s in
             (np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))] for _ in range(n_boot))]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"acc": round(bal_acc(p, t), 4), "ci": [round(lo, 4), round(hi, 4)],
            "healthy_recall": round(float((p[t == 0] == 0).mean()), 4),
            "fault_recall": round(float((p[t == 1] == 1).mean()), 4), "pred": p}


def splits():
    rng = np.random.default_rng(SEED)
    tr = np.zeros(len(y), bool)
    for c in (0, 1):                                            # stratified 70 / 30 shuffle
        idx = rng.permutation(np.flatnonzero(y == c))
        tr[idx[: int(round(0.7 * len(idx)))]] = True
    cut = np.median(hz)
    return {"shuffled": (tr, ~tr), "slow to fast": (hz <= cut, hz > cut),
            "fast to slow": (hz > cut, hz <= cut)}, float(60 * cut)


def oracle(X, tr, te):
    """sklearn used ONLY as a reference oracle for the from-scratch models."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    A, B, n = (X[tr] - mu) / sd, (X[te] - mu) / sd, tr.sum()
    ref = {
        "logistic regression": LogisticRegression(C=1 / (2e-3 * n), max_iter=20000),
        "k-nearest neighbours": KNeighborsClassifier(5),
        "naive Bayes": GaussianNB(),
        "decision tree": DecisionTreeClassifier(max_depth=5, random_state=0),
        "random forest": RandomForestClassifier(100, random_state=0),
        "linear SVM": LinearSVC(C=1 / (2e-3 * n), intercept_scaling=1000, dual=False, tol=1e-10, max_iter=200000),
        "neural net": MLPClassifier((32,), activation="tanh", alpha=2e-3 * n, max_iter=3000, random_state=0),   # non-convex: agreement is not expected to be exact
    }
    out = {}
    for name, m in ref.items():
        mine = np.asarray(MODELS[name](A, y[tr], B)).astype(int)
        theirs = m.fit(A, y[tr]).predict(B)
        out[name] = {"agree": round(float((mine == theirs).mean()), 4),
                     "mine": round(bal_acc(mine, y[te]), 4), "sklearn": round(bal_acc(theirs, y[te]), 4)}
    return out


def main():
    rng = np.random.default_rng(SEED)
    S, cut_rpm = splits()
    res = {s: {r: {} for r in RECIPES} for s in S}
    outputs = {s: {"rpm": [round(float(60 * v)) for v in hz[te]], "y": y[te].tolist(), "mass": D["severity"][te].tolist(),
                   "pred": {r: {} for r in RECIPES}} for s, (tr, te) in S.items() if s != "shuffled"}   # every test run's verdict
    fit_time = {}
    for s, (tr, te) in S.items():
        for r, X in RECIPES.items():
            for m in ALL:
                t0 = time.perf_counter()
                res[s][r][m] = run(m, X, tr, te, rng)
                pred = res[s][r][m].pop("pred")
                if s in outputs:
                    outputs[s]["pred"][r][m] = pred.tolist()
                if s == "shuffled" and r == "hertz bands":
                    fit_time[m] = round(time.perf_counter() - t0, 3)
            print(f"{s:<13}{r:<14}" + " ".join(f"{res[s][r][m]['acc']:.2f}" for m in ALL))

    order = np.argsort(hz)                                      # extrapolation sweep, as in the notebook
    tr = np.zeros(len(y), bool)
    tr[order[: len(y) // 3]] = True
    bands = np.array_split(order[len(y) // 3:], 6)
    top = hz[tr].max()
    sweep = {"gap_rpm": [round(float(60 * (hz[b].mean() - top))) for b in bands],
             "healthy": [int((y[b] == 0).sum()) for b in bands],
             "train_rpm": [round(float(60 * hz[tr].min())), round(float(60 * top))], "acc": {}}
    for r, X in RECIPES.items():
        sweep["acc"][r] = {}
        for m in ALL:
            accs = []
            for b in bands:
                te = np.zeros(len(y), bool)
                te[b] = True
                accs.append(run(m, X, tr, te, rng, n_boot=1)["acc"])
            sweep["acc"][r][m] = accs
        print(f"sweep {r:<14}" + " | ".join(f"{m[:6]} " + " ".join(f"{a:.2f}" for a in v) for m, v in sweep["acc"][r].items()))

    # which channels carry it: logistic regression on one channel's ratios at a time, train slow -> test fast
    R = RECIPES["order ratios"].reshape(len(y), 6, 19)
    chans = ["under-hang axial", "under-hang radial", "under-hang tangential", "over-hang axial", "over-hang radial", "over-hang tangential"]
    a, b = S["slow to fast"]
    per_channel = {ch: {"ratios": run("logistic regression", R[:, c], a, b, rng, n_boot=1)["acc"],
                        "orders": run("logistic regression", O[:, c], a, b, rng, n_boot=1)["acc"]} for c, ch in enumerate(chans)}
    for ch, v in per_channel.items():
        print(f"channel {ch:<22} ratios {v['ratios']:.2f}   orders {v['orders']:.2f}")

    # control: drop the over-hang axial channel, whose level jumps between recording sessions (pagedata.py)
    keep_ch = [0, 1, 2, 4, 5]
    no_ohax = {r: {s: run("logistic regression", X.reshape(len(y), 6, -1)[:, keep_ch].reshape(len(y), -1), a2, b2, rng, n_boot=1)["acc"]
                   for s, (a2, b2) in S.items()} for r, X in RECIPES.items()}
    for r, v in no_ohax.items():
        print(f"no over-hang axial  {r:<14}" + "  ".join(f"{s} {a2:.2f}" for s, a2 in v.items()))
    # stronger control: drop all three over-hang channels, keep only the under-hang bearing
    no_oh = {r: {s: run("logistic regression", X.reshape(len(y), 6, -1)[:, [0, 1, 2]].reshape(len(y), -1), a2, b2, rng, n_boot=1)["acc"]
                 for s, (a2, b2) in S.items()} for r, X in RECIPES.items()}
    for r, v in no_oh.items():
        print(f"under-hang only     {r:<14}" + "  ".join(f"{s} {a2:.2f}" for s, a2 in v.items()))

    # control: is the speed split just harder because it trains on less? Train on a random half with the
    # same class counts as the slow half, test on the other half; 20 draws, logistic regression.
    a, b = S["slow to fast"]
    ctrl = {}
    for r, X in RECIPES.items():
        accs = []
        for k in range(20):
            g, tr = np.random.default_rng(SEED + k), np.zeros(len(y), bool)
            for c in (0, 1):
                idx = g.permutation(np.flatnonzero(y == c))
                tr[idx[: int((a & (y == c)).sum())]] = True
            accs.append(run("logistic regression", X, tr, ~tr, rng, n_boot=1)["acc"])
        ctrl[r] = {"rand": round(float(np.mean(accs)), 4), "sd": round(float(np.std(accs)), 4),
                   "speed": res["slow to fast"][r]["logistic regression"]["acc"]}
        print(f"control {r:<14} random half {ctrl[r]['rand']:.3f} +/- {ctrl[r]['sd']:.3f}   slow half {ctrl[r]['speed']:.3f}")

    # how much speed is still in each recipe: ridge regression of RPM, 5-fold, R^2 (1 = all of it)
    fold = np.random.default_rng(SEED).permutation(len(y)) % 5
    speed_r2 = {}
    for r, X in RECIPES.items():
        pred = np.zeros(len(y))
        for k in range(5):
            tr, te = fold != k, fold == k
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            w = linreg.fit_closed_form(linreg.add_bias((X[tr] - mu) / sd), 60 * hz[tr], ridge=1.0)
            pred[te] = linreg.predict(w, linreg.add_bias((X[te] - mu) / sd))
        speed_r2[r] = round(float(1 - np.sum((pred - 60 * hz) ** 2) / np.sum((60 * hz - 60 * hz.mean()) ** 2)), 3)
    print("speed R^2 by recipe:", speed_r2)

    orc = {s: oracle(RECIPES["hertz bands"], *S[s]) for s in ("shuffled", "slow to fast")}
    for m, o in orc["slow to fast"].items():
        print(f"oracle {m:<22} agree {o['agree']:.1%}   mine {o['mine']:.3f}   sklearn {o['sklearn']:.3f}")

    out = {"models": list(ALL), "recipes": list(RECIPES), "splits": list(S), "cut_rpm": round(cut_rpm),
           "n": {s: [int(tr.sum()), int(te.sum()), int((y[te] == 0).sum())] for s, (tr, te) in S.items()},
           "res": res, "sweep": sweep, "oracle": orc, "fit_time": fit_time, "per_channel": per_channel, "no_ohax": no_ohax,
           "ctrl": ctrl, "speed_r2": speed_r2, "no_oh": no_oh, "outputs": outputs,
           "recipe_dims": {r: int(X.shape[1]) for r, X in RECIPES.items()}}
    (HERE.parent / "zoodata.js").write_text("window.ZOO=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("wrote zoodata.js")


if __name__ == "__main__":
    main()
