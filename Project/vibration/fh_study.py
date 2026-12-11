"""Second rig: does the MAFAULDA finding hold on another machine, and across recording sessions?

Run:  .venv/Scripts/python.exe Project/vibration/fh_study.py
Reads Project/data/fh_features.npz (fh_features.py). Writes Project/fhdata.js (window.FH).

Data: Fraunhofer EAS unbalance rig (fh_data.py). One row per 20 s speed step. Development set (D): 5
unbalance configurations x 161 speeds x 2 upward passes, 630-2,330 RPM. Evaluation set (E): the same 5
configurations recorded separately, 42 speeds x 2 passes, 1,050-1,950 RPM. Every file is one recording
session, so on this rig a class is also a session, exactly as MAFAULDA's healthy runs were (control D).

Tasks
  detect     healthy (configuration 0) vs unbalanced (1-4). Balanced accuracy, chance 0.50.
  five-way   which configuration, 0-4. Balanced accuracy, chance 0.20.
Recipes (MAFAULDA's, unchanged; three accelerometers)
  time stats, hertz bands, shaft orders, order ratios (attempt 1: every order peak over the 1x peak)
  hertz bands / shaft orders minus the run-up (attempt 3): the healthy development recording's first pass
      plays the healthy run-up, recorded once across every speed. Each feature's healthy curve against
      log10 speed is the attempts.py kernel line (Gaussian, 0.04 decades). Every row is described by its
      difference from that curve at its own speed. The run-up rows are never scored, by any recipe.
  hertz bands + run-up: the raw recipe with the run-up rows added to training as healthy, so it gets the
      same data attempt 3 gets.
  DC offsets (control): each channel's mean. It carries no vibration, so whatever it separates is the
      recording session, not the unbalance.
Splits (train -> test; run-up rows never scored)
  shuffled         stratified 70/30 over development steps: the number usually reported
  dev slow -> dev fast, dev fast -> dev slow   cut at the development median speed
  dev -> eval      new recording sessions, speeds inside the training range
  dev slow -> eval fast, dev fast -> eval slow  new sessions and new speeds
Models: the seven from-scratch NumPy models from Assignments/_shared, as faults.py (one-vs-rest for the
binary ones). Hyper-parameters fixed up front, z-scoring on training rows only. Each cell reports the
median of the seven models with a 95% bootstrap interval (test rows resampled within class, the seven
models scored on the same draw), plus the min and max model.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import knn, logreg, mlp, naive_bayes, svm, tree      # noqa: E402

SEED = 6630
BW = 0.04
D = np.load(HERE.parent / "data" / "fh_features.npz")
n = len(D["cls"])
cls = D["cls"].astype(int)                                       # (n,) configuration 0-4
dev, ev = D["set"] == "D", D["set"] == "E"
rpm = D["rpm"].astype(float)
LS = np.log10(rpm)
REF = dev & (cls == 0) & (D["pass"] == 1)                        # the healthy run-up: 161 steps, every speed
USE = ~REF
CUT = float(np.median(rpm[dev & USE]))
TASKS = {"detect": (cls > 0).astype(int), "five-way": cls}


def healthy_curve(X, ref, bw=BW):
    """(n, d) healthy value of every feature at every row's speed: local line in log10 speed, Gaussian
    weights, through the run-up rows (attempts.healthy_curve)."""
    Xr, sr = X[ref], LS[ref]
    out = np.empty_like(X, dtype=float)
    for i in range(n):
        w = np.exp(-0.5 * ((sr - LS[i]) / bw) ** 2)
        P = np.c_[np.ones(len(sr)), sr - LS[i]]                  # (m, 2)
        PW = P.T * w                                            # (2, m)
        out[i] = np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ Xr)[0]
    return out


O = D["order"].reshape(n, 3, 20)                                 # log10 peak at 0.5x ... 10x, 3 channels
keep = [i for i in range(20) if i != 1]                          # column 1 is 1x
RAW = {
    "time stats": D["time"],                                     # (n, 9)
    "hertz bands": D["hz"],                                      # (n, 60)
    "shaft orders": D["order"],                                  # (n, 60)
    "order ratios": (O - O[:, :, [1]])[:, :, keep].reshape(n, -1),   # (n, 57) log10 A_k / A_1
    "DC offsets (control)": D["dc"],                             # (n, 3)
}
RECIPES = dict(RAW)
RECIPES["hertz bands - run-up"] = RAW["hertz bands"] - healthy_curve(RAW["hertz bands"], REF)
RECIPES["shaft orders - run-up"] = RAW["shaft orders"] - healthy_curve(RAW["shaft orders"], REF)
RECIPES["hertz bands + run-up"] = RAW["hertz bands"]             # same features; the run-up joins training

_rng = np.random.default_rng(SEED)
_shuf_tr = np.zeros(n, bool)
for c in range(5):                                               # stratified 70/30 over development steps
    idx = np.flatnonzero(dev & USE & (cls == c))
    _shuf_tr[_rng.choice(idx, int(round(0.7 * len(idx))), replace=False)] = True
SPLITS = {
    "shuffled": (_shuf_tr, dev & USE & ~_shuf_tr),
    "dev slow -> dev fast": (dev & USE & (rpm <= CUT), dev & USE & (rpm > CUT)),
    "dev fast -> dev slow": (dev & USE & (rpm > CUT), dev & USE & (rpm <= CUT)),
    "dev -> eval": (dev & USE, ev),
    "dev slow -> eval fast": (dev & USE & (rpm <= CUT), ev & (rpm > CUT)),
    "dev fast -> eval slow": (dev & USE & (rpm > CUT), ev & (rpm <= CUT)),
}


def bias(X):
    return np.c_[np.ones(len(X)), X]


def ovr(score):
    """score(Xtr, ybin, Xte) -> (m,) margin, one model per class; the class whose model scores highest."""
    def f(Xtr, ytr, Xte):
        ks = np.unique(ytr)
        return ks[np.stack([score(Xtr, (ytr == k).astype(int), Xte) for k in ks], 1).argmax(1)]
    return f


MODELS = {
    "logistic regression": ovr(lambda A, t, B: bias(B) @ logreg.fit_newton(bias(A), t, ridge=1e-3)),
    "k-nearest neighbours": lambda A, t, B: knn.predict_classification(B, A, t, k=5),
    "naive Bayes": lambda A, t, B: naive_bayes.predict(naive_bayes.fit(A, t), B),
    "decision tree": lambda A, t, B: tree.predict(tree.fit(A, t, max_depth=8), B),
    "random forest": lambda A, t, B: tree.forest_predict(tree.forest_fit(A, t, n_trees=100, seed=SEED), B),
    "linear SVM": ovr(lambda A, t, B: bias(B) @ svm.fit_newton(bias(A), 2.0 * t - 1, lam=1e-3)),
    "neural net": ovr(lambda A, t, B: mlp.predict_proba(mlp.fit(A, t, h=32, lam=1e-3, lr=0.01, steps=1500, seed=SEED), B)),
}


def bal(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def job(args):
    task, recipe, split = args
    X = RECIPES[recipe]
    a, b = SPLITS[split]
    if recipe == "hertz bands + run-up":
        a = a | REF
    return args, score(X, TASKS[task], a, b, task)


def score(X, y, a, b, task):
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12                   # training rows only
    A, B = (X[a] - mu) / sd, (X[b] - mu) / sd
    P = np.stack([np.asarray(m(A, y[a], B)).astype(int) for m in MODELS.values()])   # (7, n_test)
    t = y[b]
    accs = [bal(p, t) for p in P]
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(t == c) for c in np.unique(t)]
    boot = []
    for _ in range(1000):
        s = np.concatenate([rng.choice(g, len(g)) for g in groups])
        boot.append(np.median([bal(p[s], t[s]) for p in P]))
    # share of each configuration classified correctly, per model: called healthy (configuration 0) or
    # unbalanced (1-4) for detect, its own configuration for five-way
    rec = {int(c): [float((p[cls[b] == c] == (int(c > 0) if task == "detect" else c)).mean()) for p in P]
           for c in np.unique(cls[b])}
    return {"acc": dict(zip(MODELS, [round(v, 4) for v in accs])),
                  "median": round(float(np.median(accs)), 4),
                  "ci": [round(float(v), 4) for v in np.percentile(boot, [2.5, 97.5])],
                  "recall_by_config": {c: round(float(np.median(v)), 4) for c, v in rec.items()},
                  "n_train": int(a.sum()), "n_test": int(b.sum())}


EVAL_SPLITS = ("dev -> eval", "dev slow -> eval fast", "dev fast -> eval slow")


def sparse_ref(k):
    """k run-up steps from the first healthy pass, evenly spaced in log speed (attempts / followups Q2)."""
    idx = np.flatnonzero(REF)
    idx = idx[np.argsort(LS[idx])]
    pick = idx[np.unique(np.round(np.linspace(0, len(idx) - 1, k)).astype(int))]
    m = np.zeros(n, bool)
    m[pick] = True
    return m


#        variation: (run-up rows, bandwidth, which healthy development pass trains)
ROBUST = {"run-up = first pass (as reported)": (REF, BW, 2),
          "run-up = second pass": (dev & (cls == 0) & (D["pass"] == 2), BW, 1),
          "bandwidth 0.02 decades": (REF, 0.02, 2),
          "bandwidth 0.08 decades": (REF, 0.08, 2),
          **{f"sparse run-up, {k} steps": (sparse_ref(k), BW, 2) for k in (2, 3, 5, 10, 20, 40)}}
SPEED = {"dev -> eval": np.ones(n, bool), "dev slow -> eval fast": rpm <= CUT, "dev fast -> eval slow": rpm > CUT}


def robust_job(args):
    """Detect, hertz bands minus the run-up, on the evaluation splits, under one variation. Training rows:
    the unbalanced development steps plus one healthy pass, at the split's training speeds (the main table's
    rows when the first pass is the run-up). Test rows: the evaluation set, which no variation touches."""
    name, split = args
    ref, bw, train_pass = ROBUST[name]
    X = RAW["hertz bands"] - healthy_curve(RAW["hertz bands"], ref, bw)
    a = dev & SPEED[split] & ((cls > 0) | (D["pass"] == train_pass))
    return args, score(X, TASKS["detect"], a, SPLITS[split][1], "detect")


def physics():
    """The checks behind the claims: the biggest axis in the hertz bands, and 1x against speed."""
    H = RAW["hertz bands"][dev]
    Z = (H - H.mean(0)) / H.std(0)
    u, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pc1 = u[:, 0] * s[0]
    out = {"pc1_var": round(float(s[0] ** 2 / (s ** 2).sum()), 3),
           "pc1_corr_speed": round(float(abs(np.corrcoef(pc1, LS[dev])[0, 1])), 3),
           "pc1_corr_unbalance": round(float(abs(np.corrcoef(pc1, cls[dev])[0, 1])), 3)}
    one_x = O[:, 0, 1]                                           # log10 1x amplitude, Vibration_1
    out["slope_1x_vs_speed"] = {f"{c}{st}": round(float(np.polyfit(LS[m], one_x[m], 1)[0]), 2)
                                for st, sm in (("D", dev), ("E", ev)) for c in range(5) for m in [sm & (cls == c)]}
    band = (rpm > 1400) & (rpm < 1600)
    out["median_log10_1x_1400_1600"] = {f"{c}{st}": round(float(np.median(one_x[sm & band & (cls == c)])), 3)
                                        for st, sm in (("D", dev), ("E", ev)) for c in range(5)}
    out["dc_by_file"] = {nm: [round(float(v), 5) for v in D["dc"][D["name"] == nm].mean(0)] for nm in sorted(set(D["name"]))}
    return out


def main():
    t0 = time.time()
    jobs = [(t, r, s) for t in TASKS for r in RECIPES for s in SPLITS]
    rjobs = [(v, s) for v in ROBUST for s in EVAL_SPLITS]
    with Pool(6) as pool:
        res = dict(pool.imap_unordered(job, jobs))
        rob = dict(pool.imap_unordered(robust_job, rjobs))
    out = {"cut_rpm": round(CUT), "n_ref": int(REF.sum()), "models": list(MODELS), "recipes": list(RECIPES),
           "splits": list(SPLITS), "tasks": list(TASKS), "physics": physics(),
           "unbalance_gmm": [0.0, 45.9, 60.7, 75.5, 152.1],
           "results": {t: {r: {s: res[(t, r, s)] for s in SPLITS} for r in RECIPES} for t in TASKS},
           "robust": {v: {s: rob[(v, s)] for s in EVAL_SPLITS} for v in ROBUST}}
    (HERE.parent / "fhdata.js").write_text("window.FH = " + json.dumps(out) + ";\n", encoding="utf-8")
    print(f"{time.time() - t0:.0f}s, split at {CUT:.0f} RPM, run-up {REF.sum()} steps never scored\n")
    for t in TASKS:
        print(f"== {t}: median of 7 models [95% CI]  (min-max model)")
        print(f"{'':26}" + "".join(f"{s:>24}" for s in SPLITS))
        for r in RECIPES:
            cells = [res[(t, r, s)] for s in SPLITS]
            print(f"{r:26}" + "".join(f"{c['median']:>7.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}]"
                                      f"{'':>3}" for c in cells))
        print()
    print("dev -> eval, detect: share of each evaluation configuration classified correctly (median model)")
    for r in RECIPES:
        print(f"  {r:26}", res[("detect", r, "dev -> eval")]["recall_by_config"])
    print("\nrobustness, detect, hertz bands - run-up:")
    for v in ROBUST:
        print(f"  {v:36}" + "".join(f"  {s}: {rob[(v, s)]['median']:.2f} [{rob[(v, s)]['ci'][0]:.2f},"
                                    f"{rob[(v, s)]['ci'][1]:.2f}]" for s in EVAL_SPLITS))
    print("\nphysics:", json.dumps({k: v for k, v in out["physics"].items() if k != "dc_by_file"}))


if __name__ == "__main__":
    main()
