"""Follow-up questions to the healthy run-up (attempt 3, attempts.py).

Run:  .venv/Scripts/python.exe Project/vibration/followups.py
Reads Project/data/features_all.npz. Writes Project/followupdata.js (window.FOLLOWUPS).

Same runs as attempts.py: the 25 run-up stand-ins (every other healthy run by speed) are never
scored; everything is scored on the remaining runs, trained on one speed half, tested on the other.
Six-way balanced accuracy, logistic regression unless a line says "7 models".

Q1  Predict the healthy curve instead of recording it. The run-up is only available at some speeds;
    the healthy value elsewhere is predicted three ways:
      kernel     the attempt-3 smoother (local line in log speed), which can only extend its edge slope
      power law  a + b log s per feature
      resonance  a + b log s + c R(s), R = -0.5 log10((1 - r^2)^2 + (2 zeta r)^2), r = s / s_n: the
                 amplitude response of one mass-spring-damper. s_n and zeta are shared by every
                 feature (they belong to the rig) and found by grid search on the available healthy runs.
    Scenarios: the full run-up; healthy runs at the training speeds only (no healthy data at the test
    speeds at all); and sparse run-ups of k runs spread across all speeds.
    Also measured directly: how far each predicted curve sits from the 24 scored healthy runs.
Q2  How little healthy data is enough? k = 2 ... 25 run-up runs, evenly spaced in log speed, and 20
    random draws per k.
Q3  Fault transplant. A training fault run's difference from healthy at its own speed is added to the
    healthy curve at other speeds (4 copies per run, speeds log-uniform over the run-up's range). The
    models then train on raw features: originals, the run-up runs, and the transplants. 7 models.
    Control: the same, with target speeds drawn only from the training half, so no transplant lands at
    a test speed. And 4 random draws of the target speeds, to show how much the score moves.
Q4  Which faults travel across speed, and why. Healthy vs each fault, both directions; and for each
    fault group (condition x severity or defect x mass) how similar its signature (its mean difference
    from healthy, hertz bands, z-scored) is between the slow and the fast half, against how often its
    runs are recognised at the other half's speeds.
Q5  Does the model know when it is out of its depth? Logistic regression confidence (the largest of the
    six one-vs-rest probabilities, normalised): does it fall when the model is wrong, and does dropping
    the least confident runs help? On the shuffled split and both speed splits.
Q6  Which speeds should fault data be recorded at? Six equal-count speed bands; train on every pair of
    two bands, test on the other four; contiguous pairs against spread ones.
Q7  Fault size at new speeds. Ridge regression (penalty = training rows) of grams of imbalance and mm of
    misalignment, healthy = 0, trained slow and tested fast and the reverse; raw, raw + run-up, referenced.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import attempts as AT        # noqa: E402  REF, USE, SPLITS, healthy_curve, predict, bal
import faults as FZ          # noqa: E402
import linreg, logreg        # noqa: E402

y, hz, n, K, LS = AT.y, AT.hz, AT.n, AT.K, AT.LS
REF, USE, SPLITS = AT.REF, AT.USE, AT.SPLITS
REC = {r: FZ.RECIPES[r] for r in ("hertz bands", "orders + envelope")}
SEED = 6630
SN_GRID = np.geomspace(900, 3700, 50) / 60               # Hz
ZETA_GRID = np.array([0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5])


def bal(p, t):
    return AT.bal(p, t)


def lr6(X, a, b):
    return AT.predict("logistic regression", X, y, a, b, False)


def kernel_at(X, ref, s_eval, bw, loo=False):
    """Local-line healthy value at log10 speeds s_eval from the ref runs. loo: s_eval is every run's
    speed and a ref run leaves itself out. Weights are scaled so the nearest run has weight 1, so far
    from every ref run the fit extends the nearest runs' line instead of collapsing to zero."""
    Xr, sr, ir = X[ref], LS[ref], np.flatnonzero(ref)
    out = np.zeros((len(s_eval), X.shape[1]))
    for i, s in enumerate(s_eval):
        d = (sr - s) / bw
        w = np.exp(-0.5 * (d ** 2 - (d ** 2).min()))
        if loo:
            w = w * (ir != i)
        P = np.c_[np.ones(len(sr)), sr - s]
        PW = P.T * w
        out[i] = np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ Xr)[0]
    return out


def adaptive_bw(ref):
    g = np.diff(np.sort(LS[ref]))
    return max(AT.BW, 0.75 * float(np.median(g))) if len(g) else AT.BW


def resonance(s, sn, zeta):
    r = 10 ** s / sn
    return -0.5 * np.log10((1 - r ** 2) ** 2 + (2 * zeta * r) ** 2)


def basis(s, kind, sn=None, zeta=None):
    cols = [np.ones_like(s), s]
    if kind == "resonance":
        cols.append(resonance(s, sn, zeta))
    return np.stack(cols, 1)


def fit_curve(X, ref, kind):
    """Healthy curve at every run's speed. kind: kernel | power law | resonance. Returns (curve, info)."""
    if kind == "kernel":
        return kernel_at(X, ref, LS, adaptive_bw(ref), loo=True), {}
    sd = X[ref].std(0) + 1e-9
    Z = X / sd
    best = None
    grid = [(None, None)] if kind == "power law" else [(sn, z) for sn in SN_GRID for z in ZETA_GRID]
    for sn, zeta in grid:
        P = basis(LS[ref], kind, sn, zeta)
        W = np.linalg.lstsq(P, Z[ref], rcond=None)[0]          # minimum-norm when under-determined
        sse = float(((Z[ref] - P @ W) ** 2).sum())
        if best is None or sse < best[0] - 1e-9:
            best = (sse, sn, zeta, W)
    _, sn, zeta, W = best
    curve = (basis(LS, kind, sn, zeta) @ W) * sd                    # ref runs are never scored, so no leave-one-out
    info = {} if sn is None else {"sn_rpm": round(float(60 * sn)), "zeta": float(zeta)}
    return curve, info


def spread(k):
    """k run-up runs evenly spaced in log speed (nearest run-up run to each target)."""
    ir = np.flatnonzero(REF)
    tg = np.linspace(LS[ir].min(), LS[ir].max(), k)
    pick = sorted({int(ir[np.argmin(np.abs(LS[ir] - t))]) for t in tg})
    return np.isin(np.arange(n), pick)


_FULL = {}


def full_curve(X):
    k = id(X)
    if k not in _FULL:
        _FULL[k] = AT.healthy_curve(X, REF)
    return _FULL[k]


def healthy_err(X, curve):
    """RMS distance of the 24 scored healthy runs from a predicted healthy curve, in units of the
    healthy spread around the full run-up curve (1 = as close as the full run-up gets)."""
    full = full_curve(X)
    h = USE & (y == 0)
    sd = (X[h] - full[h]).std(0) + 1e-9
    return round(float(np.sqrt((((X[h] - curve[h]) / sd) ** 2).mean())), 3)


def q1_q2(out):
    t0 = time.time()
    q1 = {"scenarios": {}, "physics": {}}
    for r, X in REC.items():
        q1["scenarios"][r] = {}
        scen = {"full run-up": REF}
        for s, (a, b) in SPLITS.items():
            scen["training speeds only (" + s + ")"] = REF & a
        for name, ref in scen.items():
            row = {}
            for kind in ("kernel", "power law", "resonance"):
                curve, info = fit_curve(X, ref, kind)
                Z = X - curve
                cell = {"healthy_err": healthy_err(X, curve), **info}
                splits = SPLITS.items() if name == "full run-up" else [(k_, v_) for k_, v_ in SPLITS.items() if k_ in name]
                for s, (a, b) in splits:
                    cell[s] = round(bal(lr6(Z, a & USE, b & USE), y[b & USE]), 4)
                row[kind] = cell
            q1["scenarios"][r][name] = row
        print(f"{time.time() - t0:5.0f}s  Q1 {r}: " + json.dumps(q1["scenarios"][r]), flush=True)
    # raw baselines on the same runs (no reference at all), for the "training speeds only" rows
    q1["raw"] = {r: {s: round(bal(lr6(X, a & USE, b & USE), y[b & USE]), 4) for s, (a, b) in SPLITS.items()} for r, X in REC.items()}
    # the identified resonance from the full run-up, and the 1x curve it implies, for drawing
    A1 = FZ.D["order"].reshape(n, 6, 20)[:, 1, 1][:, None]
    for name, ref in (("full run-up", REF), ("slow half only", REF & (hz <= np.median(hz)))):
        cv, info = fit_curve(A1, ref, "resonance")
        q1["physics"][name] = {**info, "rpm": [round(float(60 * v)) for v in hz[y == 0]], "curve": [round(float(v), 4) for v in cv[y == 0, 0]]}
    out["q1"] = q1

    # Q2: how many run-up runs
    X = REC["hertz bands"]
    rng = np.random.default_rng(SEED)
    ks = [2, 3, 4, 6, 8, 12, 25]
    q2 = {"k": ks, "spread": {}, "random": {}}
    for kind in ("kernel", "resonance"):
        q2["spread"][kind] = {s: [] for s in SPLITS}
        q2["random"][kind] = {s: [] for s in SPLITS}
        for k in ks:
            ref = REF if k >= REF.sum() else spread(k)
            Z = X - fit_curve(X, ref, kind)[0]
            for s, (a, b) in SPLITS.items():
                q2["spread"][kind][s].append(round(bal(lr6(Z, a & USE, b & USE), y[b & USE]), 4))
            draws = {s: [] for s in SPLITS}
            for _ in range(20 if k < REF.sum() else 1):
                ir = np.flatnonzero(REF)
                refr = np.isin(np.arange(n), rng.choice(ir, size=min(k, len(ir)), replace=False))
                Zr = X - fit_curve(X, refr, kind)[0]
                for s, (a, b) in SPLITS.items():
                    draws[s].append(bal(lr6(Zr, a & USE, b & USE), y[b & USE]))
            for s in SPLITS:
                v = np.array(draws[s])
                q2["random"][kind][s].append([round(float(np.median(v)), 4), round(float(v.min()), 4), round(float(v.max()), 4)])
        print(f"{time.time() - t0:5.0f}s  Q2 {kind}: " + json.dumps(q2["spread"][kind]), flush=True)
    out["q2"] = q2


def transplant(X, a_, b_, lo, hi, rng):
    """Seven models trained on raw features + run-up runs + 4 transplants per training fault run, target
    speeds log-uniform in [lo, hi] (log10 Hz). Returns {model: balanced accuracy on b_}, n transplants."""
    curve = full_curve(X)
    fr = np.flatnonzero(a_ & (y > 0))
    st = rng.uniform(lo, hi, size=(len(fr), 4)).ravel()                       # 4 target speeds per fault run
    Ht = kernel_at(X, REF, st, AT.BW)                                       # healthy value at each target speed
    src = np.repeat(fr, 4)
    Xt = Ht + (X[src] - curve[src])                                           # fault signature moved to a new speed
    base = np.flatnonzero(a_ | REF)
    Xtr, ytr = np.r_[X[base], Xt], np.r_[y[base], y[src]]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    return {m: round(bal(np.asarray(FZ.MODELS[m]((Xtr - mu) / sd, ytr, (X[b_] - mu) / sd)).astype(int), y[b_]), 4) for m in FZ.MODELS}, int(len(src))


def q3(out):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    lo, hi = LS[REF].min(), LS[REF].max()
    res = {}
    for r, X in REC.items():
        res[r] = {}
        for s, (a, b) in SPLITS.items():
            a_, b_ = a & USE, b & USE
            cell, nt = transplant(X, a_, b_, lo, hi, rng)
            tr_lo, tr_hi = LS[a_].min(), LS[a_].max()                         # control: targets inside the training speeds only
            ctrl, _ = transplant(X, a_, b_, tr_lo, tr_hi, np.random.default_rng(SEED + 1))
            res[r][s] = {"transplant": cell, "n_transplants": nt, "train_speeds_only": ctrl}
            print(f"{time.time() - t0:5.0f}s  Q3 {r} {s}: " + " ".join(f"{v:.2f}" for v in cell.values()) + f"  median {np.median(list(cell.values())):.2f}"
                  f"  | targets in training speeds only: median {np.median(list(ctrl.values())):.2f}", flush=True)
    # how much the headline moves with the random target speeds: 3 more draws, orders + envelope, slow -> fast
    a, b = SPLITS["slow to fast"]
    meds = [float(np.median(list(res["orders + envelope"]["slow to fast"]["transplant"].values())))]
    for k in range(3):
        cell, _ = transplant(REC["orders + envelope"], a & USE, b & USE, lo, hi, np.random.default_rng(SEED + 10 + k))
        meds.append(float(np.median(list(cell.values()))))
    res["draws"] = {"recipe": "orders + envelope", "split": "slow to fast", "medians": [round(v, 4) for v in meds]}
    print(f"{time.time() - t0:5.0f}s  Q3 draws {res['draws']}", flush=True)
    out["q3"] = res


def q4(out):
    X = FZ.RECIPES["hertz bands"]
    curve = full_curve(X)
    R = X - curve
    sd = R[REF].std(0) + 1e-9
    Rz = R / sd
    cut = np.median(hz)
    # healthy vs each fault, logistic regression, raw / raw + run-up / referenced
    binr = {}
    for c in range(1, K):
        rows = (y == 0) | (y == c)
        yb = (y == c).astype(int)
        binr[FZ.CLASSES[c]] = {}
        for s, (a, b) in SPLITS.items():
            a_, b_ = a & USE & rows, b & USE & rows
            cell = {}
            for v, M, tr in (("raw", X, a_), ("rawrun", X, a_ | REF), ("ref", R, a_)):
                mu, s_ = M[tr].mean(0), M[tr].std(0) + 1e-12
                w = logreg.fit_newton(np.c_[np.ones(tr.sum()), (M[tr] - mu) / s_], yb[tr], ridge=1e-3)
                p = (np.c_[np.ones(b_.sum()), (M[b_] - mu) / s_] @ w > 0).astype(int)
                cell[v] = round(bal(p, yb[b_]), 4)
            binr[FZ.CLASSES[c]][s] = cell
    # per fault group: signature similarity between halves, and recognition at the other half's speeds
    preds = {s: np.full(n, -1) for s in SPLITS}
    for s, (a, b) in SPLITS.items():
        preds[s][b & USE] = lr6(R, a & USE, b & USE)
    sub = FZ.D["subtype"]
    sev = FZ.D["severity"].astype(float)
    groups = []
    for c in range(1, K):
        keys = sorted({(str(sub[i]), float(sev[i])) for i in np.flatnonzero(y == c)})
        for st, sv in keys:
            g = (y == c) & (sub == st) & (sev == sv) & USE
            lo_, hi_ = g & (hz <= cut), g & (hz > cut)
            if lo_.sum() < 3 or hi_.sum() < 3:
                continue
            u, v = Rz[lo_].mean(0), Rz[hi_].mean(0)
            cos = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
            rec_sf = float((preds["slow to fast"][hi_] == c).mean())
            rec_fs = float((preds["fast to slow"][lo_] == c).mean())
            groups.append({"cond": c, "subtype": st, "severity": sv, "n": int(g.sum()), "similarity": round(cos, 4),
                           "recall": round((rec_sf + rec_fs) / 2, 4), "strength": round(float((np.linalg.norm(u) + np.linalg.norm(v)) / 2 / np.sqrt(len(u))), 4)})
    sim = np.array([g["similarity"] for g in groups]); rec = np.array([g["recall"] for g in groups])
    rank = lambda v: v.argsort().argsort()
    rho = float(np.corrcoef(rank(sim), rank(rec))[0, 1])
    out["q4"] = {"binary": binr, "groups": groups, "spearman": round(rho, 3)}
    print("Q4 spearman similarity vs recall", round(rho, 3), " groups", len(groups), flush=True)


def lr_proba(X, a, b):
    """One-vs-rest logistic regression; returns (predicted class, confidence) for rows b."""
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
    A, B = np.c_[np.ones(a.sum()), (X[a] - mu) / sd], np.c_[np.ones(b.sum()), (X[b] - mu) / sd]
    P = np.stack([logreg.sigmoid(B @ logreg.fit_newton(A, (y[a] == k).astype(int), ridge=1e-3)) for k in range(K)], 1)
    P = P / P.sum(1, keepdims=True)
    return P.argmax(1), P.max(1)


def q5(out):
    S, _ = FZ.splits()
    X = REC["hertz bands"]
    R = X - full_curve(X)
    res = {}
    cover = [1.0, 0.8, 0.6, 0.4, 0.2]
    for s in ("shuffled", "slow to fast", "fast to slow"):
        a, b = S[s]
        a_, b_ = a & USE, b & USE
        res[s] = {}
        for v, M in (("raw", X), ("ref", R)):
            p, conf = lr_proba(M, a_, b_)
            t = y[b_]
            ok = p == t
            order = np.argsort(-conf)
            curve = []
            for cv in cover:
                keep = order[: max(1, int(round(cv * len(order))))]
                curve.append(round(float(ok[keep].mean()), 4))
            res[s][v] = {"acc": round(float(ok.mean()), 4), "bal": round(bal(p, t), 4), "conf_mean": round(float(conf.mean()), 4),
                         "conf_right": round(float(conf[ok].mean()), 4), "conf_wrong": round(float(conf[~ok].mean()), 4) if (~ok).any() else None,
                         "auroc_conf": round(AT.auc(conf[~ok], conf[ok]), 4) if (~ok).any() and ok.any() else None,
                         "coverage": cover, "acc_kept": curve}
    out["q5"] = res
    print("Q5", json.dumps({s: {v: (res[s][v]["acc"], res[s][v]["conf_mean"], res[s][v]["auroc_conf"]) for v in res[s]} for s in res}), flush=True)


def q6(out):
    idx = np.flatnonzero(USE)
    order = idx[np.argsort(hz[idx])]
    bands = np.array_split(order, 6)
    BM = [np.isin(np.arange(n), bd) for bd in bands]
    X = REC["hertz bands"]
    R = X - full_curve(X)
    pairs = []
    for i, j in combinations(range(6), 2):
        tr = BM[i] | BM[j]
        te = USE & ~tr
        pairs.append({"bands": [i, j], "gap": j - i,
                      "raw": round(bal(lr6(X, tr, te), y[te]), 4), "ref": round(bal(lr6(R, tr, te), y[te]), 4)})
    out["q6"] = {"band_rpm": [[round(float(60 * hz[bd].min())), round(float(60 * hz[bd].max()))] for bd in bands], "pairs": pairs}
    adj = [p for p in pairs if p["gap"] == 1]; far = [p for p in pairs if p["gap"] >= 3]
    print("Q6 contiguous raw/ref", np.mean([p["raw"] for p in adj]).round(3), np.mean([p["ref"] for p in adj]).round(3),
          " spread (gap>=3)", np.mean([p["raw"] for p in far]).round(3), np.mean([p["ref"] for p in far]).round(3), flush=True)


def q7(out):
    res = {}
    for fault, unit in (("imbalance", "g"), ("horizontal-misalignment", "mm"), ("vertical-misalignment", "mm")):
        c = FZ.CLASSES.index(fault)
        rows = (y == 0) | (y == c)
        sev = np.where(y == 0, 0.0, FZ.D["severity"].astype(float))
        res[fault] = {"unit": unit}
        for r, X in REC.items():
            R = X - full_curve(X)
            res[fault][r] = {}
            for s, (a, b) in SPLITS.items():
                te = b & USE & rows
                cell = {"guess": round(float(np.abs(sev[te] - sev[a & USE & rows].mean()).mean()), 3)}
                for v, M, tr in (("raw", X, a & USE & rows), ("rawrun", X, (a & USE & rows) | REF), ("ref", R, a & USE & rows)):
                    mu, sd = M[tr].mean(0), M[tr].std(0) + 1e-12
                    w = linreg.fit_closed_form(linreg.add_bias((M[tr] - mu) / sd), sev[tr], ridge=float(tr.sum()))
                    pr = linreg.predict(w, linreg.add_bias((M[te] - mu) / sd))
                    cell[v] = round(float(np.abs(pr - sev[te]).mean()), 3)
                res[fault][r][s] = cell
        print("Q7", fault, json.dumps(res[fault]["hertz bands"]), flush=True)
    out["q7"] = res


def main():
    t0 = time.time()
    dst = HERE.parent / "followupdata.js"
    only = sys.argv[1:]                                                       # e.g. "q3": rerun one question, keep the rest
    if only:
        out = json.loads(dst.read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))
    else:
        out = {"n_ref": int(REF.sum()), "n_scored": int(USE.sum())}
    for name, fn in (("q1", q1_q2), ("q3", q3), ("q4", q4), ("q5", q5), ("q6", q6), ("q7", q7)):
        if not only or name in only:
            fn(out)
    out["seconds"] = round(time.time() - t0)
    dst.write_text("window.FOLLOWUPS=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote followupdata.js in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
