"""What we tried after the order ratios: model speed, then compare against a healthy run-up.

Run:  .venv/Scripts/python.exe Project/vibration/attempts.py
Reads Project/data/features_all.npz. Writes Project/attemptdata.js (window.ATTEMPTS).

Attempt 1 (sections 10-14) removes speed: order ratios divide every order peak by the 1x peak.
It works for imbalance on faster runs, loses going slower, and falls short on six conditions.

Attempt 2 models speed. Each condition's mean feature vector is a straight line in log speed
(a power law), fit on the training speeds. A run goes to the condition whose line, read at the
run's measured speed, it sits closest to (shared covariance, shrunk halfway to its diagonal).
The same model without the speed term is the control.

Attempt 3 compares every run against a healthy run-up. Every other healthy run by speed (25 of 49)
plays the part of a run-up recorded once, when the machine was healthy, across every speed. Each
feature's healthy curve against log10 speed is a kernel-weighted local line through those runs
(Gaussian, bandwidth 0.04 decades, about +-10% in speed). Every other run is described by its
difference from that curve at its own speed. The reference runs are never scored. Two baselines,
scored on the same remaining runs: the raw recipe, and the raw recipe with the run-up runs added
to its training set as healthy examples ("raw + run-up"). The second gets exactly the data attempt 3
gets, so the gap between it and attempt 3 is what the subtraction itself adds. The fault classes are
trained on one speed half and tested on the other, as before.

Prior work with the same data setting (fault labels at some conditions, healthy data at all):
Latil et al., PHM Europe 2024 (sparse decomposition of healthy reference signals); He, He & Areeb,
PHM 2026 (DiFG-Net++, healthy target-speed anchoring). This is the simplest version: subtract a
smoothed curve from hand-made features.

Also: a healthy-only detector (no fault data at all), the extrapolation sweep, robustness
(bandwidth, which healthy half is the reference, a 12-run reference), and a control: the same
detector on the accelerometers' DC offsets, which carry no vibration, so whatever they separate is
the recording session. Same from-scratch models, z-scoring on training rows only, balanced accuracy.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import faults as FZ          # noqa: E402  six-way models, recipes, labels (same runs and order)
import zoo as ZO             # noqa: E402  two-class models

y, hz, n, K = FZ.y, FZ.hz, FZ.n, FZ.K
LS = np.log10(hz)
CUT = np.median(hz)
SPLITS = {"slow to fast": (hz <= CUT, hz > CUT), "fast to slow": (hz > CUT, hz <= CUT)}
RECIPES = {r: FZ.RECIPES[r] for r in ("hertz bands", "shaft orders", "orders + envelope", "order ratios", "ratios + envelope ratios")}
BW = 0.04

_h = np.flatnonzero(y == 0)
_h = _h[np.argsort(hz[_h])]
REF = np.isin(np.arange(n), _h[::2])                            # the healthy run-up: every other healthy run by speed
USE = ~REF                                                      # every run that is ever scored


def bal(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def healthy_curve(X, ref, bw=BW):
    """(n, d) healthy value of every feature at every run's speed. Local linear fit in log10 speed,
    Gaussian weights. A reference run's own value is left out of its own curve."""
    Xr, sr, ir = X[ref], LS[ref], np.flatnonzero(ref)
    out = np.zeros_like(X, dtype=float)
    for i in range(n):
        w = np.exp(-0.5 * ((sr - LS[i]) / bw) ** 2) * (ir != i)
        P = np.c_[np.ones(len(sr)), sr - LS[i]]                  # (m, 2)
        PW = P.T * w                                            # (2, m)
        out[i] = np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ Xr)[0]
    return out


def predict(model, X, y_, a, b, two_class):
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
    A, B = (X[a] - mu) / sd, (X[b] - mu) / sd
    M = ZO.MODELS if two_class else FZ.MODELS
    return np.asarray(M[model](A, y_[a], B)).astype(int)


def gda(X, a, b, speed, shrink=0.5):
    """Attempt 2. Per class, mean = c0 + c1 * log10 speed (speed=True) or a constant; shared covariance."""
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
    Z = (X - mu) / sd
    cls = np.unique(y[a])
    Ws, res = [], []
    for c in cls:
        m = a & (y == c)
        P = np.c_[np.ones(m.sum()), LS[m]] if speed else np.ones((m.sum(), 1))
        W = np.linalg.lstsq(P, Z[m], rcond=None)[0]
        Ws.append(W)
        res.append(Z[m] - P @ W)
    R = np.concatenate(res)
    C = np.cov(R.T)
    C = (1 - shrink) * C + shrink * np.diag(np.diag(C)) + 1e-3 * np.eye(len(C))
    Ci = np.linalg.inv(C)
    Pt = np.c_[np.ones(b.sum()), LS[b]] if speed else np.ones((b.sum(), 1))
    ll = np.stack([-0.5 * np.einsum("ij,jk,ik->i", Z[b] - Pt @ W, Ci, Z[b] - Pt @ W) for W in Ws], 1)
    return cls[ll.argmax(1)]


def auc(s0, s1):
    """P(a faulty run scores above a healthy one), ties counted half."""
    d = np.asarray(s1)[:, None] - np.asarray(s0)[None, :]                  # (n1, n0) every faulty-healthy pair
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def main():
    t0 = time.time()
    REFD = {r: X - healthy_curve(X, REF) for r, X in RECIPES.items()}
    print(f"{time.time() - t0:5.0f}s  healthy curves", flush=True)
    out = {"bw": BW, "n_ref": int(REF.sum()), "n_eval_healthy": int((USE & (y == 0)).sum()),
           "ref_rpm": [round(float(60 * v)) for v in hz[REF]], "models": list(FZ.MODELS), "recipes": list(RECIPES),
           "cut_rpm": round(float(60 * CUT))}

    # attempt 2: model speed (shrunk Gaussian classifier, with and without the speed term)
    a2 = {}
    for task, rows in (("imbalance", y <= 1), ("six-way", np.ones(n, bool))):
        a2[task] = {}
        for r in ("hertz bands", "shaft orders", "orders + envelope", "order ratios"):
            X = RECIPES[r]
            a2[task][r] = {s: {"plain": round(bal(gda(X, a & rows, b & rows, False), y[b & rows]), 4),
                               "speed": round(bal(gda(X, a & rows, b & rows, True), y[b & rows]), 4)} for s, (a, b) in SPLITS.items()}
    out["attempt2"] = a2
    print(f"{time.time() - t0:5.0f}s  attempt 2", json.dumps(a2["six-way"]), flush=True)

    # attempt 3: healthy-referenced recipes against the raw recipes, on the same scored runs
    a3 = {"six-way": {}, "imbalance": {}}
    preds = {s: {"idx": np.flatnonzero(b).tolist(), "pred": {}} for s, (a, b) in SPLITS.items()}
    for r, X in RECIPES.items():
        a3["six-way"][r] = {}
        for s, (a, b) in SPLITS.items():
            a_, b_ = a & USE, b & USE
            row = {"raw": {}, "rawrun": {}, "ref": {}, "recall_raw": {}, "recall_rawrun": {}, "recall_ref": {}}
            for m in FZ.MODELS:
                pr = predict(m, X, y, a_, b_, False)
                pq = predict(m, X, y, a_ | REF, b_, False)                  # same data as attempt 3: the run-up runs as healthy training rows
                pf = predict(m, REFD[r], y, a_, b_, False)
                for v, pp in (("raw", pr), ("rawrun", pq), ("ref", pf)):
                    row[v][m] = round(bal(pp, y[b_]), 4)
                    row["recall_" + v][m] = [round(float((pp[y[b_] == c] == c).mean()), 4) for c in range(K)]   # where the gain comes from
                full = np.full(n, -1)
                full[b_] = pf
                preds[s]["pred"].setdefault(r, {})[m] = full[b].tolist()   # -1 = a reference run, never scored
            a3["six-way"][r][s] = row
        print(f"{time.time() - t0:5.0f}s  attempt 3 six-way {r:<26}" + "  ".join(
            f"{s[:4]} raw {np.median(list(a3['six-way'][r][s]['raw'].values())):.2f} +run-up {np.median(list(a3['six-way'][r][s]['rawrun'].values())):.2f} ref {np.median(list(a3['six-way'][r][s]['ref'].values())):.2f}"
            for s in SPLITS), flush=True)
    rows2 = y <= 1
    for r in ("hertz bands", "shaft orders", "order ratios"):
        a3["imbalance"][r] = {}
        for s, (a, b) in SPLITS.items():
            a_, b_ = a & USE & rows2, b & USE & rows2
            a3["imbalance"][r][s] = {"raw": {m: round(bal(predict(m, RECIPES[r], y, a_, b_, True), y[b_]), 4) for m in ZO.MODELS},
                                     "rawrun": {m: round(bal(predict(m, RECIPES[r], y, a_ | REF, b_, True), y[b_]), 4) for m in ZO.MODELS},
                                     "ref": {m: round(bal(predict(m, REFD[r], y, a_, b_, True), y[b_]), 4) for m in ZO.MODELS}}
    out["attempt3"] = a3
    out["attempt3_runs"] = preds
    print(f"{time.time() - t0:5.0f}s  attempt 3 imbalance", flush=True)

    # extrapolation sweep: train on the slowest third of the scored runs, test six bands above it
    idx = np.flatnonzero(USE)
    order = idx[np.argsort(hz[idx])]
    tr = np.isin(np.arange(n), order[: len(order) // 3])
    bands = [np.isin(np.arange(n), bd) for bd in np.array_split(order[len(order) // 3:], 6)]
    te_all = np.any(bands, 0)
    sweep = {"gap_rpm": [round(float(60 * (hz[bd].mean() - hz[tr].max()))) for bd in bands], "acc": {}}
    for r in ("hertz bands", "orders + envelope", "ratios + envelope ratios"):
        sweep["acc"][r] = {}
        for v, X, trv in (("raw", RECIPES[r], tr), ("rawrun", RECIPES[r], tr | REF), ("ref", REFD[r], tr)):
            accs = {}
            for m in FZ.MODELS:
                p = np.full(n, -1)
                p[te_all] = predict(m, X, y, trv, te_all, False)
                accs[m] = [round(bal(p[bd], y[bd]), 4) for bd in bands]
            sweep["acc"][r][v] = accs
    out["sweep"] = sweep
    print(f"{time.time() - t0:5.0f}s  sweep", flush=True)

    # robustness, logistic regression: bandwidth x which healthy runs are the reference
    refs = {"every other healthy run (main)": REF, "the other half": np.isin(np.arange(n), _h[1::2]),
            "every 4th healthy run (12 runs)": np.isin(np.arange(n), _h[::4])}
    rob = {}
    for name, ref in refs.items():
        rob[name] = {}
        for bw in (0.02, 0.04, 0.08):
            row = {}
            for r in ("hertz bands", "orders + envelope"):
                Z = RECIPES[r] - healthy_curve(RECIPES[r], ref, bw)
                row[r] = {s: round(bal(predict("logistic regression", Z, y, a & ~ref, b & ~ref, False), y[b & ~ref]), 4)
                          for s, (a, b) in SPLITS.items()}
            rob[name][str(bw)] = row
    out["robust"] = rob
    print(f"{time.time() - t0:5.0f}s  robustness", flush=True)

    # healthy-only detector: no fault data at all. Score = mean squared z-distance from the healthy curve,
    # spread from the reference runs' own (left-out) distances. AUROC: scored healthy runs vs each fault.
    det = {}
    for r, X in RECIPES.items():
        det[r] = {}
        for v in ("plain", "ref"):
            if v == "ref":
                Rz = REFD[r]
            else:                                               # no speed information: distance from the healthy average
                Rz = X - X[REF].mean(0)
            sd = Rz[REF].std(0) + 1e-9
            score = ((Rz / sd) ** 2).mean(1)
            det[r][v] = [round(auc(score[USE & (y == 0)], score[USE & (y == c)]), 4) for c in range(1, K)]
    out["detector"] = det
    print(f"{time.time() - t0:5.0f}s  detector", json.dumps({r: det[r]["ref"] for r in det}), flush=True)

    # control: the same detector and classifier on the six accelerometers' DC offsets, which carry no vibration
    # (AC-coupled sensors). Anything they separate is the recording session, not the fault.
    DC = FZ.D["dc"][:, 1:7]
    ctrl = {}
    for v in ("plain", "ref"):
        Rz = DC - (healthy_curve(DC, REF) if v == "ref" else DC[REF].mean(0))
        score = ((Rz / (Rz[REF].std(0) + 1e-12)) ** 2).mean(1)
        ctrl[v] = [round(auc(score[USE & (y == 0)], score[USE & (y == c)]), 4) for c in range(1, K)]
    ctrl["six-way"] = {s: round(bal(predict("logistic regression", DC, y, a & USE, b & USE, False), y[b & USE]), 4) for s, (a, b) in SPLITS.items()}
    out["detector_dc"] = ctrl
    print(f"{time.time() - t0:5.0f}s  DC-offset control", json.dumps(ctrl), flush=True)

    # one feature, drawn: under-hang radial 1x (log10 g) against speed, for the figure
    A1 = FZ.D["order"].reshape(n, 6, 20)[:, 1, 1]
    curve = healthy_curve(A1[:, None], REF)[:, 0]
    fits = {}
    for s, half in (("slow", hz <= CUT), ("fast", hz > CUT)):
        m = (y == 0) & half
        fits[s] = [float(v) for v in np.polyfit(LS[m], A1[m], 1)]   # log10 A1 = slope * log10 hz + intercept
    pick = np.flatnonzero(y == 1)
    pick = pick[FZ.D["severity"][pick] == 20]
    out["drawn"] = {"feature": "under-hang radial 1x, log10 g",
                    "healthy": {"rpm": [round(float(60 * v)) for v in hz[y == 0]], "a1": [round(float(v), 4) for v in A1[y == 0]],
                                "ref": REF[y == 0].astype(int).tolist()},
                    "curve": {"rpm": [round(float(60 * v)) for v in hz[REF]], "a1": [round(float(v), 4) for v in curve[REF]]},
                    "grid": [round(float(v)) for v in np.geomspace(60 * hz.min(), 60 * hz.max(), 60)],
                    "powerlaw": fits,
                    "imb20": {"rpm": [round(float(60 * v)) for v in hz[pick]], "a1": [round(float(v), 4) for v in A1[pick]],
                              "resid": [round(float(v), 4) for v in (A1 - curve)[pick]]}}
    gl = np.log10(np.array(out["drawn"]["grid"]) / 60)
    gc = []
    for g in gl:                                                # the healthy curve on a fine grid, for drawing
        w = np.exp(-0.5 * ((LS[REF] - g) / BW) ** 2)
        P = np.c_[np.ones(REF.sum()), LS[REF] - g]
        PW = P.T * w
        gc.append(round(float(np.linalg.solve(PW @ P + 1e-6 * np.eye(2), PW @ A1[REF])[0]), 4))
    out["drawn"]["grid_curve"] = gc
    out["seconds"] = round(time.time() - t0)
    (HERE.parent / "attemptdata.js").write_text("window.ATTEMPTS=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote attemptdata.js in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
