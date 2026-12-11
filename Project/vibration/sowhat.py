"""So what? Three follow-ups to "order ratios keep working at new speeds".

Run:  .venv/Scripts/python.exe Project/vibration/sowhat.py
Reads Project/data/features_all.npz through faults.py (same recipes, models, labels).
Writes Project/sowhatdata.js (window.SOWHAT).

1. Train at one speed, use at all. Sort the runs by speed and cut them into 6 bands of equal
   size. Train on one band, test on every other band: a 6 x 6 transfer matrix of 6-class
   balanced accuracy. The diagonal (train and test in the same band) is 2-fold within the band.
   The question it answers: how much of the speed range must be recorded before a monitor
   works across all of it?
2. How big is the fault? Ridge regression of imbalance mass (g) and misalignment offset (mm),
   healthy runs counted as 0, trained on the slow half and tested on the fast half. Mean
   absolute error in g or mm, next to the error of always guessing the training mean.
3. Is speed really gone? Ridge regression of shaft speed (RPM) from each recipe, 5-fold.
   R^2 near 1 means the features still carry speed; near 0 means they don't.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
import faults as F                                    # noqa: E402
import linreg                                         # noqa: E402

SEED = 6630
y, hz, n, K = F.y, F.hz, F.n, F.K
rpm = 60 * hz
TRANSFER_RECIPES = ["hertz bands", "shaft orders", "orders + envelope", "order ratios", "ratios + envelope ratios"]
TRANSFER_MODELS = ["logistic regression"]          # the page shows this one; a forest per cell would add 90 slow fits


def zfit(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    return (X - mu) / sd


def transfer():
    order = np.argsort(hz)
    bands = np.array_split(order, 6)
    edges = [[round(float(rpm[b].min())), round(float(rpm[b].max()))] for b in bands]
    rng = np.random.default_rng(SEED)
    out = {"bands_rpm": edges, "acc": {}}
    for r in TRANSFER_RECIPES:
        X = F.RECIPES[r]
        out["acc"][r] = {}
        for m in TRANSFER_MODELS:
            M = np.full((6, 6), np.nan)
            for i, bi in enumerate(bands):
                tr = np.isin(np.arange(n), bi)
                p = F.fit_predict(m, X, tr, [~tr])
                for j, bj in enumerate(bands):
                    if j != i:
                        M[i, j] = F.bal_acc(p[bj], y[bj])
                # diagonal: 2-fold inside the band, stratified by class
                half = np.zeros(n, bool)
                for c in range(K):
                    idx = rng.permutation(bi[y[bi] == c]); half[idx[: len(idx) // 2]] = True
                accs = []
                for a, b in ((half, tr & ~half), (tr & ~half, half)):
                    q = F.fit_predict(m, X, a, [b])
                    accs.append(F.bal_acc(q[b], y[b]))
                M[i, i] = np.mean(accs)
            out["acc"][r][m] = np.round(M, 4).tolist()
            off = M[~np.eye(6, dtype=bool)]
            print(f"transfer {r:<26}{m:<20} diagonal {np.mean(np.diag(M)):.2f}  off-diagonal {off.mean():.2f}  worst {off.min():.2f}")
    return out


def severity():
    cut = np.median(hz)
    out = {}
    for fault, unit in (("imbalance", "g"), ("horizontal-misalignment", "mm"), ("vertical-misalignment", "mm")):
        rows = (y == 0) | (y == F.CLASSES.index(fault))
        sev = np.where(y == 0, 0.0, F.D["severity"].astype(float))
        tr, te = rows & (hz <= cut), rows & (hz > cut)
        res = {"unit": unit, "levels": sorted(set(np.round(sev[rows], 2).tolist())), "mean_guess_mae": round(float(np.abs(sev[te] - sev[tr].mean()).mean()), 3), "mae": {}, "pred": {}}
        for r in ("hertz bands", "shaft orders", "order ratios", "ratios + envelope ratios"):
            Z = zfit(F.RECIPES[r], tr)
            w = linreg.fit_closed_form(linreg.add_bias(Z[tr]), sev[tr], ridge=float(tr.sum()))
            p = linreg.predict(w, linreg.add_bias(Z[te]))
            res["mae"][r] = round(float(np.abs(p - sev[te]).mean()), 3)
            res["pred"][r] = {"true": np.round(sev[te], 2).tolist(), "pred": np.round(p, 3).tolist(), "rpm": np.round(rpm[te]).astype(int).tolist()}
        out[fault] = res
        print(f"severity {fault:<24} guess-the-mean MAE {res['mean_guess_mae']:.2f} {unit} | " + "  ".join(f"{r} {v:.2f}" for r, v in res["mae"].items()))
    return out


def speed_probe():
    rng = np.random.default_rng(SEED)
    fold = rng.permutation(n) % 5
    out = {}
    for r, X in F.RECIPES.items():
        pred = np.zeros(n)
        for k in range(5):
            tr, te = fold != k, fold == k
            Z = zfit(X, tr)
            w = linreg.fit_closed_form(linreg.add_bias(Z[tr]), rpm[tr], ridge=1.0)
            pred[te] = linreg.predict(w, linreg.add_bias(Z[te]))
        r2 = 1 - np.sum((pred - rpm) ** 2) / np.sum((rpm - rpm.mean()) ** 2)
        out[r] = {"r2": round(float(r2), 4), "mae_rpm": round(float(np.abs(pred - rpm).mean()), 1)}
        print(f"speed probe {r:<26} R^2 {r2:.3f}   mean error {out[r]['mae_rpm']:.0f} RPM")
    return out


if __name__ == "__main__":
    out = {"transfer": transfer(), "severity": severity(), "speed": speed_probe()}
    (HERE.parent / "sowhatdata.js").write_text("window.SOWHAT=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("wrote sowhatdata.js")
