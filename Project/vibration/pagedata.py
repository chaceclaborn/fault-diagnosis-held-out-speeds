"""Small derived datasets for dataset_map.html that are not model results.

Run:  .venv/Scripts/python.exe Project/vibration/pagedata.py
Reads the healthy and imbalance rows of Project/data/features_all.npz. Writes Project/pagedata.js (window.PAGE).

  featpair   one 35 g run at the slowest and the fastest speed, three recipes, one channel
  pcademo    two real hertz-band features, z-scored, plus their 2-D principal axes,
             for the interactive "how PCA finds PC1" figure
  loadings   what PC1 and PC2 of the full 120-feature PCA are made of: each sensor's
             share of the axis (squared loadings, summed per channel, so shares add to 1)
  session    the overhang-axial level for healthy vs each mass at matched speed, the
             evidence that this sensor's level jumps between recording sessions
  why        why order ratios survive new speeds, measured: on the under-hang radial, mean 1x and
             2x (geometric mean, g) and the mean log10 ratio of the other orders to 1x for healthy
             and faulty runs in the slow and fast halves; each order's speed exponent on healthy
             runs; and where a logistic regression trained on the slow half scores the fast runs
             (score > 0 = called faulty), for three recipes
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
_A = np.load(HERE.parent / "data" / "features_all.npz")
_K = np.isin(_A["fault"], ["normal", "imbalance"])
D = {k: _A[k][_K] for k in ("time", "hz", "order", "shaft_hz", "fault", "severity")}
rpm = D["shaft_hz"] * 60
sev = D["severity"]
y = (D["fault"] == "imbalance").astype(int)
CH = ["under-hang axial", "under-hang radial", "under-hang tangential",
      "over-hang axial", "over-hang radial", "over-hang tangential"]


def featpair(c=1):                                              # c = 1 -> under-hang radial
    out = {"channel": "under-hang radial"}
    for name, pick in [("slow", np.argmin(np.where(sev == 35, rpm, 1e9))),
                       ("fast", np.argmax(np.where(sev == 35, rpm, -1)))]:
        o = D["order"][pick].reshape(6, 20)[c]
        out[name] = {"rpm": int(round(rpm[pick])), "mass": float(sev[pick]),
                     "hz": np.round(D["hz"][pick].reshape(6, 20)[c], 3).tolist(),
                     "order": np.round(o, 3).tolist(), "ratio": np.round(o - o[1], 3).tolist(),
                     "time": np.round(D["time"][pick].reshape(6, 3)[c], 3).tolist()}
    return out


def pcademo(a=(2, 8), b=(1, 12)):                               # (channel, band): u-h tangential 400-450 Hz, u-h radial 600-650 Hz
    H = D["hz"].reshape(-1, 6, 20)
    X = np.stack([H[:, a[0], a[1]], H[:, b[0], b[1]]], 1)       # (n, 2)
    Z = (X - X.mean(0)) / X.std(0)                              # (n, 2) z-scored
    w, V = np.linalg.eigh(np.cov(Z.T, bias=True))               # ascending eigenvalues
    V = V[:, ::-1] * np.sign(V[0, ::-1])                        # PC1 first, x-component positive
    return {"names": [f"{CH[a[0]]}, {a[1]*50}–{a[1]*50+50} Hz", f"{CH[b[0]]}, {b[1]*50}–{b[1]*50+50} Hz"],
            "x": np.round(Z[:, 0], 3).tolist(), "y": np.round(Z[:, 1], 3).tolist(),
            "rpm": np.round(rpm).astype(int).tolist(), "label": y.tolist(),
            "pc1": np.round(V[:, 0], 4).tolist(), "pc2": np.round(V[:, 1], 4).tolist(),
            "share": np.round(w[::-1] / w.sum(), 4).tolist(),
            "pc1_speed": round(float(np.corrcoef(Z @ V[:, 0], rpm)[0, 1]), 3)}


def loadings():
    Z = (D["hz"] - D["hz"].mean(0)) / D["hz"].std(0)            # (n, 120), same as the notebook PCA
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    pcs = Z @ Vt[:2].T
    share = (Vt[:2].reshape(2, 6, 20) ** 2).sum(2)              # (2, 6) per-channel share, rows sum to 1
    lvl = D["hz"].reshape(-1, 6, 20)[:, :, 2:].mean(2)          # (n, 6) mean log level, 100-1000 Hz
    return {"channels": CH, "pc1": np.round(share[0], 4).tolist(), "pc2": np.round(share[1], 4).tolist(),
            "var": np.round(S[:2] ** 2 / (S ** 2).sum(), 4).tolist(),
            "pc_corr": {k: [round(float(abs(np.corrcoef(pcs[:, i], v)[0, 1])), 3) for i in (0, 1)]
                        for k, v in {"speed": rpm, "fault": y}.items()},
            "pc_level": [[round(float(abs(np.corrcoef(pcs[:, i], lvl[:, c])[0, 1])), 3) for c in range(6)] for i in (0, 1)]}


def session():
    lvl = D["hz"].reshape(-1, 6, 20)[:, 3, 2:].mean(1)          # over-hang axial, mean log10 level 100-1000 Hz
    bands = [(700, 1300), (1300, 2000), (2000, 2700), (2700, 3700)]
    masses = [0, 6, 10, 15, 20, 25, 30, 35]
    tab = [[round(float(lvl[(rpm >= lo) & (rpm < hi) & (sev == m)].mean()), 3) for m in masses] for lo, hi in bands]
    return {"bands": bands, "masses": masses, "level": tab}


def why():
    import sys
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "Assignments" / "_shared"))
    import logreg
    import zoo
    O = D["order"].reshape(-1, 6, 20)[:, 1]                      # under-hang radial, log10 g
    slow = rpm <= np.median(rpm)
    groups = {"healthy, slow": (y == 0) & slow, "healthy, fast": (y == 0) & ~slow,
              "faulty, slow": (y == 1) & slow, "faulty, fast": (y == 1) & ~slow}
    other = np.delete(O - O[:, [1]], 1, axis=1).mean(1)           # mean log10 A_k / A_1 over the other 19 orders
    table = {g: {"a1": round(float(10 ** O[m, 1].mean()), 4), "a2": round(float(10 ** O[m, 3].mean()), 4),
                 "r21": round(float(10 ** (O[m, 3] - O[m, 1]).mean()), 3), "other": round(float(other[m].mean()), 2),
                 "n": int(m.sum()), "rpm": [int(round(rpm[m].min())), int(round(rpm[m].max()))]} for g, m in groups.items()}
    h = y == 0
    expo = [round(float(np.polyfit(np.log10(rpm[h]), O[h, k], 1)[0]), 2) for k in range(20)]
    scores = {}
    for r in ("hertz bands", "shaft orders", "order ratios"):
        X = zoo.RECIPES[r]
        mu, sd = X[slow].mean(0), X[slow].std(0) + 1e-12
        Z = (X - mu) / sd
        w = logreg.fit_newton(zoo.bias(Z[slow]), y[slow], ridge=1e-3)
        sc = zoo.bias(Z) @ w
        scores[r] = {"healthy": np.round(sc[~slow & (y == 0)], 2).tolist(), "faulty": np.round(sc[~slow & (y == 1)], 2).tolist(),
                     "slow_healthy_median": round(float(np.median(sc[slow & (y == 0)])), 2)}
    # every channel: mean log10 ratio (19 orders) for healthy and faulty, slow and fast halves, and the
    # healthy-faulty gap in each half. Speed widens that gap on all six; healthy runs drift less than it grows.
    Oa = D["order"].reshape(-1, 6, 20)
    ratio = np.delete(Oa - Oa[:, :, [1]], 1, axis=2).mean(2)      # (n, 6)
    chans = []
    for c in range(6):
        hs, hf = ratio[(y == 0) & slow, c].mean(), ratio[(y == 0) & ~slow, c].mean()
        fs, ff = ratio[(y == 1) & slow, c].mean(), ratio[(y == 1) & ~slow, c].mean()
        chans.append({"name": CH[c], "healthy": [round(float(hs), 2), round(float(hf), 2)], "faulty": [round(float(fs), 2), round(float(ff), 2)],
                      "gap": [round(float(hs - fs), 2), round(float(hf - ff), 2)]})
    hr = ratio[y == 0, 1]                                         # under-hang radial healthy trend, per decade of speed
    slope = float(np.polyfit(np.log10(rpm[y == 0]), hr, 1)[0])
    return {"table": table, "healthy_exponent": expo, "scores": scores, "channels": chans,
            "healthy_trend": {"slope_per_decade": round(slope, 2), "r": round(float(np.corrcoef(np.log10(rpm[y == 0]), hr)[0, 1]), 2)}}


out = {"featpair": featpair(), "pcademo": pcademo(), "loadings": loadings(), "session": session(), "why": why()}
(HERE.parent / "pagedata.js").write_text("window.PAGE=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
print("pcademo share", out["pcademo"]["share"], "pc1~speed", out["pcademo"]["pc1_speed"])
print("loadings PC1", dict(zip(CH, out["loadings"]["pc1"])))
print("loadings PC2", dict(zip(CH, out["loadings"]["pc2"])))
print("corr", out["loadings"]["pc_corr"])
for b, row in zip(out["session"]["bands"], out["session"]["level"]):
    print(b, row)
for g, v in out["why"]["table"].items():
    print("why", g, v)
print("why healthy speed exponent by order", out["why"]["healthy_exponent"])
for r, v in out["why"]["scores"].items():
    print("why", r, "fast healthy called faulty:", sum(x > 0 for x in v["healthy"]), "of", len(v["healthy"]),
          "| fast faulty called healthy:", sum(x <= 0 for x in v["faulty"]), "of", len(v["faulty"]))
