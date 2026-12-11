"""Small datasets behind the early sections of dataset_map.html (window.MAP).

Run:  .venv/Scripts/python.exe Project/vibration/mapdata.py
Reads Project/data/features_all.npz (the healthy and imbalance rows) and two raw CSVs.
Writes Project/mapdata.js. Every speed comes from data.shaft_speed at 51.2 kHz.

  rec     all eight channels of one 35 g run, first 60 ms, raw values (offsets kept)
  pair    the same 35 g run and a healthy run at matched speed: under-hang radial waveform
          (mean removed) and its Hann amplitude spectrum to 260 Hz
  fleet   every run's measured speed and bolted mass
  featrow the order list used by the feature figures
  hzf     PCA of the 120 z-scored hertz-band features: PC1, PC2 scores, PC1's share of the
          variance, and |correlation| of PC1 with speed (cs) and with the fault label (cl)
  mech    mean order spectra (under-hang radial, log10) for healthy / imbalance in the slow /
          fast half, raw and divided by 1x, plus the average gaps between those curves
  phys    least-squares fit on the faulty runs: log10 A1 = a log10(mass) + b log10(RPM) + c
  tach    how far the filename speed sits from the tach speed, Hz (clean-tach runs)
  amp     1x amplitude (g peak, under-hang radial) of every run, and the speed slice SLICE
          used by the left panel of the amplitude figure
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from data import FS, ROOT, shaft_speed        # noqa: E402

D = np.load(HERE.parent / "data" / "features_all.npz")
keep = np.isin(D["fault"], ["normal", "imbalance"])
path = D["path"][keep]
rpm = 60 * D["shaft_hz"][keep]
mass = D["severity"][keep].astype(float)
y = (D["fault"][keep] == "imbalance").astype(int)
O = D["order"][keep].reshape(-1, 6, 20)                      # log10 peak, orders 0.5 ... 10
H = D["hz"][keep]                                            # (382, 120)
ORDERS = np.arange(0.5, 10.01, 0.5)
REC_FILE, PAIR = "imbalance/35g/29.9008.csv", {"normal": "normal/29.4912.csv", "imbalance": "imbalance/35g/29.9008.csv"}
SLICE = (1720, 2020)                                         # RPM, the amplitude figure's left panel
UH_RAD = 1                                                   # channel index of the under-hang radial


def load(rel):
    return pd.read_csv(ROOT / rel, header=None, dtype=np.float64, engine="c").to_numpy()   # (250000, 8)


def rec():
    x = load(REC_FILE)
    n = int(0.060 * FS)                                      # 60 ms = 3,072 samples
    step = 6
    hz = shaft_speed(x[:, 0], float(Path(REC_FILE).stem))[0]
    return {"file": REC_FILE, "rpm": int(round(60 * hz)), "t": np.round(np.arange(0, n, step) / FS * 1000, 3).tolist(),
            "ch": [np.round(x[:n:step, c], 4).tolist() for c in range(8)],
            "names": ["tach", "under-hang axial", "under-hang radial", "under-hang tangential",
                      "over-hang axial", "over-hang radial", "over-hang tangential", "microphone"],
            "units": ["V", "g", "g", "g", "g", "g", "g", "V"]}


def pair():
    out = {}
    for k, rel in PAIR.items():
        x = load(rel)
        hz = shaft_speed(x[:, 0], float(Path(rel).stem))[0]
        v = x[:, 2] - x[:, 2].mean()
        w = np.hanning(len(v))
        a = 2 * np.abs(np.fft.rfft(v * w)) / w.sum()         # g peak
        f = np.fft.rfftfreq(len(v), 1 / FS)
        m = f <= 260
        n = int(0.080 * FS)
        out[k] = {"rpm": int(round(60 * hz)), "shaft": round(float(hz), 2), "file": rel,
                  "t": np.round(np.arange(0, n, 5) / FS * 1000, 3).tolist(), "w": np.round(v[:n:5], 4).tolist(),
                  "f": np.round(f[m], 3).tolist(), "a": np.round(a[m], 5).tolist()}
    return out


def fleet():
    return {"rpm": np.round(rpm).tolist(), "mass": mass.tolist(), "y": y.tolist(), "n": int(len(y)),
            "healthy": int((y == 0).sum()), "faulty": int((y == 1).sum()), "masses": sorted(set(mass[y == 1].tolist())),
            "rpm_lo": int(round(rpm.min())), "rpm_hi": int(round(rpm.max())), "split": int(round(np.median(rpm)))}


def hzf():
    Z = (H - H.mean(0)) / H.std(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    pcs = Z @ Vt[:2].T                                       # (382, 2)
    if np.corrcoef(pcs[:, 0], rpm)[0, 1] < 0:                # sign: PC1 grows with speed
        pcs[:, 0] *= -1
    if np.corrcoef(pcs[:, 1], y)[0, 1] < 0:                  # sign: PC2 grows toward the faulty runs
        pcs[:, 1] *= -1
    return {"x": np.round(pcs[:, 0], 3).tolist(), "y": np.round(pcs[:, 1], 3).tolist(),
            "var": round(float(S[0] ** 2 / (S ** 2).sum()), 3),
            "cs": round(float(abs(np.corrcoef(pcs[:, 0], rpm)[0, 1])), 3),
            "cl": round(float(abs(np.corrcoef(pcs[:, 0], y)[0, 1])), 3)}


def mech():
    raw = O[:, UH_RAD]                                       # (382, 20)
    fix = raw - raw[:, [1]]                                  # divided by 1x, in log10
    slow = rpm <= np.median(rpm)
    groups = {"hn": (y == 0) & slow, "hf": (y == 0) & ~slow, "in": (y == 1) & slow, "if": (y == 1) & ~slow}
    out = {"orders": ORDERS.tolist(), "curves": {}}
    for tag, X in (("r", raw), ("f", fix)):
        m = {g: X[s].mean(0) for g, s in groups.items()}
        for g in groups:
            out["curves"][f"{tag}_{g}"] = np.round(m[g], 3).tolist()
        speed = np.mean([np.abs(m["hn"] - m["hf"]).mean(), np.abs(m["in"] - m["if"]).mean()])
        fault = np.mean([np.abs(m["hn"] - m["in"]).mean(), np.abs(m["hf"] - m["if"]).mean()])
        out["raw_speed" if tag == "r" else "fix_speed"] = round(float(speed), 3)
        out["raw_fault" if tag == "r" else "fix_fault"] = round(float(fault), 3)
    return out


def phys():
    f = y == 1
    A = np.c_[np.log10(mass[f]), np.log10(rpm[f]), np.ones(f.sum())]
    t = O[f, UH_RAD, 1]                                      # log10 1x amplitude
    w, *_ = np.linalg.lstsq(A, t, rcond=None)
    r2 = 1 - np.sum((A @ w - t) ** 2) / np.sum((t - t.mean()) ** 2)
    return {"a": round(float(w[0]), 2), "b": round(float(w[1]), 2), "r2": round(float(r2), 3)}


def tach():
    nom = D["hz_nominal"][keep]
    d = np.abs(D["shaft_hz"][keep] - nom)
    return {"med": round(float(np.median(d)), 3), "mx": round(float(d.max()), 3), "bin": round(FS / 250000, 4)}


def amp():
    a = 10 ** O[:, UH_RAD, 1]
    band = (rpm >= SLICE[0]) & (rpm <= SLICE[1])
    return {"a": np.round(a, 5).tolist(), "rpm": np.round(rpm).tolist(), "mass": mass.tolist(), "y": y.tolist(),
            "band": band.astype(int).tolist(), "bandrpm": list(SLICE), "masses": sorted(set(mass.tolist()))}


M = {"rec": rec(), "pair": pair(), "fleet": fleet(), "featrow": {"orders": ORDERS.tolist()}, "hzf": hzf(),
     "mech": mech(), "phys": phys(), "tach": tach(), "amp": amp()}
(HERE.parent / "mapdata.js").write_text("window.MAP=" + json.dumps(M, separators=(",", ":")) + ";\n", encoding="utf-8")
print("fleet", {k: M["fleet"][k] for k in ("n", "healthy", "faulty", "rpm_lo", "rpm_hi", "split")})
print("hzf", {k: M["hzf"][k] for k in ("var", "cs", "cl")}, "| mech", {k: v for k, v in M["mech"].items() if k.endswith(("speed", "fault"))})
print("phys", M["phys"], "| tach", M["tach"], "| slice runs per mass",
      {m: int(((np.array(M["amp"]["band"]) == 1) & (mass == m)).sum()) for m in M["amp"]["masses"]})
