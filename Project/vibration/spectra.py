"""Standard vibration plots for dataset_map.html: PSD + GRMS, spectrogram, Campbell, modetrack.

Run:  .venv/Scripts/python.exe Project/vibration/spectra.py
Reads two raw CSVs (PSD, spectrogram) and Project/data/signals.npz (Campbell).
Writes Project/spectradata.js (window.SPEC). Channel: under-hang radial throughout.

PSD    Welch's method: average the |FFT|^2 of overlapping Hann-windowed segments, scaled
       to g^2/Hz. Area under the PSD = mean square, so GRMS = sqrt(integral of the PSD).
       Checked against the time-domain RMS (Parseval) over the full band.
Spec.  short-time FFT: the same spectrum, recomputed on consecutive 0.66 s slices. The order
       spectrogram does the same on the order-tracked signal, in 16-revolution slices.
Campb. one Welch PSD per run, rows stacked by measured speed. In Hz, shaft-locked peaks
       (1x, 2x ...) lean as rays and fixed-frequency resonances stand still. In orders
       (from the order-tracked signal) the rays stand up straight instead.
"""

import blas_threads          # noqa: F401  first, before numpy: fixed BLAS thread count (see blas_threads.py)
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import spectrogram, welch

HERE = Path(__file__).parent
RAW = HERE.parent / "data" / "mafaulda"
FS, CH = 51_200, 2                                             # CSV column 2 = under-hang radial
FT = FS // 40                                                  # signals.npz time signals: 1,280 Hz
PAIR = {"healthy": "normal/29.4912.csv", "35 g": "imbalance/35g/29.9008.csv"}   # same runs as section 02
BAND = (5, 2000)                                               # GRMS band, Hz


def load(rel):
    x = pd.read_csv(RAW / rel, header=None, usecols=[0, CH], dtype=np.float64, engine="c").to_numpy()
    return x[:, 1] - x[:, 1].mean(), x[:, 0]                   # accel (n,), tach (n,)


def shaft_hz(tach):
    lo, hi = np.percentile(tach, [1, 99])
    high = tach > (lo + hi) / 2
    return FS / np.median(np.diff(np.flatnonzero(~high[:-1] & high[1:])))


def logbins(f, p, lo=2, hi=2000, n=320):
    """Down-sample a PSD for drawing: keep the max inside each log-spaced bin so peaks survive."""
    edges = np.geomspace(lo, hi, n + 1)
    fc, pc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (f >= a) & (f < b)
        if k.any():
            fc.append(np.sqrt(a * b))
            pc.append(p[k].max())
    return np.round(fc, 2).tolist(), np.round(np.log10(pc), 3).tolist()


def psd_pair():
    out = {"band": BAND}
    for name, rel in PAIR.items():
        x, tach = load(rel)
        f, p = welch(x, fs=FS, window="hann", nperseg=2 ** 15, noverlap=2 ** 14, scaling="density")   # g^2/Hz
        k = (f >= BAND[0]) & (f <= BAND[1])
        grms = float(np.sqrt(np.trapezoid(p[k], f[k])))
        full = float(np.sqrt(np.trapezoid(p, f)))              # whole 0-25 kHz band
        fc, pc = logbins(f, p)
        out[name] = {"f": fc, "logpsd": pc, "grms": round(grms, 4), "grms_full": round(full, 4),
                     "rms_time": round(float(np.sqrt(np.mean(x ** 2))), 4), "shaft_hz": round(shaft_hz(tach), 2),
                     "file": rel}
        print(f"{name:<8} GRMS {BAND[0]}-{BAND[1]} Hz {grms:.4f} g   full band {full:.4f}   time RMS {out[name]['rms_time']:.4f}")
    return out


def spectro():
    """Hz spectrogram from the raw 51.2 kHz signal; order spectrogram from the order-tracked
    signal in signals.npz (32 samples per rev, so the STFT's frequency axis comes out in orders
    and its time axis in revolutions)."""
    D = np.load(HERE.parent / "data" / "signals.npz")
    starts = np.r_[0, np.cumsum(D["angle_len"])[:-1]]
    out = {"hz_max": 300, "order_max": 10}
    for name, rel in PAIR.items():
        x, _ = load(rel)
        f, t, S = spectrogram(x, fs=FS, window="hann", nperseg=2 ** 15, noverlap=2 ** 15 - 2 ** 12, scaling="density")   # 1.53 Hz x 0.08 s cells
        k = f <= out["hz_max"]
        i = int(np.flatnonzero(D["path"] == rel.replace("/", "\\"))[0])
        a = D["angle"][starts[i]:starts[i] + D["angle_len"][i], 1]                     # (32 * n_rev,) under-hang radial
        fo, r, So = spectrogram(a, fs=32, window="hann", nperseg=512, noverlap=448, scaling="density")   # 1/16 order x 2 rev cells
        ko = fo <= out["order_max"]
        hz = float(D["shaft_hz"][i])
        out[name] = {"f": np.round(f[k], 2).tolist(), "t": np.round(t, 3).tolist(),
                     "hz": np.round(np.log10(S[k].T + 1e-12), 1).tolist(),             # (frames, bins)
                     "o": np.round(fo[ko], 4).tolist(), "to": np.round(r / hz, 3).tolist(),   # revolutions -> seconds
                     "order": np.round(np.log10(So[ko].T / hz + 1e-12), 1).tolist(), "shaft_hz": round(hz, 2)}   # g^2/order -> g^2/Hz (1 order = hz Hz), so both rows share one colour scale
    return out


def campbell():
    D = np.load(HERE.parent / "data" / "signals.npz")
    rpm = D["shaft_hz"] * 60
    starts = np.r_[0, np.cumsum(D["angle_len"])[:-1]]
    out = {}
    for name, sel in [("healthy", D["fault"] == "normal"), ("35 g", (D["fault"] == "imbalance") & (D["severity"] == 35.0))]:
        idx = np.flatnonzero(sel)                              # 49 and 45 runs; severity alone also catches bearing and misalignment runs
        idx = idx[np.argsort(rpm[idx])]
        hz_rows, ord_rows = [], []
        for i in idx:
            f, p = welch(D["time"][i][:, 1], fs=FT, window="hann", nperseg=1024)       # 1.25 Hz bins
            k = f <= 600
            pf = p[k][: (k.sum() // 2) * 2].reshape(-1, 2).max(1)                     # 2.44 Hz cells
            a = D["angle"][starts[i]:starts[i] + D["angle_len"][i], 1]
            fo, po = welch(a, fs=32, window="hann", nperseg=512)                       # 1/16-order bins
            ko = fo <= 10
            hz_rows.append(np.round(np.log10(pf + 1e-14), 2).tolist())
            ord_rows.append(np.round(np.log10(po[ko] / D["shaft_hz"][i] + 1e-14), 2).tolist())   # g^2/order -> g^2/Hz
        out[name] = {"rpm": np.round(rpm[idx]).astype(int).tolist(), "hz": hz_rows, "order": ord_rows}
    out["hz_step"] = 2 * FT / 1024
    out["order_step"] = 32 / 512
    return out


def modetrack(width=0.05):
    """GRMS in a band that rides with shaft speed, 0.95N-1.05N (and 1.95N-2.05N), one value per run.
    PSD from the 1,280 Hz signal: 4,096-sample Hann segments, 0.31 Hz bins, so even the slowest run's
    band (about 1.2 Hz wide) spans several bins."""
    D = np.load(HERE.parent / "data" / "signals.npz")
    keep = np.flatnonzero(np.isin(D["fault"], ["normal", "imbalance"]))   # 382 runs: severity is an imbalance mass (g) only here
    out = {"rpm": np.round(D["shaft_hz"][keep] * 60).astype(int).tolist(), "mass": D["severity"][keep].astype(float).tolist(), "width": width}
    for k in (1, 2):
        g = []
        for i in keep:
            f, p = welch(D["time"][i][:, 1], fs=FT, window="hann", nperseg=4096, noverlap=2048)   # g^2/Hz
            n = D["shaft_hz"][i]
            b = (f >= (k - width) * n) & (f <= (k + width) * n)
            g.append(float(np.sqrt(np.sum(p[b]) * (f[1] - f[0]))))                                   # band GRMS, g
        out[f"n{k}"] = np.round(g, 5).tolist()
    # does each band order the runs by mass? rank correlation of mass with band GRMS, inside speed bands
    rpm, mass = np.array(out["rpm"]), np.array(out["mass"])
    rk = lambda v: np.argsort(np.argsort(v))
    out["rank_bands"] = [[700, 1300], [1300, 2000], [2000, 2700], [2700, 3800]]
    out["rank"] = {f"n{k}": [round(float(np.corrcoef(rk(mass[m]), rk(np.array(out[f"n{k}"])[m]))[0, 1]), 2)
                             for m in [(rpm >= lo) & (rpm < hi) for lo, hi in out["rank_bands"]]] for k in (1, 2)}
    return out


SPEC = {"psd": psd_pair(), "spectrogram": spectro(), "campbell": campbell(), "modetrack": modetrack()}
(HERE.parent / "spectradata.js").write_text("window.SPEC=" + json.dumps(SPEC, separators=(",", ":")) + ";\n", encoding="utf-8")
print("wrote spectradata.js", round((HERE.parent / "spectradata.js").stat().st_size / 1024), "KB")
