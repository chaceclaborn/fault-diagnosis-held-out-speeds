"""Second rig: one feature row per speed step of the Fraunhofer recordings (fh_data.py).

Run:  .venv/Scripts/python.exe Project/vibration/fh_features.py
Reads Project/data/fraunhofer/*.npy. Writes Project/data/fh_features.npz.

A step is one hold of the speed set point V_in (20 s; each set is swept upward twice). It plays the part a
MAFAULDA run plays: one speed, one recording. The first 2 s and the last 1 s of each step are dropped; the
rest is cut into 4 s windows (0.25 Hz resolution). Measured RPM wanders about +-1% through a step, so each
window uses its own mean speed for the orders. A step's row is the mean of its windows' feature vectors.

The recipes are MAFAULDA's, unchanged (features.py): 20 log10 band amplitudes 0-1,000 Hz, 50 Hz wide;
log10 peaks within +-1 Hz of orders 0.5 ... 10; RMS, kurtosis, crest. Per channel, three channels.
Also kept: each channel's DC offset (the mean, which carries no vibration) for the session control.

Shapes: step (m, 5) -> windows (w, 16384, 3) -> row: hz (60,), order (60,), time (9,), dc (3,)
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fh_data as F                                             # noqa: E402

WIN = 4 * F.FS                                                  # 16384 samples, 4 s
SKIP, TAIL = 2 * F.FS, 1 * F.FS
MIN_STEP = 15 * F.FS
ORDERS = np.arange(0.5, 10.01, 0.5)                             # same 20 orders as features.py
HZ_EDGES = np.linspace(0, 1000, 21)                             # same 20 bands as features.py
OUT = HERE.parent / "data" / "fh_features.npz"

_w = np.hanning(WIN)
_f = np.fft.rfftfreq(WIN, 1.0 / F.FS)
_band = np.digitize(_f, HZ_EDGES) - 1


def spectra(x):
    """x (WIN, 3) -> amplitude spectra (WIN/2+1, 3), Hann window, amplitude-correct (features.spectrum)."""
    x = x - x.mean(0)
    return 2.0 * np.abs(np.fft.rfft(x * _w[:, None], axis=0)) / _w.sum()


def window_features(x, f_shaft):
    a = spectra(x)                                                                   # (8193, 3)
    hz = np.stack([np.sqrt((a[_band == b] ** 2).sum(0)) for b in range(20)], 1)      # (3, 20)
    od = np.stack([a[(_f >= k * f_shaft - 1) & (_f <= k * f_shaft + 1)].max(0) for k in ORDERS], 1)   # (3, 20)
    xc = x - x.mean(0)
    rms = np.sqrt((xc ** 2).mean(0))
    ts = np.stack([rms, ((xc / rms) ** 4).mean(0), np.abs(xc).max(0) / rms], 1)    # (3, 3)
    return np.log10(hz + 1e-12).ravel(), np.log10(od + 1e-12).ravel(), ts.ravel()


def steps(a):
    """Runs of one constant V_in > 0 at least MIN_STEP long -> list of (start, stop, V, pass)."""
    v = np.asarray(a[:, 0])
    edge = np.flatnonzero(np.diff(v) != 0) + 1
    starts, stops = np.r_[0, edge], np.r_[edge, len(v)]
    out, p, last = [], 1, -1.0
    for s, e in zip(starts, stops):
        if v[s] <= 0 or e - s < MIN_STEP:
            continue
        if v[s] < last:                                         # set point fell back: the second upward pass
            p += 1
        last = v[s]
        out.append((s, e, float(v[s]), p))
    return out


def one(name):
    a = F.load(name)
    rows = []
    for s, e, V, p in steps(a):
        seg = np.asarray(a[s + SKIP:e - TAIL])
        nw = len(seg) // WIN
        feats, rpm = [], []
        for k in range(nw):
            w = seg[k * WIN:(k + 1) * WIN]
            r = float(w[:, 1].mean())
            rpm.append(r)
            feats.append(window_features(w[:, 2:5].astype(float), r / 60.0))
        hz, od, ts = (np.mean([f[i] for f in feats], 0) for i in range(3))
        rows.append(dict(name=name, set=name[1], cls=int(name[0]), V=V, pass_=p, rpm=float(np.mean(rpm)),
                         rpm_sd=float(np.std(seg[:, 1])), n_win=nw, hz=hz, order=od, time=ts,
                         dc=seg[:, 2:5].mean(0).astype(float)))
    return rows


def main():
    with Pool(5) as pool:
        rows = [r for part in pool.map(one, F.NAMES) for r in part]
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    cols["pass"] = cols.pop("pass_")
    np.savez(OUT, **cols)
    for nm in F.NAMES:
        m = cols["name"] == nm
        print(f"{nm}: {m.sum():3d} steps, passes {sorted(set(cols['pass'][m]))}, "
              f"{cols['rpm'][m].min():6.0f}-{cols['rpm'][m].max():6.0f} RPM, windows/step {cols['n_win'][m].min()}-{cols['n_win'][m].max()}")


if __name__ == "__main__":
    main()
