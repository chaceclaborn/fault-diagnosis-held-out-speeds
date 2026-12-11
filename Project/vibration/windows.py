"""Raw CSVs -> two compact signal caches for the 1D CNN. Run once.

Run:  .venv/Scripts/python.exe Project/vibration/windows.py
Writes Project/data/signals.npz (gitignored as *.npz).

Per record, the six accelerometer channels are stored two ways:

  time   resample_poly 51.2 kHz -> 1,280 Hz (built-in anti-alias FIR). 6,250 samples.
         Nyquist 640 Hz covers order 10 at the top speed (62 Hz x 10).
  angle  order tracking: the tach gives one pulse per revolution, so shaft angle is
         2*pi*k at pulse k and linear in between. Low-pass at order 14, then sample at
         32 points per revolution. A window of 512 samples is always 16 revolutions,
         whatever the speed, so a 1x peak lands in the same place every time.
         Pulses come from data.shaft_speed: the tach edges on 1,853 runs, and on the 98
         bearing runs with tach glitches a regular grid at the filename speed.

All 1,951 runs, every condition. Shapes: raw (250000, 8) -> time (6250, 6), angle (32 * n_rev, 6)
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
from data import FS, ROOT, index, shaft_speed          # noqa: E402

OUT = ROOT.parent / "signals.npz"
ACCEL = [1, 2, 3, 4, 5, 6]
DECIM = 40                                 # 51.2 kHz / 40 = 1,280 Hz
PER_REV = 32                               # angle samples per revolution
MAX_ORDER = 14                             # anti-alias corner, below the order-16 Nyquist


def one(args):
    path, nominal_hz = args
    sig = pd.read_csv(path, header=None, dtype=np.float64, engine="c").to_numpy()   # (250000, 8)
    acc = sig[:, ACCEL] - sig[:, ACCEL].mean(0)                       # (250000, 6)
    tdom = resample_poly(acc, 1, DECIM, axis=0).astype(np.float32)    # (6250, 6)

    f_shaft, edges, _ = shaft_speed(sig[:, 0], nominal_hz)            # Hz, (n_edges,)
    edges = edges.astype(float)
    sos = butter(8, MAX_ORDER * f_shaft, fs=FS, output="sos")
    filt = sosfiltfilt(sos, acc, axis=0)                              # (250000, 6)
    theta_e = 2 * np.pi * np.arange(len(edges))                       # angle at each edge
    theta = np.arange(0, theta_e[-1], 2 * np.pi / PER_REV)            # uniform angle grid
    t_at = np.interp(theta, theta_e, edges)                           # fractional sample index
    n = np.arange(len(acc))
    adom = np.stack([np.interp(t_at, n, filt[:, c]) for c in range(6)], 1).astype(np.float32)
    return tdom, adom, f_shaft


def main():
    recs = index()
    print(f"{len(recs)} records")
    t0 = time.time()
    with Pool(8) as pool:
        out = pool.map(one, [(r.path, r.shaft_hz_nominal) for r in recs], chunksize=4)
    print(f"converted in {time.time() - t0:.0f}s")
    tdom = np.stack([o[0] for o in out])                              # (N, 6250, 6)
    lens = np.array([len(o[1]) for o in out])
    adom = np.concatenate([o[1] for o in out])                        # (sum lens, 6)
    np.savez(OUT, time=tdom, angle=adom, angle_len=lens,
             shaft_hz=np.array([o[2] for o in out]),
             fault=np.array([r.fault for r in recs]), subtype=np.array([r.subtype for r in recs]),
             severity=np.array([r.severity for r in recs]),
             path=np.array([str(r.path.relative_to(ROOT)) for r in recs]))
    print(f"saved {OUT}  time {tdom.shape}  angle {adom.shape}  revs/record {lens.min()//PER_REV}-{lens.max()//PER_REV}")


if __name__ == "__main__":
    main()
