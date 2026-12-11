"""Feature rows for every MAFAULDA run (all six conditions), one pass over the raw CSVs.

Run:  .venv/Scripts/python.exe Project/vibration/features_all.py [fault ...]
Writes Project/data/features_all.npz (gitignored).

Same four recipes as the notebook (features.extract; the notebook's features_nb.npz was built at
50 kHz, so its hertz bands differ slightly), plus envelope features for bearing faults:

  envelope   each accel band-passed into each band of ENV_BANDS, Hilbert magnitude, decimated
             to 2,560 Hz, Hann amplitude spectrum over the whole run. Peak within +/- 1 Hz of the
             defect orders FTF, BSF, 2xBSF, BPFO, 2xBPFO, BPFI, 2xBPFI and of 1x, log10.
                                                                          (n, 6 ch x 3 bands x 8)
  env_rms    RMS of the same envelope, log10.                                  (n, 6 ch x 3 bands)
  dc         mean of each of the 8 raw channels (tach, 6 accels, mic). Carries no vibration: the
             accelerometers are AC-coupled, so a shift here is a recording-session fingerprint.
             Used only as a control (attempts.py).                                    (n, 8)

Why a bank of three bands and not one: a bearing flaw rings whichever housing resonance it
excites. Looking at three 0 g runs per defect, the outer-race line stood out in 5-10 kHz on the
under-hang radial and 2-5 kHz on the over-hang tangential, and ball and cage lines barely stood out anywhere. So
no single band is right; the models get all three.

Defect orders come from the UFRJ bearing geometry (live.BEARING), so like shaft orders they
are read at the measured speed and do not move when speed changes.
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
from data import FS, ROOT, index, shaft_speed   # noqa: E402
from features import extract              # noqa: E402
from live import BEARING                  # noqa: E402

OUT = ROOT.parent / "features_all.npz"
B = BEARING
ENV_ORDERS = [B["FTF"], B["BSF"], 2 * B["BSF"], B["BPFO"], 2 * B["BPFO"], B["BPFI"], 2 * B["BPFI"], 1.0]
ENV_BANDS = [(2000, 5000), (5000, 10000), (10000, 20000)]
SOS = [butter(4, b, btype="bandpass", fs=FS, output="sos") for b in ENV_BANDS]


def envelope_features(acc, f_shaft):
    """acc (250000, 6) -> (6, 3, 8) log10 envelope peaks, (6, 3) log10 envelope RMS."""
    pk, rms = [], []
    for sos in SOS:
        env = np.abs(hilbert(sosfiltfilt(sos, acc, axis=0), axis=0))     # (250000, 6)
        env = resample_poly(env - env.mean(0), 1, 20, axis=0)             # (12500, 6) at FS / 20 = 2,560 Hz
        w = np.hanning(len(env))
        amp = 2 * np.abs(np.fft.rfft(env * w[:, None], axis=0)) / w.sum() # (6251, 6)
        f = np.fft.rfftfreq(len(env), 20 / FS)
        pk.append(np.stack([amp[(f >= k * f_shaft - 1) & (f <= k * f_shaft + 1)].max(0) for k in ENV_ORDERS], 1))   # (6, 8)
        rms.append(env.std(0))                                            # (6,)
    return np.log10(np.stack(pk, 1) + 1e-12), np.log10(np.stack(rms, 1) + 1e-12)   # (6, 3, 8), (6, 3)


def one(r):
    sig = pd.read_csv(r.path, header=None, dtype=np.float64, engine="c").to_numpy()     # (250000, 8)
    f = extract(sig, nominal_hz=r.shaft_hz_nominal)
    acc = sig[:, 1:7] - sig[:, 1:7].mean(0)
    pk, rms = envelope_features(acc, f["shaft_hz"])
    src = shaft_speed(sig[:, 0], r.shaft_hz_nominal)[2]                               # "tach" or "filename"
    return f["time"], f["hz"], f["order"], pk.ravel(), rms.ravel(), f["shaft_hz"], src, sig.mean(0)


def main():
    recs = index(faults=sys.argv[1:] or None)            # optional fault folders, for a partial run
    print(f"{len(recs)} records")
    t0 = time.time()
    with Pool(8) as pool:
        out = pool.map(one, recs, chunksize=4)
    cols = list(zip(*out))
    np.savez(OUT, time=np.array(cols[0]), hz=np.array(cols[1]), order=np.array(cols[2]),
             envelope=np.array(cols[3]), env_rms=np.array(cols[4]), shaft_hz=np.array(cols[5]),
             fault=np.array([r.fault for r in recs]), subtype=np.array([r.subtype for r in recs]),
             severity=np.array([r.severity for r in recs]), hz_nominal=np.array([r.shaft_hz_nominal for r in recs]),
             path=np.array([str(r.path.relative_to(ROOT)).replace("\\", "/") for r in recs]),
             speed_src=np.array(cols[6]), dc=np.array(cols[7]), env_orders=np.array(ENV_ORDERS), env_bands=np.array(ENV_BANDS))
    print(f"saved {OUT} in {time.time() - t0:.0f}s:", {f: int((np.array([r.fault for r in recs]) == f).sum())
                                                        for f in sorted({r.fault for r in recs})})


if __name__ == "__main__":
    main()
