"""Third rig: one feature row per 16-revolution window of the University of Ottawa bearing recordings.

Run (from the repo root; the .mat files are downloaded data, so run with -I):
    .venv/Scripts/python.exe -I Project/vibration/ottawa_features.py
Reads Project/data/ottawa/raw/<folder>/<X>-<P>-<T>.mat. Writes Project/data/ottawa_features.npz (gitignored).

Data: Huang & Baddour, "Bearing vibration data collected under time-varying rotational speed conditions", Data in
Brief 21 (2018) 1745-1749, doi 10.1016/j.dib.2018.11.019; Mendeley Data doi 10.17632/v43hmbwxpm.2, CC BY 4.0.
60 recordings of 10 s at 200 kHz: 5 bearing health states (H healthy, I inner race, O outer race, B ball, C the
three combined) x 4 speed profiles (A increasing, B decreasing, C up then down, D down then up) x 3 trials.
Channel_1 is an accelerometer on the bearing housing. Channel_2 is an incremental encoder on the shaft, 1,024 pulses
per revolution, a 0-4.4 V pulse train. Speeds run from about 10 to 29 Hz.

Bearing: ER16K, pitch diameter D = 38.52 mm, ball diameter d = 7.94 mm, 9 balls (the paper's Table 1, which also
gives BPFI = 5.43 and BPFO = 3.57 times shaft speed). Contact angle 0 (deep-groove ball bearing). In shaft orders:
    FTF  = (1 - d/D) / 2              = 0.397   cage
    BPFO = (n/2) (1 - d/D)            = 3.572   outer race (paper 3.57)
    BPFI = (n/2) (1 + d/D)            = 5.428   inner race (paper 5.43)
    BSF  = (D / 2d) (1 - (d/D)^2)     = 2.323   ball spin; a ball flaw strikes both races, so 2 x BSF too

Windows. Cut by shaft angle, not time: 16 revolutions each, so every window covers the same angle whatever the
speed (0.55 s at 29 Hz, 1.6 s at 10 Hz). 16 revolutions gives order bins 1/16 = 0.0625 wide; the closest pair of
lines that must not share a bin is BSF (2.32) and the 2x shaft line, 0.32 orders = 5 bins apart, so 16 is the
shortest power of two that keeps every defect line clear of the shaft harmonics. Windows start every 4 revolutions;
the scored rows are the non-overlapping ones (every 4th, flag "scored"). The overlapping ones exist only so a
healthy run-up recording can draw a denser curve (ottawa_study.py); no overlapping window is ever scored.

Speed. Rising edges of the encoder (threshold halfway between its 1st and 99th percentile, crossing time
interpolated between samples) give the time t_e of every 1/1,024 revolution. A window's speed is 16 revolutions over
its duration. Linear interpolation of t_e against edge count gives the time at any shaft angle.

Features, one accelerometer:
  time      log10 RMS, log10 kurtosis, log10 crest factor of the window's time segment.             (3,)
  hz        log10 RMS in 30 bands, log-spaced 10 Hz - 25 kHz, of the window's time segment.       (30,)
            Band mean square = 2 sum_band |X_k|^2 / (N sum w^2), Hann window w, X = rfft(x w): the one-sided
            Parseval share, so the value doesn't depend on the window's length in samples.
  order     the order-tracked spectrum. The accelerometer is low-passed at 40 kHz (8th-order Butterworth, zero
            phase), then read at 8,192 evenly spaced shaft angles per revolution (cubic spline in time, at the
            encoder's time for each angle). At 9.8 Hz that is 80 kHz, so the 40 kHz cut keeps it alias-free.
            Spectrum of each 16-revolution window, Hann, 1/16-order bins. Then:
              30 log10 band RMS, log-spaced 0.5 - 1,250 orders (the same relative width as hz; at 20 Hz they
                 cover the same 10 Hz - 25 kHz)
              10 log10 peaks at shaft orders 1 ... 10 (within +-1.5 bins)
              7  log10 peaks at FTF, BSF, 2 BSF, BPFO, 2 BPFO, BPFI, 2 BPFI (within +-2% or +-1.5 bins,
                 whichever is wider, for rolling-element slip)                                   (47,)
  env       envelope order spectrum, per band of ENV_BANDS (MAFAULDA's three, features_all.py, fixed before
            this data was looked at): band-pass (4th-order Butterworth, zero phase), Hilbert magnitude, decimate
            to 4 kHz, low-pass at 1 kHz, read at 256 shaft angles per revolution, Hann spectrum per window.
            Per band: log10 peaks at the 7 defect orders and at 1x, and log10 RMS of the envelope.  (3 x 9 = 27,)
  dc        mean of the raw accelerometer over the window. It carries no vibration; whatever it separates is
            the recording, not the bearing. A control only.                                         (1,)

Shapes: file x (2,000,000,) at 200 kHz -> angular (M,) at 8,192 per revolution -> per window: time (3,), hz (30,),
order (47,), env (27,), dc (1,), speed (scalar)
"""

import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

HERE = Path(__file__).parent
RAW = HERE.parent / "data" / "ottawa" / "raw"
OUT = HERE.parent / "data" / "ottawa_features.npz"

FS = 200_000                                                    # Hz
CPR = 1024                                                      # encoder pulses per revolution
REVS, HOP = 16, 4                                               # window and hop, revolutions
S = 8192                                                        # angular samples per revolution, order spectrum
S_ENV = 256                                                     # angular samples per revolution, envelope
DEC = 50                                                        # envelope decimation, 200 kHz -> 4 kHz
CLASSES = "HIOBC"                                               # 0 healthy, 1 inner, 2 outer, 3 ball, 4 combined

D_PITCH, D_BALL, N_BALLS = 38.52, 7.94, 9                       # mm, Huang & Baddour 2018 Table 1
_r = D_BALL / D_PITCH
FTF = 0.5 * (1 - _r)
BPFO = N_BALLS / 2 * (1 - _r)
BPFI = N_BALLS / 2 * (1 + _r)
BSF = D_PITCH / (2 * D_BALL) * (1 - _r ** 2)
assert abs(BPFO - 3.57) < 0.005 and abs(BPFI - 5.43) < 0.005, (BPFO, BPFI)   # the paper's printed values
DEFECT = {"FTF": FTF, "BSF": BSF, "2BSF": 2 * BSF, "BPFO": BPFO, "2BPFO": 2 * BPFO, "BPFI": BPFI, "2BPFI": 2 * BPFI}
ENV_ORDERS = [*DEFECT.values(), 1.0]                            # 8
ENV_BANDS = [(2000, 5000), (5000, 10000), (10000, 20000)]       # Hz, features_all.ENV_BANDS
HZ_EDGES = np.geomspace(10, 25000, 31)                          # 30 bands
ORD_EDGES = np.geomspace(0.5, 1250, 31)                         # 30 bands, same ratio 2,500
SHAFT = np.arange(1, 11, dtype=float)                           # 1x ... 10x

SOS_LP = butter(8, 40000, fs=FS, output="sos")
SOS_ENV = [butter(4, b, btype="bandpass", fs=FS, output="sos") for b in ENV_BANDS]
SOS_ENV_LP = butter(8, 1000, fs=FS / DEC, output="sos")

_wo = np.hanning(REVS * S)                                      # (131072,)
_fo = np.fft.rfftfreq(REVS * S, 1.0 / S)                        # (65537,) orders
_bo = np.digitize(_fo, ORD_EDGES) - 1                           # (65537,) band index, -1 / 30 outside
_we = np.hanning(REVS * S_ENV)                                  # (4096,)
_fe = np.fft.rfftfreq(REVS * S_ENV, 1.0 / S_ENV)                # (2049,) orders


def parse(path):
    """'.../O-B-3.mat' -> ('O-B-3', class 0-4, profile 'B', trial 3)."""
    m = re.fullmatch(r"([HIOBC])-([ABCD])-([123])", path.stem)
    return path.stem, CLASSES.index(m[1]), m[2], int(m[3])


def encoder_edges(e):
    """e (N,) encoder volts -> (E,) rising-edge times in samples (sub-sample), and a glitch count.
    A glitch is an edge interval outside 0.6-1.4x the median of its 101 neighbours; speed changes by well under 1%
    across 101 pulses, so a real one would be a missed or doubled pulse."""
    lo, hi = np.percentile(e, [1, 99])
    thr = 0.5 * (lo + hi)
    above = e > thr
    i = np.flatnonzero(~above[:-1] & above[1:]) + 1             # (E,) first sample above the threshold
    t = (i - 1) + (thr - e[i - 1]) / (e[i] - e[i - 1])          # (E,) crossing time, samples
    d = np.diff(t)                                              # (E-1,)
    k = 101
    pad = np.pad(d, k // 2, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)   # (E-1,)
    glitches = int(((d < 0.6 * med) | (d > 1.4 * med)).sum())
    return t, glitches


def band_rms(X, w, bands, nb):
    """X (F,) rfft of a Hann-windowed block of N samples, bands (F,) band index -> (nb,) band RMS.
    Mean square in a band = 2 sum |X_k|^2 / (N sum w^2) (one-sided Parseval)."""
    p = 2.0 * np.abs(X) ** 2 / (len(w) * (w ** 2).sum())        # (F,)
    return np.sqrt(np.bincount(bands[(bands >= 0) & (bands < nb)], p[(bands >= 0) & (bands < nb)], minlength=nb))


def peaks(amp, f, orders, tol):
    """amp (F,) amplitude spectrum over orders f (F,) -> (len(orders),) max amplitude within +-tol(k) of each."""
    return np.array([amp[(f >= k - tol(k)) & (f <= k + tol(k))].max() for k in orders])


def lg(v):
    return np.log10(np.asarray(v, dtype=float) + 1e-12)


def one(path):
    name, c, prof, trial = parse(path)
    m = loadmat(path)
    x = m["Channel_1"][:, 0].astype(float)                      # (N,) accelerometer
    t_e, glitches = encoder_edges(m["Channel_2"][:, 0].astype(float))   # (E,)
    th_e = np.arange(len(t_e)) / CPR                            # (E,) shaft angle at each edge, revolutions
    n_rev = th_e[-1]

    # order-tracked accelerometer: low-pass, then read at S angles per revolution
    th = np.arange(int(n_rev * S)) / S                          # (M,)
    xa = CubicSpline(np.arange(len(x)), sosfiltfilt(SOS_LP, x - x.mean()))(np.interp(th, th_e, t_e))   # (M,)

    # envelopes, one per band, read at S_ENV angles per revolution
    th2 = np.arange(int(n_rev * S_ENV)) / S_ENV                 # (M2,)
    t2 = np.interp(th2, th_e, t_e) / DEC                        # (M2,) times on the 4 kHz grid
    envs = []
    for sos in SOS_ENV:
        env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))   # (N,)
        env = sosfiltfilt(SOS_ENV_LP, resample_poly(env - env.mean(), 1, DEC))    # (N/50,) at 4 kHz
        envs.append(CubicSpline(np.arange(len(env)), env)(t2))  # (M2,)
    envs = np.stack(envs, 1)                                    # (M2, 3)

    tol_shaft = lambda k: 1.5 / REVS
    tol_def = lambda k: max(0.02 * k, 1.5 / REVS)
    rows = []
    for k in range(int((n_rev - REVS) // HOP) + 1):
        a0 = k * HOP                                            # window start, revolutions
        ts, te = np.interp([a0, a0 + REVS], th_e, t_e)          # window start / end, samples
        t1s, t1e = np.interp([a0 + 1, a0 + REVS - 1], th_e, t_e)
        seg = x[int(round(ts)):int(round(te))]                  # (n_k,) raw time segment
        sc = seg - seg.mean()
        rms = np.sqrt((sc ** 2).mean())
        time_f = lg([rms, ((sc / rms) ** 4).mean(), np.abs(sc).max() / rms])        # (3,)
        wh = np.hanning(len(sc))
        fh = np.fft.rfftfreq(len(sc), 1.0 / FS)
        hz_f = lg(band_rms(np.fft.rfft(sc * wh), wh, np.digitize(fh, HZ_EDGES) - 1, 30))   # (30,)

        blk = xa[a0 * S:(a0 + REVS) * S]                        # (131072,)
        X = np.fft.rfft((blk - blk.mean()) * _wo)               # (65537,)
        amp = 2.0 * np.abs(X) / _wo.sum()
        order_f = np.r_[lg(band_rms(X, _wo, _bo, 30)), lg(peaks(amp, _fo, SHAFT, tol_shaft)),
                        lg(peaks(amp, _fo, DEFECT.values(), tol_def))]             # (47,)

        eb = envs[a0 * S_ENV:(a0 + REVS) * S_ENV]               # (4096, 3)
        eb = eb - eb.mean(0)
        ea = 2.0 * np.abs(np.fft.rfft(eb * _we[:, None], axis=0)) / _we.sum()     # (2049, 3)
        env_f = np.concatenate([np.r_[lg(peaks(ea[:, j], _fe, ENV_ORDERS, tol_def)), lg(eb[:, j].std())]
                                for j in range(3)])             # (27,)
        rows.append(dict(name=name, cls=c, profile=prof, trial=trial, k=k, start_rev=a0,
                         scored=(a0 % REVS == 0), speed=REVS / ((te - ts) / FS),
                         speed_first=1 / ((t1s - ts) / FS), speed_last=1 / ((te - t1e) / FS),
                         t0=ts / FS, t1=te / FS, time=time_f, hz=hz_f, order=order_f, env=env_f, dc=float(seg.mean())))
    info = dict(name=name, edges=len(t_e), revs=float(n_rev), glitches=glitches, dc_file=float(x.mean()),
                speed_lo=min(r["speed"] for r in rows), speed_hi=max(r["speed"] for r in rows))
    return rows, info


def main():
    files = sorted(RAW.glob("*/*.mat"), key=lambda p: (CLASSES.index(p.stem[0]), p.stem))
    assert len(files) == 60, len(files)
    t0 = time.time()
    with Pool(4) as pool:                                       # other experiments share this PC: 4 workers max
        out = pool.map(one, files)
    rows = [r for part, _ in out for r in part]
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez(OUT, **cols, hz_edges=HZ_EDGES, ord_edges=ORD_EDGES, env_bands=np.array(ENV_BANDS),
             env_orders=np.array(ENV_ORDERS), defect_names=np.array(list(DEFECT)),
             defect_orders=np.array(list(DEFECT.values())), revs=REVS, hop=HOP, s_per_rev=S)
    print(f"{time.time() - t0:.0f}s, {len(rows)} windows ({cols['scored'].sum()} scored) -> {OUT}")
    print("defect orders:", {k: round(v, 3) for k, v in DEFECT.items()})
    for _, info in out:
        print(f"{info['name']}: {info['edges']:6d} edges, {info['revs']:6.1f} rev, glitches {info['glitches']}, "
              f"window speed {info['speed_lo']:5.1f}-{info['speed_hi']:5.1f} Hz, file DC {info['dc_file']:+.4f}")


if __name__ == "__main__":
    main()
