"""Signal -> feature rows. Two competing front ends, built by hand.

Hz-domain features:   log band energy in fixed frequency bands. Speed-dependent:
                      a 1x peak at 20 Hz lands in a different band than at 40 Hz.
Order-domain features: spectrum amplitude at multiples of the measured shaft
                      frequency (orders 0.5, 1, 1.5, ... ). Speed-invariant by
                      construction: the 1x peak is always "order 1".

Shaft speed is measured from the tachometer channel (FFT fundamental), not
read from the filename, so the pipeline works on a record with no label.

Shapes: x (N,) one channel -> spectrum (N/2+1,) -> features (F,)
"""

import numpy as np

from data import FS, shaft_speed

ACCEL = [1, 2, 3, 4, 5, 6]
ORDERS = np.arange(0.5, 10.01, 0.5)          # 20 orders
HZ_EDGES = np.linspace(0, 1000, 21)          # 20 bands, 50 Hz wide


def spectrum(x):
    """One-sided amplitude spectrum with a Hann window. Returns (freqs, amp)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    amp = 2.0 * np.abs(X) / w.sum()          # amplitude-correct for the window
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    return f, amp


def shaft_hz(tach, nominal_hz=None):
    """Shaft frequency from the tach pulse train: one rising edge per revolution,
    speed = FS / median period between edges. Threshold sits halfway between the
    1st and 99th percentile so pulse amplitude drift does not matter. An FFT peak
    was tried first and grabbed the 2nd harmonic or 60 Hz mains on some files.
    On the 92 runs whose tach line carries glitches, the filename speed is used
    instead when nominal_hz is given (see data.shaft_speed)."""
    return float(shaft_speed(tach, nominal_hz)[0])


def time_stats(x):
    x = x - x.mean()
    rms = np.sqrt((x * x).mean())
    kurt = ((x / rms) ** 4).mean() if rms > 0 else 0.0
    crest = np.abs(x).max() / rms if rms > 0 else 0.0
    return np.array([rms, kurt, crest])


def hz_features(x):
    f, a = spectrum(x)
    idx = np.digitize(f, HZ_EDGES) - 1
    e = np.array([np.sqrt((a[idx == b] ** 2).sum()) for b in range(len(HZ_EDGES) - 1)])
    return np.log10(e + 1e-12)                        # (20,)


def order_features(x, f_shaft, halfwidth_hz=1.0):
    """Peak amplitude within +/- halfwidth of each order k*f_shaft."""
    f, a = spectrum(x)
    out = np.empty(len(ORDERS))
    for i, k in enumerate(ORDERS):
        c = k * f_shaft
        m = (f >= c - halfwidth_hz) & (f <= c + halfwidth_hz)
        out[i] = a[m].max() if m.any() else 0.0
    return np.log10(out + 1e-12)                      # (20,)


def extract(sig, channels=ACCEL, nominal_hz=None):
    """sig (N, 8) -> dict of feature vectors plus the measured shaft speed. nominal_hz (the
    filename speed) only sets the tach debounce window; see data.tach_edges."""
    fs_hz = shaft_hz(sig[:, 0], nominal_hz)
    hz, od, ts = [], [], []
    for c in channels:
        x = sig[:, c]
        hz.append(hz_features(x))
        od.append(order_features(x, fs_hz))
        ts.append(time_stats(x))
    return {
        "shaft_hz": fs_hz,
        "hz": np.concatenate(hz),        # (6*20,)
        "order": np.concatenate(od),     # (6*20,)
        "time": np.concatenate(ts),      # (6*3,)
    }
