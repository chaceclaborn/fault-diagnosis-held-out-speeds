"""Real recordings for the live 3D rig in dataset_map.html.

Run:  .venv/Scripts/python.exe Project/vibration/live.py [fault ...]
Writes one small JS file per run to Project/data/live/<id>.js (gitignored, loaded on demand
by the page with a <script> tag, which works from file://) and the index Project/livedata.js.

Per run, all 4.88 s:
  ch 0-5  the six accelerometers, mean removed, resample_poly 51.2 kHz -> 2,560 Hz
          (built-in anti-alias FIR). Nyquist 1,280 Hz covers order 10 at the top speed.
  ch 6-7  envelope for bearing faults: the under-hang radial band-passed 5-10 kHz, and the over-hang
          tangential band-passed 2-5 kHz (across all 0 g outer-race runs, the BPFO line shows there;
          the over-hang radial shows none). Hilbert magnitude, mean removed, the same decimation. A bearing defect rings
          the housing at kHz once per ball pass; the envelope turns that into a line at the
          defect order (BPFO, BPFI ...), where the low-rate channels cannot see it.
  ch 8-11 housing displacement, um, at the under-hang radial and tangential and the over-hang radial
          and tangential: the decimated accel band-limited to 0.5x-10.5x shaft speed and integrated twice
          in the frequency domain (divide by -(2*pi*f)^2). Below 0.5x the accels carry slow drift that a
          double integral would blow up into centimetres, so that band is dropped.
  ch 12-13 the under-hang radial and tangential displacement kept to 0.9x-1.1x only: the once-per-
          turn whirl that imbalance drives. The 3D shaft is drawn from these.
  pulses  once-per-turn times, s, for the shaft angle: the tach's rising edges, or on the 98 runs
          whose tach is unreliable a regular grid at the filename speed (data.shaft_speed).
Stored as int16 with one scale per channel, base64, so a run is about 470 KB.
"""

import base64
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
from data import FS, ROOT, index, shaft_speed  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "data" / "live"
DECIM = 20
FS_OUT = FS // DECIM                       # 2,560 Hz
ENV_BANDS = {"under-hang": (5000, 10000), "over-hang": (2000, 5000)}   # Hz, display only
ENV_CH = {"under-hang": 1, "over-hang": 5}   # accel index: under-hang radial, over-hang tangential (the over-hang radial shows no defect line)
CH_NAMES = ["under-hang axial", "under-hang radial", "under-hang tangential",
            "over-hang axial", "over-hang radial", "over-hang tangential",
            "under-hang envelope (radial)", "over-hang envelope (tangential)",
            "under-hang radial displacement", "under-hang tangential displacement",
            "over-hang radial displacement", "over-hang tangential displacement",
            "under-hang radial 1x displacement", "under-hang tangential 1x displacement"]
# UFRJ bearing: 8 balls of 7.145 mm on a 28.519 mm pitch circle, contact angle 0
NB, BD, PD = 8, 7.145, 28.519
BEARING = {"FTF": 0.5 * (1 - BD / PD), "BPFO": NB / 2 * (1 - BD / PD),
           "BPFI": NB / 2 * (1 + BD / PD), "BSF": PD / (2 * BD) * (1 - (BD / PD) ** 2)}
LABEL = {"normal": "healthy", "imbalance": "imbalance", "horizontal-misalignment": "horizontal misalignment",
         "vertical-misalignment": "vertical misalignment", "underhang": "underhang bearing", "overhang": "overhang bearing"}
DEFECT = {"outer_race": "outer race", "ball_fault": "ball", "cage_fault": "cage"}


def cond_id(r):
    unit = "mm" if "misalignment" in r.fault else "g"
    parts = [r.fault] + ([r.subtype] if r.subtype else []) + ([f"{r.severity:g}{unit}"] if r.fault != "normal" else [])
    return "-".join(parts)


def run_id(r):
    return cond_id(r) + "-" + r.path.stem.replace(".", "_")


def pack(x):
    s = float(np.abs(x).max()) / 32000 or 1.0
    return base64.b64encode(np.round(x / s).astype("<i2").tobytes()).decode("ascii"), s


def one(r):
    sig = pd.read_csv(r.path, header=None, dtype=np.float64, engine="c").to_numpy()     # (250000, 8)
    acc = sig[:, 1:7] - sig[:, 1:7].mean(0)                                             # (250000, 6)
    hz, edges, src = shaft_speed(sig[:, 0], r.shaft_hz_nominal)                         # Hz, pulse samples, "tach" / "filename"
    env = np.stack([np.abs(hilbert(sosfiltfilt(butter(4, b, btype="bandpass", fs=FS, output="sos"), acc[:, c])))
                    for c, b in ((ENV_CH["under-hang"], ENV_BANDS["under-hang"]), (ENV_CH["over-hang"], ENV_BANDS["over-hang"]))], 1)   # (250000, 2)
    env -= env.mean(0)
    low = resample_poly(np.c_[acc, env], 1, DECIM, axis=0)                              # (12500, 8)
    f = np.fft.rfftfreq(len(low), 1 / FS_OUT)                                           # (6251,)
    band = (f >= 0.5 * hz) & (f <= 10.5 * hz)
    A = np.fft.rfft(low[:, [1, 2, 4, 5]] * 9.80665, axis=0)                             # (6251, 4) m/s^2
    X = np.zeros_like(A)
    X[band] = -A[band] / (2 * np.pi * f[band, None]) ** 2
    disp = np.fft.irfft(X, len(low), axis=0) * 1e6                                      # (12500, 4) um
    one = (f >= 0.9 * hz) & (f <= 1.1 * hz)                                             # 1x only: the synchronous whirl
    X1 = np.zeros_like(A[:, :2])
    X1[one] = -A[one, :2] / (2 * np.pi * f[one, None]) ** 2
    whirl = np.fft.irfft(X1, len(low), axis=0) * 1e6                                    # (12500, 2) um
    low = np.c_[low, disp, whirl]                                                       # (12500, 14)
    packed = [pack(low[:, c]) for c in range(low.shape[1])]
    # 1x orbit size: the radial and tangential phasors at exactly shaft speed give an ellipse
    # [y, z] = M [cos wt, sin wt]; its major semi-axis is M's largest singular value (um)
    n = np.arange(len(whirl)); ph = np.exp(-2j * np.pi * hz * n / FS_OUT)
    Y, Z = 2 * (whirl[:, 0] * ph).mean(), 2 * (whirl[:, 1] * ph).mean()
    w1 = float(np.linalg.svd(np.array([[Y.real, -Y.imag], [Z.real, -Z.imag]]), compute_uv=False)[0])
    rec = {"fs": FS_OUT, "hz": round(float(hz), 4), "rpm": int(round(hz * 60)), "w1": round(w1, 2), "speed_src": src,
           "file": str(r.path.relative_to(ROOT)).replace("\\", "/"),
           "pulses": np.round(edges / FS, 5).tolist(),
           "scale": [p[1] for p in packed], "ch": [p[0] for p in packed]}
    rid = run_id(r)
    (OUT / f"{rid}.js").write_text("window.LIVE_RUNS=window.LIVE_RUNS||{};LIVE_RUNS[" + json.dumps(rid) + "]=" +
                                   json.dumps(rec, separators=(",", ":")) + ";\n", encoding="ascii")
    return rid, rec["rpm"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    every = index()
    recs = [r for r in every if not sys.argv[1:] or r.fault in sys.argv[1:]]   # optional fault folders to (re)export
    print(f"exporting {len(recs)} of {len(every)} records")
    with Pool(8) as pool:
        pool.map(one, recs, chunksize=4)
    done = []                                           # the index lists every run already on disk
    for r in every:
        f = OUT / f"{run_id(r)}.js"
        if f.exists():
            head = f.read_text(encoding="ascii")[:400]
            done.append((r, (run_id(r), int(re.search(r'"rpm":(\d+)', head).group(1)), float(re.search(r'"w1":([\d.]+)', head).group(1)))))
    conds = {}
    for r, (rid, rpm, w1) in done:
        c = conds.setdefault(cond_id(r), {"id": cond_id(r), "fault": r.fault, "label": LABEL.get(r.fault, r.fault),
                                          "defect": DEFECT.get(r.subtype, ""), "severity": r.severity,
                                          "unit": "mm" if "misalignment" in r.fault else "g", "runs": []})
        c["runs"].append({"id": rid, "rpm": rpm, "w1": w1, "file": str(r.path.relative_to(ROOT)).replace("\\", "/")})
    for c in conds.values():
        c["runs"].sort(key=lambda u: u["rpm"])
    # healthy 1x whirl against speed: running median over the 7 nearest healthy runs, the yardstick the
    # 3D whirl is drawn against (whirl / healthy whirl at the same speed)
    h = sorted((u["rpm"], u["w1"]) for c in conds.values() if c["fault"] == "normal" for u in c["runs"])
    ref = [[rp, round(float(np.median([w for _, w in h[max(0, i - 3):i + 4]])), 2)] for i, (rp, _) in enumerate(h)]
    out = {"healthy_whirl": ref, "fs": FS_OUT, "channels": CH_NAMES, "env_bands": ENV_BANDS, "bearing": {k: round(v, 4) for k, v in BEARING.items()},
           "conditions": sorted(conds.values(), key=lambda c: (c["fault"], c["defect"], c["severity"]))}
    (PROJ / "livedata.js").write_text("window.LIVE=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"index lists {len(done)} runs in {len(conds)} conditions;", {k: round(v, 3) for k, v in BEARING.items()})


if __name__ == "__main__":
    main()
