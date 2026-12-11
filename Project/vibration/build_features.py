"""Extract features for every record once and cache them.

Run:  .venv/Scripts/python.exe Assignments/Project/vibration/build_features.py [fault ...]
Writes data/features.npz (gitignored). Loading 250k x 8 CSVs is the slow part,
so this is the only place that touches raw data.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, index, load          # noqa: E402
from features import extract                # noqa: E402

OUT = ROOT.parent / "features.npz"


def main(faults):
    recs = index(faults=faults or None)
    print(f"{len(recs)} records under {ROOT}")
    rows = {"hz": [], "order": [], "time": []}
    meta = {"fault": [], "severity": [], "hz_nominal": [], "hz_measured": [], "path": []}
    t0 = time.time()
    for i, r in enumerate(recs):
        f = extract(load(r))
        for k in rows:
            rows[k].append(f[k])
        meta["fault"].append(r.fault)
        meta["severity"].append(r.severity)
        meta["hz_nominal"].append(r.shaft_hz_nominal)
        meta["hz_measured"].append(f["shaft_hz"])
        meta["path"].append(str(r.path.relative_to(ROOT)))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(recs)}  {time.time()-t0:.0f}s")
    np.savez(OUT, **{k: np.array(v) for k, v in rows.items()}, **{k: np.array(v) for k, v in meta.items()})
    err = np.abs(np.array(meta["hz_measured"]) - np.array(meta["hz_nominal"]))
    print(f"saved {OUT}  |  tach vs filename speed: median err {np.median(err):.3f} Hz, max {err.max():.3f} Hz")


if __name__ == "__main__":
    main(sys.argv[1:])
